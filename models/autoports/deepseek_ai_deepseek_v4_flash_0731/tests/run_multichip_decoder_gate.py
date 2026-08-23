"""Run the real-layer gate on the complete four-device QuietBox mesh.

The shared gate owns the HF/TTNN PCC, page-table, trace, determinism, and
artifact logic.  This adapter changes only mesh construction, tensor compose,
and decoder class selection; it cannot fall back to a single-chip decoder.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

# Dual-ERISC fabric loses every device-local router handshake atomic on this
# four-p300c QuietBox.  This supported runtime override must be present before
# TTNN initializes RunTimeOptions; fabric-only single-ERISC keeps all links and
# passes the exact four-rank collective smoke.
os.environ.setdefault("TT_METAL_DISABLE_FABRIC_TWO_ERISC", "1")

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.direct_output_capture import (
    DirectOutputRecorder,
    artifact_path_from_argv,
    command_from_original_argv,
    finish_successful_capture,
    pop_direct_output_args,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_real_layer_gate
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder import (
    MULTICHIP_STRATEGY,
    MultichipDecoder,
)


class _FullMeshProxy:
    """Translate the shared gate's historical 1x1-submesh request to full mesh."""

    def __init__(self, mesh: ttnn.MeshDevice) -> None:
        self.mesh = mesh

    def create_submesh(self, requested_shape: ttnn.MeshShape) -> ttnn.MeshDevice:
        if tuple(requested_shape) != (1, 1):
            raise ValueError(f"shared gate unexpectedly requested submesh {tuple(requested_shape)}")
        return self.mesh

    def __getattr__(self, name):
        return getattr(self.mesh, name)


def _artifact_argument(argv: list[str]) -> Path | None:
    for index, argument in enumerate(argv):
        if argument.startswith("--artifact-json="):
            return Path(argument.split("=", 1)[1])
        if argument == "--artifact-json" and index + 1 < len(argv):
            return Path(argv[index + 1])
    return None


def _configure_quietbox_fabric() -> None:
    router = ttnn.FabricRouterConfig()
    # The layer reductions use 2 KiB CCL pages; the runtime selects its
    # highest-throughput packetization at an 8 KiB payload for this page size.
    router.max_packet_payload_size_bytes = int(os.environ.get("DSV4_FABRIC_PAYLOAD_BYTES", str(8 * 1024)))
    ttnn.set_fabric_config(
        ttnn.FabricConfig.FABRIC_1D_RING,
        ttnn.FabricReliabilityMode.RELAXED_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        router,
    )


def _host_table_record(cache) -> dict[str, object]:
    """Describe the effective table resident in a multichip cache bank."""

    table = tuple(int(value) for value in cache.host_page_table)
    encoded = b"".join(value.to_bytes(4, byteorder="little", signed=False) for value in table)
    return {
        "logical_pages": len(table),
        "physical_pages": cache.rows // 32,
        "rows": cache.rows,
        "width": cache.width,
        "cyclic": cache.rows < len(table) * 32,
        "first_pages": list(table[:8]),
        "last_pages": list(table[-8:]),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _effective_cache_record(decoder: MultichipDecoder) -> dict[str, object]:
    aliases: dict[int, list[str]] = {}
    banks: dict[str, object] = {}
    for name in (
        "local",
        "compressed",
        "compressor_kv",
        "compressor_score",
        "indexer",
        "indexer_compressor_kv",
        "indexer_compressor_score",
    ):
        cache = getattr(decoder.cache, name)
        if cache is None:
            banks[name] = None
            continue
        aliases.setdefault(id(cache), []).append(name)
        banks[name] = _host_table_record(cache)
    return {
        "banks": banks,
        "aliases": [names for names in aliases.values() if len(names) > 1],
        "page_size": decoder.config.page_size,
        "public_max_context": decoder.max_context,
    }


def main() -> None:
    original_argv = list(sys.argv)
    direct_output = pop_direct_output_args(sys.argv, default_label="multichip")
    original_open = ttnn.open_mesh_device
    original_close = ttnn.close_mesh_device
    original_from_torch = ttnn.from_torch
    original_to_torch = ttnn.to_torch
    original_throw_on_fallback = ttnn.CONFIG.throw_exception_on_fallback
    full_mesh: ttnn.MeshDevice | None = None
    last_decoder: list[MultichipDecoder] = []
    rank_evidence: list[dict[str, object]] = []
    audited_mesh_tensors: set[int] = set()
    residual_layout = os.environ.get("DSV4_RESIDUAL_LAYOUT", "replicated")

    class EvidenceMultichipDecoder(MultichipDecoder):
        """Retain host-only cache geometry after the shared gate closes TTNN."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            last_decoder[:] = [self]

    def open_full_mesh(*, mesh_shape, trace_region_size=0, **kwargs):
        nonlocal full_mesh
        if tuple(mesh_shape) != (2, 2):
            raise ValueError(f"shared gate unexpectedly requested parent mesh {tuple(mesh_shape)}")
        # Configure fabric only after checkpoint materialization, immediately
        # before device open. Reserving Ethernet routers and then doing lengthy
        # host work can leave the base-firmware launch handshake stale.
        _configure_quietbox_fabric()
        full_mesh = original_open(
            mesh_shape=ttnn.MeshShape(*MULTICHIP_STRATEGY.mesh_shape),
            trace_region_size=trace_region_size,
            l1_small_size=2048,
            **kwargs,
        )
        return _FullMeshProxy(full_mesh)

    def close_full_mesh(device) -> None:
        nonlocal full_mesh
        mesh = device.mesh if isinstance(device, _FullMeshProxy) else device
        original_close(mesh)
        full_mesh = None

    def from_torch_replicated(*args, **kwargs):
        if kwargs.get("device") is full_mesh and "mesh_mapper" not in kwargs:
            source = args[0] if args else kwargs.get("input_tensor")
            fractured_decode = (
                residual_layout == "fractured"
                and isinstance(source, torch.Tensor)
                and tuple(source.shape[-3:]) == (1, 4, 4096)
            )
            kwargs["mesh_mapper"] = (
                ttnn.ShardTensorToMesh(full_mesh, dim=-1) if fractured_decode else ttnn.ReplicateTensorToMesh(full_mesh)
            )
        return original_from_torch(*args, **kwargs)

    def to_torch_first_rank(tensor, *args, **kwargs):
        try:
            locals_ = ttnn.get_device_tensors(tensor)
        except Exception:
            locals_ = ()
        if len(locals_) == MULTICHIP_STRATEGY.tp_degree:
            local_shape = tuple(locals_[0].shape)
            fractured = residual_layout == "fractured" and local_shape[-1] == 4096 // 4
            # The public decoder boundary and every cache bank are replicated.
            # Audit the first observation of each mesh tensor on all ranks,
            # while retaining the historical rank-zero composition expected by
            # the shared single-layer reference gate.
            tensor_id = id(tensor)
            if tensor_id not in audited_mesh_tensors:
                audited_mesh_tensors.add(tensor_id)
                hosts = [original_to_torch(local, *args, **kwargs).contiguous() for local in locals_]
                hashes = [hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest() for host in hosts]
                rank_evidence.append(
                    {
                        "conversion_index": len(rank_evidence),
                        "shape": list(hosts[0].shape),
                        "dtype": str(hosts[0].dtype),
                        "rank_sha256": hashes,
                        "contract": "fractured_hidden" if fractured else "replicated",
                        "all_ranks_equal": all(torch.equal(hosts[0], host) for host in hosts[1:]),
                        "all_ranks_finite": all(bool(torch.isfinite(host.float()).all()) for host in hosts),
                    }
                )
                return torch.cat(hosts, dim=-1) if fractured else hosts[0]
            if fractured:
                hosts = [original_to_torch(local, *args, **kwargs).contiguous() for local in locals_]
                return torch.cat(hosts, dim=-1)
            tensor = locals_[0]
        return original_to_torch(tensor, *args, **kwargs)

    decoder_class = EvidenceMultichipDecoder
    recorder = None
    ttnn.CONFIG.throw_exception_on_fallback = True
    ttnn.open_mesh_device = open_full_mesh
    ttnn.close_mesh_device = close_full_mesh
    ttnn.from_torch = from_torch_replicated
    ttnn.to_torch = to_torch_first_rank
    if direct_output.enabled:
        recorder = DirectOutputRecorder(
            direct_output,
            command=command_from_original_argv(original_argv),
            to_host=lambda tensor: ttnn.to_torch(tensor),
        )
        decoder_class = recorder.wrap_decoder_class(EvidenceMultichipDecoder)
    run_real_layer_gate.FunctionalDecoder = decoder_class
    if direct_output.enabled:
        assert issubclass(run_real_layer_gate.FunctionalDecoder, MultichipDecoder)
    else:
        assert run_real_layer_gate.FunctionalDecoder is EvidenceMultichipDecoder
    run_error = None
    try:
        run_real_layer_gate.main()
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        ttnn.open_mesh_device = original_open
        ttnn.close_mesh_device = original_close
        ttnn.from_torch = original_from_torch
        ttnn.to_torch = original_to_torch
        ttnn.CONFIG.throw_exception_on_fallback = original_throw_on_fallback
        if full_mesh is not None:
            original_close(full_mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        if recorder is not None:
            recorder.write_capture(run_status="failed" if run_error is not None else "passed", error=run_error)

    artifact = _artifact_argument(original_argv)
    if artifact is not None and artifact.exists():
        metrics = json.loads(artifact.read_text())
        metrics["multichip_strategy"] = {
            "mesh_shape": list(MULTICHIP_STRATEGY.mesh_shape),
            "tp_degree": MULTICHIP_STRATEGY.tp_degree,
            "tp_axis": MULTICHIP_STRATEGY.tp_axis,
            "ccl_num_links": MULTICHIP_STRATEGY.ccl_num_links,
            "topology": MULTICHIP_STRATEGY.topology,
            "residual": MULTICHIP_STRATEGY.residual,
            "kv_cache": MULTICHIP_STRATEGY.kv_cache,
            "experts": MULTICHIP_STRATEGY.experts,
        }
        metrics["command"] = [sys.executable, *original_argv]
        metrics["runtime_fallback_audit"] = {
            "throw_exception_on_fallback": True,
            "complete_production_graph_completed": True,
        }
        metrics["fabric_runtime"] = {
            "disable_fabric_two_erisc": os.environ.get("TT_METAL_DISABLE_FABRIC_TWO_ERISC"),
            "fabric_links_retained": True,
            "validation": "exact four-rank BF16 all-reduce",
            "max_packet_payload_size_bytes": int(os.environ.get("DSV4_FABRIC_PAYLOAD_BYTES", str(8 * 1024))),
        }
        metrics["topology_experiment"] = last_decoder[0].topology_experiment
        metrics["qr_projection_experiment"] = last_decoder[0].qr_projection_experiment
        metrics["ccl_dtype_experiment"] = os.environ.get("DSV4_MULTICHIP_CCL_DTYPE", "bf16")
        metrics["ccl_mode_experiment"] = os.environ.get("DSV4_MULTICHIP_CCL_MODE", "default")
        metrics["attention_ccl_placement_experiment"] = last_decoder[0].attention_ccl_placement
        metrics["residual_layout_experiment"] = last_decoder[0].residual_layout
        metrics["mmrs_links_experiment"] = int(os.environ.get("DSV4_MMRS_LINKS", "1"))
        metrics["router_dtype_experiment"] = os.environ.get("DSV4_MULTICHIP_ROUTER_DTYPE", "bf16")
        metrics["moe_projection_experiment"] = last_decoder[0].moe.projection_experiment
        metrics["routed_moe_geometry_experiment"] = {
            "gate_grid": [8, int(os.environ.get("DSV4_ROUTED_GATE_GRID_Y", "2"))],
            "gate_in0_block_w": int(os.environ.get("DSV4_ROUTED_GATE_BLOCK", "16")),
            "gate_out_subblock_w": int(
                os.environ.get(
                    "DSV4_ROUTED_GATE_SUBBLOCK",
                    "2" if last_decoder[0].moe.projection_experiment == "packed" else "1",
                )
            ),
            "down_grid": [8, int(os.environ.get("DSV4_ROUTED_DOWN_GRID_Y", "4"))],
            "down_in0_block_w": int(os.environ.get("DSV4_ROUTED_DOWN_BLOCK", "16")),
            "down_out_subblock_w": int(os.environ.get("DSV4_ROUTED_DOWN_SUBBLOCK", "4")),
        }
        metrics["shared_down_geometry_experiment"] = {
            "input_cores": int(os.environ.get("DSV4_SHARED_DOWN_INPUT_CORES", "4")),
            "in0_block_w": int(os.environ.get("DSV4_SHARED_DOWN_BLOCK", "4")),
        }
        metrics["attention_output_geometry_experiment"] = {
            "grouped_o_a_in0_block_w": int(os.environ.get("DSV4_GROUPED_O_A_BLOCK", "16")),
            "o_b_input_cores": int(os.environ.get("DSV4_O_B_INPUT_CORES", "16")),
        }
        metrics["effective_multichip_cache"] = _effective_cache_record(last_decoder[0])
        metrics["rank_replication_evidence"] = {
            "observations": rank_evidence,
            "observation_count": len(rank_evidence),
            "all_equal": bool(rank_evidence)
            and all(item["all_ranks_equal"] for item in rank_evidence if item["contract"] == "replicated"),
            "all_finite": bool(rank_evidence) and all(item["all_ranks_finite"] for item in rank_evidence),
        }
        validation_errors = []
        if not metrics.get("traced_decode_deterministic", False):
            validation_errors.append("traced decode was not deterministic")
        if not metrics["rank_replication_evidence"]["all_equal"]:
            validation_errors.append("a replicated tensor differed across TP ranks")
        if not metrics["rank_replication_evidence"]["all_finite"]:
            validation_errors.append("a replicated tensor contained a non-finite value")
        if "advancing_decode" in metrics and not metrics["advancing_decode"]["distinct_physical_cache_slots"]:
            validation_errors.append("advancing decode reused a physical cache slot")
        if validation_errors:
            metrics["status"] = "failed"
            metrics["adapter_validation_errors"] = validation_errors
        artifact.write_text(json.dumps(metrics, indent=2) + "\n")
        if validation_errors:
            raise SystemExit(2)
    finish_successful_capture(recorder, artifact_path=artifact_path_from_argv(original_argv))


if __name__ == "__main__":
    main()
