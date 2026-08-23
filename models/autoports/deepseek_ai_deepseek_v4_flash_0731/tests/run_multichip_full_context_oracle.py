"""Run the populated 1M-context cache oracle on the fixed TP4 decoder."""

from __future__ import annotations

import hashlib
import json
import os

import torch

# This supported QuietBox mode must be selected before TTNN initializes its
# runtime options.  The dual-ERISC path is retained only as failure evidence.
os.environ.setdefault("TT_METAL_DISABLE_FABRIC_TWO_ERISC", "1")

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_full_context_cache_oracle
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder import (
    MULTICHIP_STRATEGY,
    MultichipDecoder,
)


class _FullMeshProxy:
    """Translate the shared oracle's historical 1x1 request to the full mesh."""

    def __init__(self, mesh: ttnn.MeshDevice) -> None:
        self.mesh = mesh

    def create_submesh(self, requested_shape: ttnn.MeshShape) -> ttnn.MeshDevice:
        if tuple(requested_shape) != (1, 1):
            raise ValueError(f"full-context oracle unexpectedly requested submesh {tuple(requested_shape)}")
        return self.mesh

    def __getattr__(self, name):
        return getattr(self.mesh, name)


def _configure_quietbox_fabric() -> None:
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = 8 * 1024
    ttnn.set_fabric_config(
        ttnn.FabricConfig.FABRIC_1D_RING,
        ttnn.FabricReliabilityMode.RELAXED_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        router,
    )


def main() -> None:
    original_open = ttnn.open_mesh_device
    original_close = ttnn.close_mesh_device
    original_from_torch = ttnn.from_torch
    original_to_torch = ttnn.to_torch
    original_throw_on_fallback = ttnn.CONFIG.throw_exception_on_fallback
    full_mesh: ttnn.MeshDevice | None = None
    seen_cache_tensors: set[int] = set()
    last_decoder: list[TargetMultichipDecoder] = []

    def open_full_mesh(*, mesh_shape, trace_region_size=0, **kwargs):
        nonlocal full_mesh
        if tuple(mesh_shape) != (2, 2):
            raise ValueError(f"full-context oracle unexpectedly requested parent mesh {tuple(mesh_shape)}")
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
        if last_decoder and not last_decoder[0].full_context_write_evidence:
            # The shared oracle releases its trace immediately before close.
            # Exercise wrap/adjacent writes here so no buffer is allocated
            # while an active trace owns the allocator address space.
            last_decoder[0].record_wrap_write_evidence()
        original_close(mesh)
        full_mesh = None

    def from_torch_replicated(*args, **kwargs):
        if kwargs.get("device") is full_mesh and "mesh_mapper" not in kwargs:
            kwargs["mesh_mapper"] = ttnn.ReplicateTensorToMesh(full_mesh)
        return original_from_torch(*args, **kwargs)

    def to_torch_first_rank(tensor, *args, **kwargs):
        try:
            locals_ = ttnn.get_device_tensors(tensor)
        except Exception:
            locals_ = ()
        if len(locals_) == MULTICHIP_STRATEGY.tp_degree:
            tensor = locals_[0]
        return original_to_torch(tensor, *args, **kwargs)

    def seed_multichip_cache(cache, logical_page_ranges, *, scale):
        """Seed BFP8 cyclic/full banks once and verify physical placement."""

        key = id(cache.tensor)
        if key in seen_cache_tensors:
            return [{"shared_multichip_cache": True, "seeded_by_an_earlier_alias": True}]
        seen_cache_tensors.add(key)
        records = []
        for first_page, end_page in logical_page_ranges:
            page_count = end_page - first_page
            host = torch.randn(1, 1, page_count * 32, cache.width, dtype=torch.bfloat16) * scale
            physical_pages = cache.host_page_table[first_page:end_page]
            value = ttnn.from_torch(
                host,
                device=cache.tensor.device(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
            cache_value = ttnn.typecast(value, cache.tensor.dtype)
            page_table = ttnn.from_torch(
                torch.tensor(physical_pages, dtype=torch.int32).reshape(1, -1),
                device=cache.tensor.device(),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.experimental.paged_fill_cache(cache.tensor, cache_value, page_table, batch_idx=0)
            expected = ttnn.to_torch(cache_value).reshape(-1, cache.width)
            flat = ttnn.reshape(cache.tensor, [cache.rows, cache.width])
            samples = []
            for offset in sorted({0, page_count * 16, page_count * 32 - 1}):
                logical_row = first_page * 32 + offset
                logical_page, within_page = divmod(logical_row, 32)
                physical_row = cache.host_page_table[logical_page] * 32 + within_page
                actual = ttnn.to_torch(ttnn.slice(flat, [physical_row, 0], [physical_row + 1, cache.width])).reshape(
                    1, cache.width
                )
                exact = torch.equal(expected[offset : offset + 1], actual)
                if not exact:
                    raise AssertionError(f"quantized cache seed mismatch logical={logical_row} physical={physical_row}")
                samples.append({"logical_row": logical_row, "physical_row": physical_row, "exact": True})
            full_range_verification = None
            if first_page == 0 and page_count == len(cache.host_page_table):
                page_size = cache.rows // len(cache.host_page_table)
                actual_pages = ttnn.to_torch(cache.tensor).reshape(len(cache.host_page_table), page_size, cache.width)
                expected_pages = torch.empty_like(actual_pages)
                logical_pages = expected.reshape(page_count, page_size, cache.width)
                expected_pages[torch.tensor(physical_pages, dtype=torch.long)] = logical_pages
                full_range_verification = {
                    "exact": bool(torch.equal(expected_pages, actual_pages)),
                    "finite": bool(torch.isfinite(actual_pages.float()).all()),
                    "element_count": actual_pages.numel(),
                }
                if not full_range_verification["exact"]:
                    raise AssertionError("full cache seed verification failed")
            records.append(
                {
                    "logical_page_start": first_page,
                    "logical_page_end": end_page,
                    "physical_pages": list(physical_pages),
                    "samples": samples,
                    "full_range_verification": full_range_verification,
                    "cache_dtype": str(cache.tensor.dtype),
                    "physical_ring_pages": cache.rows // 32,
                }
            )
        return records

    class TargetMultichipDecoder(MultichipDecoder):
        """Record real adjacent and wrapped cache writes around the final row."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.full_context_write_evidence: dict[str, object] = {}
            self._full_context_trace_inputs = None
            last_decoder[:] = [self]

        def _local_row_snapshot(self, logical_position: int) -> dict[str, object]:
            page, within_page = divmod(logical_position, self.config.page_size)
            physical_row = self.cache.local.host_page_table[page] * self.config.page_size + within_page
            flat = ttnn.reshape(self.cache.local.tensor, [self.cache.local.rows, self.config.head_dim])
            row = ttnn.slice(flat, [physical_row, 0], [physical_row + 1, self.config.head_dim])
            locals_ = ttnn.get_device_tensors(row)
            hosts = [original_to_torch(local).contiguous() for local in locals_]
            hashes = [hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest() for host in hosts]
            return {
                "logical_position": logical_position,
                "physical_row": physical_row,
                "rank_sha256": hashes,
                "all_ranks_equal": all(torch.equal(hosts[0], host) for host in hosts[1:]),
                "finite": all(bool(torch.isfinite(host.float()).all()) for host in hosts),
            }

        def capture_decode_trace(self, hidden_states, input_ids, current_positions):
            position_local = ttnn.get_device_tensors(current_positions)[0]
            final_position = int(original_to_torch(position_local).reshape(-1)[0])
            self._full_context_trace_inputs = (hidden_states, input_ids, final_position)
            return super().capture_decode_trace(hidden_states, input_ids, current_positions)

        def record_wrap_write_evidence(self) -> None:
            if self._full_context_trace_inputs is None:
                raise RuntimeError("full-context trace inputs were not captured")
            hidden_states, input_ids, final_position = self._full_context_trace_inputs
            final_after_capture = self._local_row_snapshot(final_position)
            wrapped_position = final_position - self.cache.local.rows
            adjacent_position = final_position - 1
            snapshots = []
            for position in (wrapped_position, adjacent_position, final_position):
                position_tt = self._to_tt(
                    torch.tensor([position], dtype=torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                self.decode_forward(hidden_states, input_ids, position_tt)
                ttnn.synchronize_device(self.mesh_device)
                snapshots.append(self._local_row_snapshot(position))
            wrapped, adjacent, final = snapshots
            self.full_context_write_evidence = {
                "physical_ring_rows": self.cache.local.rows,
                "final_after_trace_capture": final_after_capture,
                "wrapped_write": wrapped,
                "adjacent_write": adjacent,
                "final_rewrite": final,
                "wrapped_aliases_final": wrapped["physical_row"] == final["physical_row"],
                "adjacent_uses_distinct_slot": adjacent["physical_row"] != final["physical_row"],
                "final_overwrote_wrapped_value": wrapped["rank_sha256"] != final["rank_sha256"],
                "all_rank_writes_equal": all(item["all_ranks_equal"] for item in snapshots),
            }

    run_full_context_cache_oracle.FunctionalDecoder = TargetMultichipDecoder
    run_full_context_cache_oracle._seed_pages = seed_multichip_cache
    ttnn.CONFIG.throw_exception_on_fallback = True
    ttnn.open_mesh_device = open_full_mesh
    ttnn.close_mesh_device = close_full_mesh
    ttnn.from_torch = from_torch_replicated
    ttnn.to_torch = to_torch_first_rank
    run_error = None
    try:
        run_full_context_cache_oracle.main()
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

    artifact = run_full_context_cache_oracle.parse_args().artifact_json
    metrics = json.loads(artifact.read_text())
    metrics["multichip_strategy"] = {
        "mesh_shape": list(MULTICHIP_STRATEGY.mesh_shape),
        "tp_degree": MULTICHIP_STRATEGY.tp_degree,
        "tp_axis": MULTICHIP_STRATEGY.tp_axis,
        "ccl_num_links": MULTICHIP_STRATEGY.ccl_num_links,
        "topology": MULTICHIP_STRATEGY.topology,
    }
    metrics["runtime_fallback_audit"] = {
        "throw_exception_on_fallback": True,
        "complete_full_context_graph_completed": run_error is None,
    }
    metrics["fabric_runtime"] = {
        "disable_fabric_two_erisc": os.environ.get("TT_METAL_DISABLE_FABRIC_TWO_ERISC"),
        "router_payload_bytes": 8 * 1024,
        "fabric_links_retained": True,
    }
    metrics["cyclic_cache_write_evidence"] = last_decoder[0].full_context_write_evidence
    metrics["topology_experiment"] = last_decoder[0].topology_experiment
    artifact.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
