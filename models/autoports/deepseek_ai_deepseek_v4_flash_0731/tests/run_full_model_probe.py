"""Bounded real-weight reduced full-model probe on the selected TP4 mesh."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

# This is the evidence-selected QuietBox fabric lifecycle setting and must be
# installed before TTNN initializes runtime options.
os.environ.setdefault("TT_METAL_DISABLE_FABRIC_TWO_ERISC", "1")

from transformers import AutoTokenizer

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.generator import Generator
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.model import (
    FULL_LAYER_INDICES,
    DeepSeekV4FlashModel,
    estimate_full_model_capacity,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder import (
    QUIETBOX2_MIXED_BFP2_POLICY,
    STOCK_PRECISION_POLICY,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact-json", type=Path, required=True)
    parser.add_argument("--layers", default="0")
    parser.add_argument("--max-context", type=int, default=129)
    parser.add_argument("--prompt-token-limit", type=int, default=5)
    parser.add_argument("--trace-replays", type=int, default=2)
    parser.add_argument(
        "--deployment-mode",
        choices=(STOCK_PRECISION_POLICY, QUIETBOX2_MIXED_BFP2_POLICY),
        default=STOCK_PRECISION_POLICY,
    )
    parser.add_argument("--residency-only", action="store_true")
    return parser.parse_args()


def official_aime_prompt(checkpoint: Path) -> tuple[str, torch.Tensor]:
    prompt_file = Path("models/demos/deepseek_v3/demo/aime_under_8k_prompts.json")
    prompt_record = json.loads(prompt_file.read_text())[0]
    spec = importlib.util.spec_from_file_location("encoding_dsv4", checkpoint / "encoding" / "encoding_dsv4.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load official DeepSeek-V4 encoder")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rendered = module.encode_messages(
        [{"role": "user", "content": prompt_record["doc"]["problem"]}],
        thinking_mode="thinking",
        reasoning_effort="low",
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    return rendered, torch.tensor(tokenizer.encode(rendered), dtype=torch.int64)


def configure_fabric() -> None:
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = 8192
    ttnn.set_fabric_config(
        ttnn.FabricConfig.FABRIC_1D_RING,
        ttnn.FabricReliabilityMode.RELAXED_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        router,
    )


def first_rank(value: ttnn.Tensor) -> torch.Tensor:
    locals_ = ttnn.get_device_tensors(value)
    return ttnn.to_torch(locals_[0] if locals_ else value)


def main() -> None:
    args = parse_args()
    layer_indices = (
        FULL_LAYER_INDICES if args.layers == "all" else tuple(int(value) for value in args.layers.split(",") if value)
    )
    rendered, prompt_ids = official_aime_prompt(args.checkpoint)
    prompt_ids = prompt_ids[: args.prompt_token_limit]
    artifact: dict[str, object] = {
        "status": "failed",
        "checkpoint": str(args.checkpoint),
        "layers": list(layer_indices),
        "max_context": args.max_context,
        "prompt_token_count": int(prompt_ids.numel()),
        "prompt_rendered_prefix": rendered[:160],
        "trace_replays_requested": args.trace_replays,
        "deployment_mode": args.deployment_mode,
        "residency_only": args.residency_only,
        "runtime_fallback_audit": {"throw_exception_on_fallback": True},
    }
    args.artifact_json.parent.mkdir(parents=True, exist_ok=True)
    mesh = None
    generator = None
    original_fallback = ttnn.CONFIG.throw_exception_on_fallback
    try:
        ttnn.CONFIG.throw_exception_on_fallback = True
        configure_fabric()
        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(4, 1),
            trace_region_size=268_435_456,
            l1_small_size=2048,
        )
        build_start = time.perf_counter()
        model = DeepSeekV4FlashModel.from_checkpoint(
            args.checkpoint,
            mesh,
            max_context=args.max_context,
            layer_indices=layer_indices,
            allow_reduced_probe=args.deployment_mode == STOCK_PRECISION_POLICY,
            deployment_mode=args.deployment_mode,
        )
        ttnn.synchronize_device(mesh)
        artifact["build_seconds"] = time.perf_counter() - build_start
        memory = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        artifact["dram_after_build"] = {
            "num_banks": memory.num_banks,
            "total_bytes": memory.num_banks * memory.total_bytes_per_bank,
            "allocated_bytes": memory.num_banks * memory.total_bytes_allocated_per_bank,
            "free_bytes": memory.num_banks * memory.total_bytes_free_per_bank,
            "largest_contiguous_free_bytes": memory.num_banks * memory.largest_contiguous_bytes_free_per_bank,
        }
        artifact["capacity_lower_bound"] = asdict(
            estimate_full_model_capacity(
                config=model.config,
                max_context=model.max_context,
                max_batch_size=model.max_batch_size,
                deployment_mode=model.deployment_mode,
            )
        )
        artifact["resident_layer_count"] = len(model.layers)
        artifact["routed_gate_up_dtype"] = str(model.layers[0].moe.routed_gate_up.dtype)
        artifact["routed_down_dtype"] = str(model.layers[0].moe.routed_down.dtype)
        artifact["shared_gate_up_dtype"] = str(model.layers[0].moe.shared_gate_up.dtype)
        rope_groups: dict[str, dict[str, int]] = {}
        for compressed in (False, True):
            group = [layer for layer in model.layers if bool(layer.kind.compress_ratio) == compressed]
            rope_groups[str(compressed).lower()] = {
                "layer_count": len(group),
                "unique_cos_objects": len({id(layer.rope_cos) for layer in group}),
                "unique_sin_objects": len({id(layer.rope_sin) for layer in group}),
                "unique_transform_objects": len({id(layer.rope_trans) for layer in group}),
            }
        artifact["shared_rope_groups"] = rope_groups
        print(
            "FULL_MODEL_RESIDENCY "
            f"layers={len(model.layers)} build_seconds={artifact['build_seconds']:.3f} "
            f"allocated_gib={artifact['dram_after_build']['allocated_bytes'] / 2**30:.6f} "
            f"free_gib={artifact['dram_after_build']['free_bytes'] / 2**30:.6f}",
            flush=True,
        )
        if args.residency_only:
            artifact["status"] = "passed"
            return

        generator = Generator(model, allow_reduced_probe=model.reduced_probe)

        prefill_state = generator.prepare_prefill(prompt_ids)
        prefill_start = time.perf_counter()
        logits = generator.prefill_forward(prefill_state)
        ttnn.synchronize_device(mesh)
        artifact["prefill_seconds"] = time.perf_counter() - prefill_start
        host_logits = model.gather_logits_for_host(logits)
        host_greedy = int(torch.argmax(host_logits[0]).item())
        sampled, token_buffer = generator.sample_prefill(
            logits,
            prompt_token_ids=prompt_ids,
            sampling_mode="device",
        )
        artifact["prefill_host_greedy_token"] = host_greedy
        artifact["prefill_split_greedy_token"] = sampled
        artifact["prefill_split_greedy_exact"] = sampled == host_greedy

        decode_state = generator.prepare_decode_trace(
            token_buffer,
            current_position=int(prompt_ids.numel()),
            sampling_mode="device",
            page_table_version="identity",
        )
        artifact["token_feedback_buffer_identity"] = id(decode_state.token_buffer)
        artifact["token_feedback_buffer_address"] = int(decode_state.token_buffer.buffer_address())
        artifact["current_position_buffer_address"] = int(decode_state.current_position.buffer_address())
        first_cache = model.cache_state()[layer_indices[0]][0]["local"]
        artifact["page_table_buffer_address"] = int(first_cache.page_table.buffer_address())
        artifact["page_table_shape"] = list(first_cache.page_table.shape)
        artifact["row_lut_shape"] = list(first_cache.row_lut.shape)
        artifact["host_page_table_entries"] = len(first_cache.host_page_table)
        artifact["expected_row_lut_rows"] = len(first_cache.host_page_table) * model.config.page_size
        initial_page_table = first_rank(first_cache.page_table).reshape(-1).to(torch.int64)
        artifact["initial_page_table_tail"] = initial_page_table[-4:].tolist()
        positions = [int(first_rank(decode_state.current_position).reshape(-1)[0].item())]
        tokens = [sampled]
        for replay in range(args.trace_replays):
            kwargs = {}
            changed_mapping_probe = None
            if (
                replay == 1
                and args.max_context >= 129
                and 0 in layer_indices
                and (int(prompt_ids.numel()) + replay) % model.config.page_size == 0
            ):
                table = list(model.cache_state()[0][0]["local"].host_page_table)
                consumed_logical_page = (int(prompt_ids.numel()) + replay) // model.config.page_size
                swap_logical_page = len(table) - 1
                if consumed_logical_page == swap_logical_page:
                    swap_logical_page -= 1
                old_physical_page = table[consumed_logical_page]
                table[consumed_logical_page], table[swap_logical_page] = (
                    table[swap_logical_page],
                    table[consumed_logical_page],
                )
                new_physical_page = table[consumed_logical_page]
                row_offset = (int(prompt_ids.numel()) + replay) % model.config.page_size
                old_physical_row = old_physical_page * model.config.page_size + row_offset
                new_physical_row = new_physical_page * model.config.page_size + row_offset
                cache_before = first_rank(first_cache.tensor).reshape(first_cache.rows, -1)
                changed_mapping_probe = {
                    "consumed_logical_page": consumed_logical_page,
                    "swap_logical_page": swap_logical_page,
                    "old_physical_row": old_physical_row,
                    "new_physical_row": new_physical_row,
                    "old_before": cache_before[old_physical_row].clone(),
                    "new_before": cache_before[new_physical_row].clone(),
                }
                kwargs = {
                    "page_table_version": f"consumed-page-{consumed_logical_page}-swap-{swap_logical_page}",
                    "page_table_updates": {(0, 0, "local"): table},
                }
            token = generator.decode_trace_step(**kwargs)
            assert token is not None
            if changed_mapping_probe is not None:
                ttnn.synchronize_device(mesh)
                cache_after = first_rank(first_cache.tensor).reshape(first_cache.rows, -1)
                old_row = changed_mapping_probe["old_physical_row"]
                new_row = changed_mapping_probe["new_physical_row"]
                artifact["changed_mapping_consumed"] = True
                artifact["changed_mapping_logical_page"] = changed_mapping_probe["consumed_logical_page"]
                artifact["changed_mapping_old_physical_row"] = old_row
                artifact["changed_mapping_new_physical_row"] = new_row
                artifact["changed_mapping_old_row_unchanged"] = torch.equal(
                    changed_mapping_probe["old_before"], cache_after[old_row]
                )
                artifact["changed_mapping_new_row_changed"] = not torch.equal(
                    changed_mapping_probe["new_before"], cache_after[new_row]
                )
            tokens.append(token)
            positions.append(int(first_rank(decode_state.current_position).reshape(-1)[0].item()))
            artifact["partial_decode_tokens"] = list(tokens)
            artifact["partial_decode_positions"] = list(positions)
            artifact["partial_runtime_audit"] = dict(generator.audit.__dict__)
        ttnn.synchronize_device(mesh)
        artifact["decode_tokens"] = tokens
        artifact["decode_positions"] = positions
        artifact["position_increments_exact"] = positions == list(
            range(int(prompt_ids.numel()), int(prompt_ids.numel()) + args.trace_replays + 1)
        )
        artifact["runtime_audit"] = generator.audit.__dict__
        artifact["same_feedback_buffer_after_replay"] = (
            id(decode_state.token_buffer) == artifact["token_feedback_buffer_identity"]
        )
        artifact["same_feedback_address_after_replay"] = (
            int(decode_state.token_buffer.buffer_address()) == artifact["token_feedback_buffer_address"]
        )
        artifact["same_position_address_after_replay"] = (
            int(decode_state.current_position.buffer_address()) == artifact["current_position_buffer_address"]
        )
        artifact["same_page_table_address_after_update"] = (
            int(first_cache.page_table.buffer_address()) == artifact["page_table_buffer_address"]
        )
        final_page_table = first_rank(first_cache.page_table).reshape(-1).to(torch.int64)
        artifact["final_page_table_tail"] = final_page_table[-4:].tolist()
        artifact["page_table_tail_changed"] = artifact["final_page_table_tail"] != artifact["initial_page_table_tail"]
        if artifact.get("changed_mapping_consumed"):
            assert artifact["changed_mapping_old_row_unchanged"]
            assert artifact["changed_mapping_new_row_changed"]
        artifact["status"] = "passed"
    except BaseException as exc:
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.artifact_json.write_text(json.dumps(artifact, indent=2) + "\n")
        ttnn.CONFIG.throw_exception_on_fallback = original_fallback
        try:
            if generator is not None:
                generator.release_decode_trace()
        finally:
            try:
                if mesh is not None:
                    ttnn.close_mesh_device(mesh)
            finally:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
