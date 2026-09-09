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
    DENSE_COMPUTE_PROFILES,
    MOE_COMPUTE_PROFILES,
    QUIETBOX2_MIXED_BFP2_POLICY,
    QUIETBOX2_SELECTIVE_BFP4_POLICY,
    STOCK_PRECISION_POLICY,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact-json", type=Path, required=True)
    parser.add_argument("--layers", default="0")
    parser.add_argument("--max-context", type=int, default=129)
    parser.add_argument("--prompt-token-limit", type=int, default=5)
    parser.add_argument(
        "--prompt-artifact",
        type=Path,
        help="use prompt.rendered_text and prompt.token_ids from a CPU-reference JSON artifact",
    )
    parser.add_argument(
        "--eager-teacher-token-ids",
        help="comma-separated tokens to feed through eager decode, then stop before trace capture",
    )
    parser.add_argument(
        "--capture-eager-decode-layer-states",
        type=Path,
        help="save embedding and per-layer states for the final eager teacher-forced decode step",
    )
    parser.add_argument(
        "--capture-eager-decode-layer-boundaries",
        type=Path,
        help="save layer-0 mHC/attention/FFN boundaries for the final eager teacher-forced decode step",
    )
    parser.add_argument(
        "--capture-streaming-kv-block",
        type=Path,
        help="save projected, cache-dtype, and cache-readback KV rows for one layer-0 streaming block",
    )
    parser.add_argument("--capture-streaming-kv-block-start", type=int, default=256)
    parser.add_argument("--trace-replays", type=int, default=2)
    parser.add_argument(
        "--capture-layer-states",
        type=Path,
        help="save embedding and per-layer last-token hidden states from prefill",
    )
    parser.add_argument(
        "--capture-layer-boundaries",
        type=Path,
        help="save last-token attention/FFN inputs and outputs for a one-layer reduced probe",
    )
    parser.add_argument(
        "--capture-attention-weights",
        type=Path,
        help="save rank-0 dequantized attention weights for a one-layer reduced diagnostic",
    )
    parser.add_argument("--moe-compute-profile", choices=MOE_COMPUTE_PROFILES, default="lofi")
    parser.add_argument("--dense-compute-profile", choices=DENSE_COMPUTE_PROFILES, default="lofi")
    parser.add_argument(
        "--allow-quantized-reduced-probe",
        action="store_true",
        help="explicitly allow a reduced QuietBox2 precision-policy diagnostic",
    )
    parser.add_argument(
        "--deployment-mode",
        choices=(
            STOCK_PRECISION_POLICY,
            QUIETBOX2_MIXED_BFP2_POLICY,
            QUIETBOX2_SELECTIVE_BFP4_POLICY,
        ),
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
    if args.prompt_artifact is None:
        rendered, prompt_ids = official_aime_prompt(args.checkpoint)
    else:
        prompt_record = json.loads(args.prompt_artifact.read_text())
        try:
            rendered = prompt_record["prompt"]["rendered_text"]
            prompt_ids = torch.tensor(prompt_record["prompt"]["token_ids"], dtype=torch.int64)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{args.prompt_artifact} does not contain prompt rendered_text/token_ids") from exc
    if args.prompt_token_limit > 0:
        prompt_ids = prompt_ids[: args.prompt_token_limit]
    artifact: dict[str, object] = {
        "status": "failed",
        "checkpoint": str(args.checkpoint),
        "layers": list(layer_indices),
        "max_context": args.max_context,
        "prompt_token_count": int(prompt_ids.numel()),
        "prompt_rendered_prefix": rendered[:160],
        "prompt_artifact": None if args.prompt_artifact is None else str(args.prompt_artifact.resolve()),
        "trace_replays_requested": args.trace_replays,
        "deployment_mode": args.deployment_mode,
        "moe_compute_profile": args.moe_compute_profile,
        "dense_compute_profile": args.dense_compute_profile,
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
            allow_reduced_probe=(args.deployment_mode == STOCK_PRECISION_POLICY or args.allow_quantized_reduced_probe),
            deployment_mode=args.deployment_mode,
            moe_compute_profile=args.moe_compute_profile,
            dense_compute_profile=args.dense_compute_profile,
        )
        # Make the capacity report and diagnostic prefill independent of lazy
        # terminal-weight timing.  Captured prefills must not try to allocate
        # the 512 MiB LM head after temporary decoder buffers fragment DRAM.
        model.embedding.load_device_weights()
        model.lm_head.load_device_weights()
        boundary_capture: dict[str, torch.Tensor] | None = None
        if args.capture_layer_boundaries:
            if len(model.layers) != 1 or not model.reduced_probe:
                raise ValueError("intermediate boundary capture requires exactly one reduced-probe layer")
            boundary_capture = {}
            model.layers[0]._prefill_boundary_capture = boundary_capture
        streaming_kv_capture: dict[str, torch.Tensor] | None = None

        def capture_streaming_cache_snapshot(name: str) -> None:
            if streaming_kv_capture is None:
                return
            layer = model.layers[0]
            block_start = args.capture_streaming_kv_block_start
            positions = layer._to_tt(
                torch.arange(block_start, block_start + 128, dtype=torch.int32).reshape(1, -1),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            rows = layer._cache_rows(layer.cache.local, positions)
            local_tensors = ttnn.get_device_tensors(rows) or (rows,)
            streaming_kv_capture[name] = (
                ttnn.to_torch(local_tensors[0]).reshape(-1, model.config.head_dim).detach().float().cpu().clone()
            )
            ttnn.deallocate(rows)
            ttnn.deallocate(positions)

        def save_streaming_kv_capture() -> None:
            if args.capture_streaming_kv_block is None:
                return
            assert streaming_kv_capture is not None
            required_streaming_keys = {"projected_bf16", "cache_dtype", "readback", "post_prefill"}
            if not required_streaming_keys.issubset(streaming_kv_capture):
                raise RuntimeError(
                    f"captured streaming KV keys {sorted(streaming_kv_capture)} do not contain "
                    f"{sorted(required_streaming_keys)}"
                )
            args.capture_streaming_kv_block.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "runtime": "ttnn-quietbox2-tp4-streaming-kv",
                    "checkpoint": str(args.checkpoint),
                    "prompt_token_ids": prompt_ids.tolist(),
                    "layer": 0,
                    "block_start": args.capture_streaming_kv_block_start,
                    "kv_rows": streaming_kv_capture,
                },
                args.capture_streaming_kv_block,
            )

        if args.capture_streaming_kv_block is not None:
            if tuple(layer_indices) != (0,) or not model.reduced_probe:
                raise ValueError("streaming KV block capture requires the layer-0 reduced probe")
            if args.capture_streaming_kv_block_start < 0 or args.capture_streaming_kv_block_start % 128:
                raise ValueError("streaming KV block capture start must be a non-negative multiple of 128")
            streaming_kv_capture = {}
            model.layers[0]._streaming_kv_capture = (
                args.capture_streaming_kv_block_start,
                streaming_kv_capture,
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
        artifact["effective_moe_compute_profile"] = model.layers[0].moe.compute_profile
        artifact["effective_dense_compute_profile"] = model.layers[0].dense_compute_profile
        if args.capture_attention_weights:
            if len(model.layers) != 1 or not model.reduced_probe:
                raise ValueError("attention-weight capture requires exactly one reduced-probe layer")
            layer = model.layers[0]

            def interleaved(weight: ttnn.Tensor) -> ttnn.Tensor:
                return layer._dram_interleaved_weights.get(id(weight), weight)

            packed_attention = layer._packed_attention_projection
            if packed_attention is None:
                raise RuntimeError("selected layer did not retain the packed Q-A/KV projection")
            args.capture_attention_weights.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "runtime": "ttnn-quietbox2-tp4",
                    "checkpoint": str(args.checkpoint),
                    "layer": layer_indices[0],
                    "rank": 0,
                    "weights": {
                        "attn_norm": first_rank(layer.attn_norm).detach().float().cpu().clone(),
                        "ffn_norm": first_rank(layer.ffn_norm).detach().float().cpu().clone(),
                        "packed_q_a_kv": first_rank(packed_attention).detach().float().cpu().clone(),
                        "q_b": first_rank(interleaved(layer.q_b)).detach().float().cpu().clone(),
                        "o_a_group0": first_rank(layer._grouped_o_a_split_weights[0])
                        .detach()
                        .float()
                        .cpu()
                        .clone(),
                        "o_a_group1": first_rank(layer._grouped_o_a_split_weights[1])
                        .detach()
                        .float()
                        .cpu()
                        .clone(),
                        "o_b": first_rank(interleaved(layer.o_b)).detach().float().cpu().clone(),
                    },
                },
                args.capture_attention_weights,
            )
            artifact["attention_weight_capture"] = str(args.capture_attention_weights.resolve())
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
        layer_states: dict[int, torch.Tensor] | None = {} if args.capture_layer_states else None
        logits = model.prefill_forward(
            prefill_state,
            capture_last_token_by_layer=layer_states,
        )
        ttnn.synchronize_device(mesh)
        artifact["prefill_seconds"] = time.perf_counter() - prefill_start
        if args.capture_streaming_kv_block is not None:
            capture_streaming_cache_snapshot("post_prefill")
            save_streaming_kv_capture()
            delattr(model.layers[0], "_streaming_kv_capture")
            artifact["streaming_kv_block_capture"] = str(args.capture_streaming_kv_block.resolve())
        if args.capture_layer_states:
            assert layer_states is not None
            expected_capture_keys = {-1, *layer_indices}
            if set(layer_states) != expected_capture_keys:
                raise RuntimeError(
                    f"captured layer keys {sorted(layer_states)} do not match {sorted(expected_capture_keys)}"
                )
            args.capture_layer_states.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "runtime": "ttnn-quietbox2-tp4",
                    "checkpoint": str(args.checkpoint),
                    "prompt_token_ids": prompt_ids.tolist(),
                    "deployment_mode": args.deployment_mode,
                    "embedding_last_token": layer_states.pop(-1),
                    "layer_last_token": layer_states,
                },
                args.capture_layer_states,
            )
            artifact["layer_state_capture"] = str(args.capture_layer_states.resolve())
        if args.capture_layer_boundaries:
            assert boundary_capture is not None
            expected_boundaries = {
                "attention_post",
                "attention_comb",
                "attention_collapsed",
                "attention_input",
                "query_rank",
                "query_heads",
                "kv_heads",
                "attention_heads",
                "attention_heads_inverse_rope",
                "output_lora",
                "attention_output",
                "attention_streams",
                "ffn_post",
                "ffn_comb",
                "ffn_collapsed",
                "ffn_input",
                "ffn_output",
                "layer_output",
            }
            if set(boundary_capture) != expected_boundaries:
                raise RuntimeError(
                    f"captured boundaries {sorted(boundary_capture)} do not match {sorted(expected_boundaries)}"
                )
            args.capture_layer_boundaries.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "runtime": "ttnn-quietbox2-tp4",
                    "checkpoint": str(args.checkpoint),
                    "prompt_token_ids": prompt_ids.tolist(),
                    "layer": layer_indices[0],
                    "boundary_last_token": boundary_capture,
                },
                args.capture_layer_boundaries,
            )
            delattr(model.layers[0], "_prefill_boundary_capture")
            artifact["layer_boundary_capture"] = str(args.capture_layer_boundaries.resolve())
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

        if args.eager_teacher_token_ids:
            teacher_tokens = [int(value) for value in args.eager_teacher_token_ids.split(",") if value]
            if not teacher_tokens:
                raise ValueError("--eager-teacher-token-ids must contain at least one token")
            if args.capture_eager_decode_layer_boundaries is not None:
                if tuple(layer_indices) != (0,) or not model.reduced_probe:
                    raise ValueError("eager decode boundary capture requires the layer-0 reduced probe")
            current_position, _ = generator._new_position_buffer(int(prompt_ids.numel()))
            eager_outputs = []
            eager_positions = []
            eager_layer_states: dict[int, torch.Tensor] | None = None
            eager_boundary_capture: dict[str, torch.Tensor] | None = None
            for teacher_idx, teacher_token in enumerate(teacher_tokens):
                token_input, _ = generator._new_token_buffer(teacher_token, slot=0)
                eager_positions.append(int(first_rank(current_position).reshape(-1)[0].item()))
                final_teacher = teacher_idx == len(teacher_tokens) - 1
                capture_states = (
                    {} if args.capture_eager_decode_layer_states is not None and final_teacher else None
                )
                if args.capture_eager_decode_layer_boundaries is not None and final_teacher:
                    eager_boundary_capture = {}
                    model.layers[0]._decode_boundary_capture = eager_boundary_capture
                eager_logits = model.decode_forward(
                    token_input,
                    current_position,
                    slot=0,
                    increment_position=True,
                    capture_last_token_by_layer=capture_states,
                )
                if eager_boundary_capture is not None and final_teacher:
                    delattr(model.layers[0], "_decode_boundary_capture")
                if capture_states is not None:
                    eager_layer_states = capture_states
                ttnn.synchronize_device(mesh)
                capture_streaming_cache_snapshot(f"post_teacher_{teacher_idx}")
                eager_host_logits = model.gather_logits_for_host(eager_logits)
                eager_outputs.append(int(torch.argmax(eager_host_logits[0]).item()))
                ttnn.deallocate(eager_logits)
                ttnn.deallocate(token_input)
            artifact["eager_teacher_token_ids"] = teacher_tokens
            artifact["eager_decode_positions"] = eager_positions
            artifact["eager_decode_output_tokens"] = eager_outputs
            save_streaming_kv_capture()
            if args.capture_eager_decode_layer_states is not None:
                assert eager_layer_states is not None
                expected_capture_keys = {-1, *layer_indices}
                if set(eager_layer_states) != expected_capture_keys:
                    raise RuntimeError(
                        f"captured eager decode keys {sorted(eager_layer_states)} do not match "
                        f"{sorted(expected_capture_keys)}"
                    )
                args.capture_eager_decode_layer_states.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "schema_version": 1,
                        "runtime": "ttnn-quietbox2-tp4-eager-decode",
                        "checkpoint": str(args.checkpoint),
                        "prompt_token_ids": prompt_ids.tolist(),
                        "decode_position": eager_positions[-1],
                        "decode_input_token": teacher_tokens[-1],
                        "deployment_mode": args.deployment_mode,
                        "embedding_last_token": eager_layer_states.pop(-1),
                        "layer_last_token": eager_layer_states,
                    },
                    args.capture_eager_decode_layer_states,
                )
                artifact["eager_decode_layer_state_capture"] = str(
                    args.capture_eager_decode_layer_states.resolve()
                )
            if args.capture_eager_decode_layer_boundaries is not None:
                assert eager_boundary_capture is not None
                expected_boundaries = {
                    "attention_post",
                    "attention_comb",
                    "attention_collapsed",
                    "attention_input",
                    "query_rank",
                    "kv_rank",
                    "query_heads",
                    "kv_heads",
                    "local_kv_bank",
                    "attention_heads",
                    "attention_heads_inverse_rope",
                    "output_lora",
                    "attention_output",
                    "attention_streams",
                    "ffn_post",
                    "ffn_comb",
                    "ffn_collapsed",
                    "ffn_input",
                    "ffn_output",
                    "layer_output",
                }
                if set(eager_boundary_capture) != expected_boundaries:
                    raise RuntimeError(
                        f"captured eager decode boundaries {sorted(eager_boundary_capture)} do not match "
                        f"{sorted(expected_boundaries)}"
                    )
                args.capture_eager_decode_layer_boundaries.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "schema_version": 1,
                        "runtime": "ttnn-quietbox2-tp4-eager-decode-boundaries",
                        "checkpoint": str(args.checkpoint),
                        "prompt_token_ids": prompt_ids.tolist(),
                        "decode_position": eager_positions[-1],
                        "decode_input_token": teacher_tokens[-1],
                        "deployment_mode": args.deployment_mode,
                        "layer": 0,
                        "boundary_last_token": eager_boundary_capture,
                    },
                    args.capture_eager_decode_layer_boundaries,
                )
                artifact["eager_decode_layer_boundary_capture"] = str(
                    args.capture_eager_decode_layer_boundaries.resolve()
                )
            artifact["status"] = "passed"
            ttnn.deallocate(current_position)
            return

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
