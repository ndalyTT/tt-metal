"""Run one real-checkpoint HF-vs-TTNN functional-decoder layer gate.

The caller owns TT device reset/recovery and must provide the physical 2x2 mesh
descriptor through ``TT_MESH_GRAPH_DESC_PATH``. This tool opens the true parent
mesh, creates a single 1x1 submesh, and closes the parent in a ``finally`` block.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tracy import signpost

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.checkpoint import LayerCheckpoint
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.config import DeepSeekV4FlashConfig
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.reference import ReferenceDecoder
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.functional_decoder import (
    FunctionalDecoder,
    HostLayerWeights,
)
from models.common.utility_functions import comp_pcc


def _reverse_page_permutation(page_count: int) -> tuple[int, ...]:
    return tuple(range(page_count - 1, -1, -1))


def _page_table_record(permutation: tuple[int, ...] | None, page_count: int) -> dict[str, object]:
    table = tuple(range(page_count)) if permutation is None else permutation
    encoded = ",".join(str(page) for page in table).encode()
    return {
        "algorithm": "identity" if permutation is None else "reverse",
        "page_count": page_count,
        "non_identity": table != tuple(range(page_count)),
        "first_pages": list(table[: min(8, page_count)]),
        "last_pages": list(table[max(0, page_count - 8) :]),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=1)
    parser.add_argument("--max-context", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--trace-region-size",
        type=int,
        default=268435456,
        help="trace reservation in bytes (256 MiB covers the measured batch-32 trace)",
    )
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--minimum-pcc", type=float, default=0.995)
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument(
        "--device-zero-input",
        action="store_true",
        help="construct hidden streams directly on device (requires --skip-reference)",
    )
    parser.add_argument("--debug-router", action="store_true")
    parser.add_argument(
        "--permute-pages",
        action="store_true",
        help="reverse logical-to-physical local/compressed page tables",
    )
    parser.add_argument(
        "--prefill-warmup-replays",
        type=int,
        default=0,
        help="number of identical prefill passes before the measured/signposted pass",
    )
    parser.add_argument(
        "--streaming-block-start",
        type=int,
        help="exercise the exact 128-token cache-backed block path at this aligned logical position",
    )
    parser.add_argument(
        "--decode-position",
        type=int,
        help="device current position; defaults to seq-len (non-default requires --skip-reference)",
    )
    parser.add_argument(
        "--artifact-json",
        type=Path,
        help="write structured metrics and provenance to this path",
    )
    parser.add_argument(
        "--flush-device-profiler",
        action="store_true",
        help="drain profiler buffers before and after each measured signpost window",
    )
    parser.add_argument(
        "--decode-trace-replays",
        type=int,
        default=0,
        help="after prefill, compare one traced decode token and time this many replays",
    )
    parser.add_argument(
        "--advancing-decode-steps",
        type=int,
        default=0,
        help="additional traced steps with in-place hidden/id/current-position updates and HF PCC",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DeepSeekV4FlashConfig.from_json(args.checkpoint / "config.json")
    streaming_end = args.seq_len if args.streaming_block_start is None else args.streaming_block_start + args.seq_len
    decode_position = streaming_end if args.decode_position is None else args.decode_position
    if not 0 <= decode_position < args.max_context:
        raise ValueError(f"decode position {decode_position} outside max context {args.max_context}")
    if decode_position != streaming_end and not args.skip_reference:
        raise ValueError("a non-contiguous --decode-position requires --skip-reference")
    if args.batch_size <= 0:
        raise ValueError(f"batch size must be positive, got {args.batch_size}")
    if args.debug_router and args.batch_size != 1:
        raise ValueError("--debug-router currently requires --batch-size 1")
    if args.device_zero_input and not args.skip_reference:
        raise ValueError("--device-zero-input requires --skip-reference")
    if args.streaming_block_start is not None:
        if args.batch_size != 1 or args.seq_len != 128:
            raise ValueError("--streaming-block-start requires --batch-size 1 and --seq-len 128")
        if args.streaming_block_start < 0 or args.streaming_block_start % 128:
            raise ValueError("--streaming-block-start must be a non-negative multiple of 128")
        if args.streaming_block_start + args.seq_len > args.max_context:
            raise ValueError("streaming block exceeds max context")
    if args.advancing_decode_steps < 0:
        raise ValueError("--advancing-decode-steps must be nonnegative")
    if args.advancing_decode_steps:
        if args.skip_reference or args.batch_size != 1 or not args.decode_trace_replays:
            raise ValueError("--advancing-decode-steps requires reference, batch size 1, and --decode-trace-replays")
        if decode_position != args.seq_len:
            raise ValueError("advancing decode requires a contiguous initial decode position")
        if decode_position + args.advancing_decode_steps >= args.max_context:
            raise ValueError("advancing decode steps exceed max context")

    local_page_count = math.ceil(args.max_context / config.page_size)
    local_page_permutation = _reverse_page_permutation(local_page_count) if args.permute_pages else None
    compressed_page_count = 0
    compressed_page_permutation = None
    if config.layer_kind(args.layer).compress_ratio:
        compressed_rows = math.ceil(args.max_context / config.layer_kind(args.layer).compress_ratio)
        compressed_page_count = math.ceil(compressed_rows / config.page_size)
        if args.permute_pages:
            compressed_page_permutation = _reverse_page_permutation(compressed_page_count)
    metrics = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "checkpoint": str(args.checkpoint.resolve()),
        "mesh_graph_descriptor": os.environ.get("TT_MESH_GRAPH_DESC_PATH"),
        "ttnn_config": str(ttnn.CONFIG),
        "layer": args.layer,
        "layer_kind": {
            "attention": config.layer_kind(args.layer).attention.value,
            "router": config.layer_kind(args.layer).router.value,
        },
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "trace_region_size": args.trace_region_size,
        "max_context": args.max_context,
        "decode_position": decode_position,
        "seed": args.seed,
        "minimum_pcc": args.minimum_pcc,
        "prefill_warmup_replays": args.prefill_warmup_replays,
        "streaming_block_start": args.streaming_block_start,
        "decode_trace_replays": args.decode_trace_replays,
        "device_zero_input": args.device_zero_input,
        "advancing_decode_steps": args.advancing_decode_steps,
        "page_tables": {
            "local": _page_table_record(local_page_permutation, local_page_count),
            "compressed": (
                _page_table_record(compressed_page_permutation, compressed_page_count)
                if compressed_page_count
                else None
            ),
            "compressor_history": "identity (internal exact logical-row history)",
            "indexer_history": "identity (internal exact logical-row history)",
        },
        "status": "failed",
    }
    torch.manual_seed(args.seed)
    hidden = None
    if not args.device_zero_input:
        hidden = torch.randn(
            args.batch_size,
            args.seq_len,
            config.hc_mult,
            config.hidden_size,
            dtype=torch.bfloat16,
        )
    input_ids = torch.randint(
        0,
        config.vocab_size,
        (args.batch_size, args.seq_len),
        dtype=torch.int32,
    )
    decode_hidden = None
    if not args.device_zero_input:
        decode_hidden = torch.randn(
            args.batch_size,
            1,
            config.hc_mult,
            config.hidden_size,
            dtype=torch.bfloat16,
        )
    decode_input_ids = torch.randint(
        0,
        config.vocab_size,
        (args.batch_size, 1),
        dtype=torch.int32,
    )
    advancing_hidden = [
        torch.randn(1, 1, config.hc_mult, config.hidden_size, dtype=torch.bfloat16)
        for _ in range(args.advancing_decode_steps)
    ]
    advancing_input_ids = [
        torch.randint(0, config.vocab_size, (1, 1), dtype=torch.int32) for _ in range(args.advancing_decode_steps)
    ]

    start = time.perf_counter()
    print(f"REAL_GATE materialize layer={args.layer}", flush=True)
    state, w1, w2, w3 = LayerCheckpoint(args.checkpoint, args.layer, config).materialize()
    metrics["materialize_seconds"] = time.perf_counter() - start
    print(f"REAL_GATE materialize_seconds={metrics['materialize_seconds']:.3f}", flush=True)

    parent = None
    trace = None
    try:
        parent = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(2, 2),
            trace_region_size=args.trace_region_size,
        )
        device = parent.create_submesh(ttnn.MeshShape(1, 1))

        def flush_device_profiler() -> None:
            # Keep profiler scope identical to execution scope.  Reading the
            # opened 2x2 parent fans out to three inactive devices and can
            # deadlock its shared dispatch/profiler queues.
            ttnn.synchronize_device(device)
            ttnn.ReadDeviceProfiler(device)
            ttnn.synchronize_device(device)

        build_start = time.perf_counter()
        decoder = FunctionalDecoder(
            device,
            args.layer,
            HostLayerWeights(state, w1, w2, w3),
            config=config,
            max_context=args.max_context,
            max_batch_size=args.batch_size,
            local_page_permutation=local_page_permutation,
            compressed_page_permutation=compressed_page_permutation,
        )
        ttnn.synchronize_device(device)
        metrics["build_seconds"] = time.perf_counter() - build_start
        memory = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        metrics["dram_after_build"] = {
            "num_banks": memory.num_banks,
            "total_bytes": memory.num_banks * memory.total_bytes_per_bank,
            "allocated_bytes": memory.num_banks * memory.total_bytes_allocated_per_bank,
            "free_bytes": memory.num_banks * memory.total_bytes_free_per_bank,
            "largest_contiguous_free_bytes": memory.num_banks * memory.largest_contiguous_bytes_free_per_bank,
        }
        print(f"REAL_GATE build_seconds={metrics['build_seconds']:.3f}", flush=True)
        print(
            "REAL_GATE dram_after_build "
            f"allocated_gib={metrics['dram_after_build']['allocated_bytes'] / 2**30:.6f} "
            f"free_gib={metrics['dram_after_build']['free_bytes'] / 2**30:.6f} "
            f"largest_contiguous_free_gib="
            f"{metrics['dram_after_build']['largest_contiguous_free_bytes'] / 2**30:.6f}",
            flush=True,
        )
        if args.flush_device_profiler:
            # Weight upload/program construction can exhaust profiler DRAM
            # before the first warmup.  Drain it here so the measured
            # signpost windows retain complete device markers.
            flush_device_profiler()

        plan = decoder.prepare_prefill(args.seq_len, input_ids)
        hidden_tt = (
            ttnn.zeros(
                [args.batch_size, args.seq_len, config.hc_mult, config.hidden_size],
                device=device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if args.device_zero_input
            else ttnn.from_torch(
                hidden,
                device=device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
        )
        tt_router_capture = []
        tt_attention_capture = []
        tt_decode_attention_capture = []
        tt_attention_core_capture = []
        tt_compressor_capture = []
        tt_gathered_attention_capture = []
        tt_hc_post_capture = []
        if args.debug_router:
            original_moe_forward = decoder.moe.forward
            original_attention_forward = decoder._attention_prefill
            original_decode_attention_forward = decoder._attention_decode
            original_grouped_projection = decoder._grouped_output_projection
            original_compress_prefill = decoder._compress_prefill
            original_gathered_attention = decoder._gathered_attention
            original_hc_post = decoder._hc_post

            def capture_moe_forward(moe_input, selected, weights):
                tt_router_capture.append((moe_input, selected, weights))
                return original_moe_forward(moe_input, selected, weights)

            def capture_attention_forward(attention_input, prefill_plan):
                output = original_attention_forward(attention_input, prefill_plan)
                tt_attention_capture.append((attention_input, output))
                return output

            def capture_decode_attention_forward(attention_input, current_pos):
                output = original_decode_attention_forward(attention_input, current_pos)
                tt_decode_attention_capture.append((attention_input, output))
                return output

            def capture_grouped_projection(attention, seq_len):
                tt_attention_core_capture.append(attention)
                return original_grouped_projection(attention, seq_len)

            def capture_compress_prefill(*compress_args, **compress_kwargs):
                output = original_compress_prefill(*compress_args, **compress_kwargs)
                tt_compressor_capture.append(output)
                return output

            def capture_gathered_attention(q, bank, indices, mask):
                output = original_gathered_attention(q, bank, indices, mask)
                tt_gathered_attention_capture.append((q, bank, indices, mask, output))
                return output

            def capture_hc_post(output, residual, post, comb):
                result = original_hc_post(output, residual, post, comb)
                tt_hc_post_capture.append(result)
                return result

            decoder.moe.forward = capture_moe_forward
            decoder._attention_prefill = capture_attention_forward
            decoder._attention_decode = capture_decode_attention_forward
            decoder._grouped_output_projection = capture_grouped_projection
            decoder._compress_prefill = capture_compress_prefill
            decoder._gathered_attention = capture_gathered_attention
            decoder._hc_post = capture_hc_post

        def execute_prefill():
            if args.streaming_block_start is None:
                return decoder.prefill_forward(hidden_tt, plan)
            for prefix_start in range(0, args.streaming_block_start, args.seq_len):
                prefix_positions = decoder._to_tt(
                    torch.arange(prefix_start, prefix_start + args.seq_len, dtype=torch.int32).reshape(1, -1),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                decoder.prefill_forward_block(
                    hidden_tt,
                    plan.input_ids,
                    prefix_positions,
                    block_start=prefix_start,
                )
            positions = decoder._to_tt(
                torch.arange(
                    args.streaming_block_start,
                    args.streaming_block_start + args.seq_len,
                    dtype=torch.int32,
                ).reshape(1, -1),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            return decoder.prefill_forward_block(
                hidden_tt,
                plan.input_ids,
                positions,
                block_start=args.streaming_block_start,
            )

        for _ in range(args.prefill_warmup_replays):
            execute_prefill()
            ttnn.synchronize_device(device)
        if args.flush_device_profiler:
            flush_device_profiler()
        ttnn.synchronize_device(device)
        signpost("PERF_PREFILL")
        forward_start = time.perf_counter()
        actual_tt = execute_prefill()
        ttnn.synchronize_device(device)
        signpost("PERF_PREFILL_END")
        forward_seconds = time.perf_counter() - forward_start
        if args.flush_device_profiler:
            flush_device_profiler()
        metrics["warmed_prefill_seconds"] = forward_seconds
        actual = None if args.skip_reference else ttnn.to_torch(actual_tt).float()
        print(f"REAL_GATE tt_prefill_seconds={forward_seconds:.3f}", flush=True)

        decode_actual = decode_repeated = None
        if args.decode_trace_replays:
            decode_hidden_tt = (
                ttnn.zeros(
                    [args.batch_size, 1, config.hc_mult, config.hidden_size],
                    device=device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                if args.device_zero_input
                else ttnn.from_torch(
                    decode_hidden,
                    device=device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                )
            )
            decode_input_ids_tt = ttnn.from_torch(
                decode_input_ids,
                device=device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            current_pos_tt = ttnn.from_torch(
                torch.full((args.batch_size,), decode_position, dtype=torch.int32),
                device=device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            advancing_host_tensors = [
                (
                    ttnn.from_torch(
                        step_hidden,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                    ),
                    ttnn.from_torch(
                        step_ids,
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    ),
                    ttnn.from_torch(
                        torch.tensor([args.seq_len + step], dtype=torch.int32),
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    ),
                )
                for step, (step_hidden, step_ids) in enumerate(
                    zip(advancing_hidden, advancing_input_ids, strict=True), start=1
                )
            ]
            trace_start = time.perf_counter()
            trace = decoder.capture_decode_trace(
                decode_hidden_tt,
                decode_input_ids_tt,
                current_pos_tt,
            )
            ttnn.synchronize_device(device)
            if args.flush_device_profiler:
                flush_device_profiler()
            metrics["decode_trace_capture_seconds"] = time.perf_counter() - trace_start
            print(
                f"REAL_GATE decode_trace_capture_seconds={metrics['decode_trace_capture_seconds']:.3f}",
                flush=True,
            )
            ttnn.synchronize_device(device)
            signpost("PERF_DECODE")
            replay_start = time.perf_counter()
            for _ in range(args.decode_trace_replays):
                trace.execute(device, blocking=False)
            ttnn.synchronize_device(device)
            replay_seconds = time.perf_counter() - replay_start
            signpost("PERF_DECODE_END")
            if args.flush_device_profiler:
                flush_device_profiler()
            trace.execute(device, blocking=True)
            decode_actual = ttnn.to_torch(trace.output).float().clone()
            trace.execute(device, blocking=True)
            decode_repeated = ttnn.to_torch(trace.output).float().clone()
            metrics["traced_decode_total_seconds"] = replay_seconds
            metrics["traced_decode_average_seconds"] = replay_seconds / args.decode_trace_replays
            metrics["traced_decode_deterministic"] = torch.equal(decode_actual, decode_repeated)
            metrics["traced_decode_validation_replays"] = 2
            print(
                f"REAL_GATE traced_decode_replays={args.decode_trace_replays} "
                f"total_seconds={replay_seconds:.6f} "
                f"average_seconds={replay_seconds / args.decode_trace_replays:.6f}",
                flush=True,
            )
            print(
                f"REAL_GATE traced_decode_deterministic={metrics['traced_decode_deterministic']}",
                flush=True,
            )

        if not args.skip_reference:
            source = dict(state)
            source.update(expert_w1=w1, expert_w2=w2, expert_w3=w3)
            reference = ReferenceDecoder.from_state_dict(source, args.layer, config=config)
            reference_cache = reference.new_cache() if args.decode_trace_replays else None
            reference_router_capture = []
            reference_attention_capture = []
            reference_attention_core_capture = []
            reference_compressor_capture = []
            reference_ffn_input_capture = []
            hook = None
            attention_hook = None
            attention_core_hook = None
            compressor_hook = None
            ffn_pre_hook = None
            if args.debug_router:
                hook = reference.layer.mlp.gate.register_forward_hook(
                    lambda _module, inputs, output: reference_router_capture.append((inputs[0], output[1], output[2]))
                )
                attention_hook = reference.layer.self_attn.register_forward_hook(
                    lambda _module, inputs, output: reference_attention_capture.append((inputs[0], output[0]))
                )
                attention_core_hook = reference.layer.self_attn.o_a_proj.register_forward_pre_hook(
                    lambda _module, inputs: reference_attention_core_capture.append(inputs[0])
                )
                compressor_hook = reference.layer.self_attn.compressor.register_forward_hook(
                    lambda _module, inputs, output: reference_compressor_capture.append(output[0])
                )
                ffn_pre_hook = reference.layer.ffn_hc.register_forward_pre_hook(
                    lambda _module, inputs: reference_ffn_input_capture.append(inputs[0])
                )
            reference_start = time.perf_counter()
            reference_hidden = hidden
            reference_input_ids = input_ids
            if args.streaming_block_start:
                block_count = args.streaming_block_start // args.seq_len + 1
                reference_hidden = torch.cat([hidden] * block_count, dim=1)
                reference_input_ids = torch.cat([input_ids] * block_count, dim=1)
            expected, _ = reference.prefill_forward(reference_hidden, reference_input_ids, cache=reference_cache)
            if args.streaming_block_start:
                expected = expected[:, -args.seq_len :]
            if hook is not None:
                hook.remove()
                attention_hook.remove()
                attention_core_hook.remove()
                compressor_hook.remove()
                ffn_pre_hook.remove()
            reference_seconds = time.perf_counter() - reference_start
            passing, message = comp_pcc(expected.float(), actual, pcc=args.minimum_pcc)
            max_abs = (expected.float() - actual).abs().max().item()
            metrics["prefill_pcc"] = float(message)
            metrics["prefill_pcc_pass"] = passing
            metrics["prefill_max_abs"] = max_abs
            print(f"REAL_GATE reference_seconds={reference_seconds:.3f}", flush=True)
            print(f"REAL_GATE pcc_pass={passing} {message}", flush=True)
            print(f"REAL_GATE max_abs={max_abs:.8f}", flush=True)
            decode_passing = True
            if args.decode_trace_replays:
                reference_decode_attention_capture = []
                reference_decode_ffn_input_capture = []
                reference_decode_router_capture = []
                decode_attention_hook = None
                decode_ffn_pre_hook = None
                decode_router_hook = None
                if args.debug_router:
                    decode_attention_hook = reference.layer.self_attn.register_forward_hook(
                        lambda _module, inputs, output: reference_decode_attention_capture.append(
                            (inputs[0], output[0])
                        )
                    )
                    decode_ffn_pre_hook = reference.layer.ffn_hc.register_forward_pre_hook(
                        lambda _module, inputs: reference_decode_ffn_input_capture.append(inputs[0])
                    )
                    decode_router_hook = reference.layer.mlp.gate.register_forward_hook(
                        lambda _module, inputs, output: reference_decode_router_capture.append(
                            (inputs[0], output[1], output[2])
                        )
                    )
                decode_reference_start = time.perf_counter()
                decode_expected = reference.decode_forward(
                    decode_hidden,
                    decode_input_ids,
                    decode_position,
                    reference_cache,
                )
                if decode_attention_hook is not None:
                    decode_attention_hook.remove()
                    decode_ffn_pre_hook.remove()
                    decode_router_hook.remove()
                decode_reference_seconds = time.perf_counter() - decode_reference_start
                decode_passing, decode_message = comp_pcc(decode_expected.float(), decode_actual, pcc=args.minimum_pcc)
                decode_max_abs = (decode_expected.float() - decode_actual).abs().max().item()
                metrics["decode_pcc"] = float(decode_message)
                metrics["decode_pcc_pass"] = decode_passing
                metrics["decode_max_abs"] = decode_max_abs
                print(f"REAL_GATE decode_reference_seconds={decode_reference_seconds:.6f}", flush=True)
                print(f"REAL_GATE decode_pcc_pass={decode_passing} {decode_message}", flush=True)
                print(f"REAL_GATE decode_max_abs={decode_max_abs:.8f}", flush=True)
                if args.advancing_decode_steps:
                    advancing_results = []
                    logical_positions = [args.seq_len]
                    for step, (step_hidden, step_ids, host_tensors) in enumerate(
                        zip(
                            advancing_hidden,
                            advancing_input_ids,
                            advancing_host_tensors,
                            strict=True,
                        ),
                        start=1,
                    ):
                        position = args.seq_len + step
                        hidden_host, ids_host, position_host = host_tensors
                        ttnn.copy_host_to_device_tensor(hidden_host, decode_hidden_tt)
                        ttnn.copy_host_to_device_tensor(ids_host, decode_input_ids_tt)
                        ttnn.copy_host_to_device_tensor(position_host, current_pos_tt)
                        trace.execute(device, blocking=True)
                        step_actual = ttnn.to_torch(trace.output).float().clone()
                        step_expected = reference.decode_forward(
                            step_hidden,
                            step_ids,
                            position,
                            reference_cache,
                        )
                        step_pass, step_message = comp_pcc(step_expected.float(), step_actual, pcc=args.minimum_pcc)
                        step_max_abs = (step_expected.float() - step_actual).abs().max().item()
                        advancing_results.append(
                            {
                                "position": position,
                                "pcc": float(step_message),
                                "pcc_pass": step_pass,
                                "max_abs": step_max_abs,
                            }
                        )
                        logical_positions.append(position)
                        if not step_pass:
                            decode_passing = False

                    trace.release(device)
                    trace = None
                    cache_rows = []
                    for position in logical_positions:
                        physical_row = (
                            decoder.cache.local.host_page_table[position // config.page_size] * config.page_size
                            + position % config.page_size
                        )
                        flat_cache = ttnn.reshape(
                            decoder.cache.local.tensor,
                            [decoder.cache.local.rows, config.head_dim],
                        )
                        row = ttnn.to_torch(
                            ttnn.slice(
                                flat_cache,
                                [physical_row, 0],
                                [physical_row + 1, config.head_dim],
                            )
                        ).float()
                        cache_rows.append(row)
                    distinct_slots = all(
                        not torch.equal(cache_rows[index - 1], cache_rows[index]) for index in range(1, len(cache_rows))
                    )
                    metrics["advancing_decode"] = {
                        "results": advancing_results,
                        "distinct_physical_cache_slots": distinct_slots,
                        "logical_to_physical_rows": {
                            str(position): (
                                decoder.cache.local.host_page_table[position // config.page_size] * config.page_size
                                + position % config.page_size
                            )
                            for position in logical_positions
                        },
                    }
                    if not distinct_slots:
                        decode_passing = False
                    print(
                        f"REAL_GATE advancing_decode={advancing_results} "
                        f"distinct_physical_cache_slots={distinct_slots}",
                        flush=True,
                    )
                if args.debug_router:
                    tt_decode_attention_input = (
                        ttnn.to_torch(tt_decode_attention_capture[0][0]).float().reshape(-1, config.hidden_size)
                    )
                    tt_decode_attention_output = (
                        ttnn.to_torch(tt_decode_attention_capture[0][1]).float().reshape(-1, config.hidden_size)
                    )
                    ref_decode_attention_input = (
                        reference_decode_attention_capture[0][0].float().reshape(-1, config.hidden_size)
                    )
                    ref_decode_attention_output = (
                        reference_decode_attention_capture[0][1].float().reshape(-1, config.hidden_size)
                    )
                    _, decode_attention_input_message = comp_pcc(
                        ref_decode_attention_input, tt_decode_attention_input, pcc=0.0
                    )
                    _, decode_attention_output_message = comp_pcc(
                        ref_decode_attention_output, tt_decode_attention_output, pcc=0.0
                    )
                    tt_decode_first_streams = ttnn.to_torch(tt_hc_post_capture[2]).float()
                    ref_decode_first_streams = reference_decode_ffn_input_capture[0].float()
                    _, decode_first_streams_message = comp_pcc(
                        ref_decode_first_streams, tt_decode_first_streams, pcc=0.0
                    )
                    print(
                        f"REAL_GATE decode_attention_input_pcc={decode_attention_input_message}",
                        flush=True,
                    )
                    print(
                        f"REAL_GATE decode_attention_output_pcc={decode_attention_output_message}",
                        flush=True,
                    )
                    print(
                        f"REAL_GATE decode_first_streams_pcc={decode_first_streams_message}",
                        flush=True,
                    )
                    prefill_router_calls = (args.seq_len + 31) // 32
                    tt_decode_moe_input, tt_decode_indices, tt_decode_weights = tt_router_capture[prefill_router_calls]
                    tt_decode_moe_input = ttnn.to_torch(tt_decode_moe_input).float().reshape(-1, config.hidden_size)
                    tt_decode_indices = ttnn.to_torch(tt_decode_indices).long().reshape(-1, config.num_experts_per_tok)
                    tt_decode_weights = ttnn.to_torch(tt_decode_weights).float().reshape(-1, config.num_experts_per_tok)
                    ref_decode_moe_input, ref_decode_weights, ref_decode_indices = reference_decode_router_capture[0]
                    ref_decode_moe_input = ref_decode_moe_input.float().reshape(-1, config.hidden_size)
                    ref_decode_indices = ref_decode_indices.long().reshape(-1, config.num_experts_per_tok)
                    ref_decode_weights = ref_decode_weights.float().reshape(-1, config.num_experts_per_tok)
                    _, decode_router_input_message = comp_pcc(ref_decode_moe_input, tt_decode_moe_input, pcc=0.0)
                    print(
                        f"REAL_GATE decode_router_input_pcc={decode_router_input_message}",
                        flush=True,
                    )
                    print(
                        f"REAL_GATE decode_router_indices_tt={tt_decode_indices.tolist()} "
                        f"ref={ref_decode_indices.tolist()}",
                        flush=True,
                    )
                    print(
                        f"REAL_GATE decode_router_weights_tt={tt_decode_weights.tolist()} "
                        f"ref={ref_decode_weights.tolist()}",
                        flush=True,
                    )
                    gate_prefix = f"layers.{args.layer}.ffn.gate"
                    host_logits_from_tt = torch.nn.functional.linear(
                        tt_decode_moe_input.to(state[f"{gate_prefix}.weight"].dtype),
                        state[f"{gate_prefix}.weight"],
                    )
                    host_scores_from_tt = torch.sqrt(torch.nn.functional.softplus(host_logits_from_tt))
                    host_indices_from_tt = torch.topk(
                        host_scores_from_tt.float() + state[f"{gate_prefix}.bias"].float(),
                        config.num_experts_per_tok,
                        dim=-1,
                        sorted=False,
                    ).indices
                    print(
                        f"REAL_GATE decode_router_host_from_tt_indices={host_indices_from_tt.tolist()}",
                        flush=True,
                    )
            if args.debug_router:
                prefill_router_calls = (args.seq_len + 31) // 32
                tt_moe_input = torch.cat(
                    [ttnn.to_torch(item[0]).float() for item in tt_router_capture[:prefill_router_calls]],
                    dim=2,
                ).reshape(-1, config.hidden_size)
                tt_indices = torch.cat(
                    [ttnn.to_torch(item[1]).long() for item in tt_router_capture[:prefill_router_calls]],
                    dim=2,
                ).reshape(-1, config.num_experts_per_tok)
                tt_weights = torch.cat(
                    [ttnn.to_torch(item[2]).float() for item in tt_router_capture[:prefill_router_calls]],
                    dim=2,
                ).reshape(-1, config.num_experts_per_tok)
                ref_moe_input, ref_weights, ref_indices = reference_router_capture[0]
                ref_moe_input = ref_moe_input.float().reshape(-1, config.hidden_size)
                ref_indices = ref_indices.long().reshape(-1, config.num_experts_per_tok)
                ref_weights = ref_weights.float().reshape(-1, config.num_experts_per_tok)
                input_pass, input_message = comp_pcc(ref_moe_input, tt_moe_input, pcc=0.0)
                tt_attention_input = ttnn.to_torch(tt_attention_capture[0][0]).float().reshape(-1, config.hidden_size)
                tt_attention_output = ttnn.to_torch(tt_attention_capture[0][1]).float().reshape(-1, config.hidden_size)
                tt_first_streams = ttnn.to_torch(tt_hc_post_capture[0]).float()
                ref_attention_input = reference_attention_capture[0][0].float().reshape(-1, config.hidden_size)
                ref_attention_output = reference_attention_capture[0][1].float().reshape(-1, config.hidden_size)
                tt_attention_core = ttnn.to_torch(tt_attention_core_capture[0]).float()
                tt_attention_core = tt_attention_core.permute(0, 2, 1, 3).reshape(
                    1, args.seq_len, config.o_groups, config.grouped_attention_width
                )
                ref_attention_core = reference_attention_core_capture[0].float()
                tt_compressed = ttnn.to_torch(tt_compressor_capture[0]).float()
                ref_compressed = reference_compressor_capture[0].float()
                (
                    gathered_q,
                    gathered_bank,
                    gathered_indices,
                    gathered_mask,
                    gathered_output,
                ) = tt_gathered_attention_capture[0]
                gathered_q = ttnn.to_torch(gathered_q).float().permute(2, 1, 0, 3)
                gathered_bank = ttnn.to_torch(gathered_bank).float().reshape(-1, config.head_dim)
                gathered_indices = ttnn.to_torch(gathered_indices).long().reshape(args.seq_len, -1)
                gathered_mask = ttnn.to_torch(gathered_mask).float().reshape(args.seq_len, 1, 1, -1)
                safe_gathered_indices = torch.where(
                    gathered_mask[:, 0, 0] == 0,
                    gathered_indices,
                    torch.zeros_like(gathered_indices),
                )
                gathered_values = gathered_bank[safe_gathered_indices].reshape(args.seq_len, 1, -1, config.head_dim)
                gathered_logits = torch.matmul(gathered_q, gathered_values.transpose(-1, -2)) * (
                    config.head_dim**-0.5
                )
                gathered_logits = gathered_logits + gathered_mask
                sink = ttnn.to_torch(decoder.attention_sink).float().expand(args.seq_len, -1, -1, -1)
                gathered_probs = torch.softmax(torch.cat((gathered_logits, sink), dim=-1), dim=-1)[..., :-1]
                gathered_expected = torch.matmul(gathered_probs, gathered_values).permute(2, 1, 0, 3)
                gathered_actual = ttnn.to_torch(gathered_output).float()
                ref_first_streams = reference_ffn_input_capture[0].float()
                _, attention_input_message = comp_pcc(ref_attention_input, tt_attention_input, pcc=0.0)
                _, attention_output_message = comp_pcc(ref_attention_output, tt_attention_output, pcc=0.0)
                _, attention_core_message = comp_pcc(ref_attention_core, tt_attention_core, pcc=0.0)
                _, compressor_message = comp_pcc(ref_compressed, tt_compressed, pcc=0.0)
                _, gathered_message = comp_pcc(gathered_expected, gathered_actual, pcc=0.0)
                _, first_stream_message = comp_pcc(ref_first_streams, tt_first_streams, pcc=0.0)
                print(f"REAL_GATE attention_input_pcc={attention_input_message}", flush=True)
                print(f"REAL_GATE compressor_pcc={compressor_message}", flush=True)
                print(f"REAL_GATE gathered_sdpa_pcc={gathered_message}", flush=True)
                print(f"REAL_GATE attention_core_pcc={attention_core_message}", flush=True)
                print(f"REAL_GATE attention_output_pcc={attention_output_message}", flush=True)
                for token in range(args.seq_len):
                    _, token_core_message = comp_pcc(ref_attention_core[:, token], tt_attention_core[:, token], pcc=0.0)
                    _, token_output_message = comp_pcc(ref_attention_output[token], tt_attention_output[token], pcc=0.0)
                    print(
                        f"REAL_GATE attention_token={token} core_pcc={token_core_message} "
                        f"output_pcc={token_output_message}",
                        flush=True,
                    )
                    _, token_sdpa_message = comp_pcc(
                        gathered_expected[:, :, token], gathered_actual[:, :, token], pcc=0.0
                    )
                    valid_indices = gathered_indices[token][gathered_mask[token, 0, 0] == 0]
                    print(
                        f"REAL_GATE gathered_token={token} sdpa_pcc={token_sdpa_message} "
                        f"valid_indices={valid_indices.tolist()}",
                        flush=True,
                    )
                print(f"REAL_GATE first_streams_pcc={first_stream_message}", flush=True)
                index_matches = (tt_indices == ref_indices).sum().item()
                print(f"REAL_GATE router_input_pcc={input_message}", flush=True)
                print(
                    f"REAL_GATE router_index_matches={index_matches}/{ref_indices.numel()} "
                    f"tt={tt_indices.tolist()} ref={ref_indices.tolist()}",
                    flush=True,
                )
                print(
                    f"REAL_GATE router_weights_tt={tt_weights.tolist()} ref={ref_weights.tolist()}",
                    flush=True,
                )
            if not passing or not decode_passing:
                raise SystemExit(2)
        metrics["status"] = "passed"
    except BaseException as exc:
        metrics["error_type"] = type(exc).__name__
        metrics["error"] = str(exc)
        raise
    finally:
        if trace is not None and parent is not None:
            trace.release(device)
        if parent is not None:
            # The child shares the parent's command queues.  Drain them and
            # clear the child's in-use state before closing the carved parent.
            parent.quiesce_devices()
            ttnn.close_mesh_device(parent)
        if args.artifact_json is not None:
            args.artifact_json.parent.mkdir(parents=True, exist_ok=True)
            args.artifact_json.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
