"""Oracle-check populated paged decode at the advertised final context position.

This is a decoder-layer cache/addressing gate, not a language-model quality test.
It fills deterministic nonzero local, compressed, indexer, and compressor-history
pages at both ends of their logical ranges, captures/replays the real decoder at
position 1,048,575, and compares the gathered attention result to an independent
Torch implementation.  Short contiguous HF gates cover the surrounding real
decoder math; this gate isolates the part that cannot be populated by a million-
token prefill on one device.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.checkpoint import LayerCheckpoint
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.config import AttentionKind, DeepSeekV4FlashConfig
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.functional_decoder import (
    ATTENTION_MASK_VALUE,
    FunctionalDecoder,
    HostLayerWeights,
    PagedTensor,
)
from models.common.utility_functions import comp_pcc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--max-context", type=int, default=1_048_576)
    parser.add_argument("--trace-region-size", type=int, default=268_435_456)
    parser.add_argument("--trace-replays", type=int, default=3)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--minimum-pcc", type=float, default=0.995)
    parser.add_argument(
        "--gathered-softmax-variant",
        choices=("current", "decoder-config"),
        default="current",
        help="AutoFix diagnostic; production evidence must use current",
    )
    parser.add_argument("--artifact-json", type=Path, required=True)
    return parser.parse_args()


def _table_record(table: tuple[int, ...]) -> dict[str, object]:
    encoded = ",".join(str(page) for page in table).encode()
    identity = tuple(range(len(table)))
    return {
        "algorithm": "reverse",
        "page_count": len(table),
        "non_identity": table != identity,
        "first_pages": list(table[:8]),
        "last_pages": list(table[-8:]),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _page_ranges(page_count: int, edge_pages: int = 16) -> tuple[tuple[int, int], ...]:
    if page_count <= 2 * edge_pages:
        return ((0, page_count),)
    return ((0, edge_pages), (page_count - edge_pages, page_count))


def _seed_pages(
    cache: PagedTensor,
    logical_page_ranges: tuple[tuple[int, int], ...],
    *,
    scale: float,
) -> list[dict[str, object]]:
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
        page_table = ttnn.from_torch(
            torch.tensor(physical_pages, dtype=torch.int32).reshape(1, -1),
            device=cache.tensor.device(),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.experimental.paged_fill_cache(cache.tensor, value, page_table, batch_idx=0)

        sample_offsets = sorted({0, page_count * 16, page_count * 32 - 1})
        samples = []
        flat = ttnn.reshape(cache.tensor, [cache.rows, cache.width])
        for offset in sample_offsets:
            logical_row = first_page * 32 + offset
            logical_page, within_page = divmod(logical_row, 32)
            physical_row = cache.host_page_table[logical_page] * 32 + within_page
            actual = ttnn.to_torch(ttnn.slice(flat, [physical_row, 0], [physical_row + 1, cache.width])).float()
            expected = host.reshape(-1, cache.width)[offset : offset + 1].float()
            passed, pcc = comp_pcc(expected, actual, pcc=0.99999)
            exact = torch.equal(expected, actual)
            if not passed or not exact:
                raise AssertionError(f"cache seed mismatch logical={logical_row} physical={physical_row}: {pcc}")
            samples.append(
                {
                    "logical_row": logical_row,
                    "physical_row": physical_row,
                    "exact": exact,
                }
            )
        full_range_verification = None
        if first_page == 0 and page_count == len(cache.host_page_table):
            page_size = cache.rows // len(cache.host_page_table)
            actual_pages = ttnn.to_torch(cache.tensor).reshape(len(cache.host_page_table), page_size, cache.width)
            expected_pages = torch.empty_like(actual_pages)
            logical_pages = host.reshape(page_count, page_size, cache.width)
            expected_pages[torch.tensor(physical_pages, dtype=torch.long)] = logical_pages
            exact_full = torch.equal(expected_pages, actual_pages)
            full_range_verification = {
                "exact": exact_full,
                "finite": bool(torch.isfinite(actual_pages.float()).all()),
                "element_count": actual_pages.numel(),
            }
            if not exact_full:
                mismatched_rows = torch.any(
                    expected_pages.reshape(-1, cache.width) != actual_pages.reshape(-1, cache.width),
                    dim=-1,
                )
                first_bad = torch.nonzero(mismatched_rows, as_tuple=False).flatten()[:16].tolist()
                raise AssertionError(f"full cache seed verification failed at physical rows {first_bad}")
        records.append(
            {
                "logical_page_start": first_page,
                "logical_page_end": end_page,
                "physical_pages": list(physical_pages),
                "samples": samples,
                "full_range_verification": full_range_verification,
            }
        )
    return records


def _attention_oracle(
    q_host: torch.Tensor,
    bank_host: torch.Tensor,
    indices_host: torch.Tensor,
    mask_host: torch.Tensor,
    actual: torch.Tensor,
    sink_host: torch.Tensor,
    head_dim: int,
) -> dict[str, object]:
    q_host = q_host.float().permute(2, 1, 0, 3)
    bank_host = bank_host.float().reshape(-1, head_dim)
    indices_host = indices_host.long().reshape(q_host.shape[0], -1)
    mask_host = mask_host.float().reshape(q_host.shape[0], 1, 1, -1)
    padded_k = math.ceil(indices_host.shape[-1] / 128) * 128
    if padded_k != indices_host.shape[-1]:
        padding = padded_k - indices_host.shape[-1]
        indices_host = torch.nn.functional.pad(indices_host, (0, padding), value=0)
        mask_host = torch.nn.functional.pad(mask_host, (0, padding), value=ATTENTION_MASK_VALUE)
    safe = torch.where(mask_host[:, 0, 0] == 0, indices_host, torch.zeros_like(indices_host))
    gathered = bank_host[safe].reshape(q_host.shape[0], 1, -1, head_dim)
    logits = torch.matmul(q_host, gathered.transpose(-1, -2)) * head_dim**-0.5
    logits = logits + mask_host
    sink_host = sink_host.float().expand(q_host.shape[0], -1, -1, -1)
    probabilities = torch.softmax(torch.cat((logits, sink_host), dim=-1), dim=-1)[..., :-1]
    expected = torch.matmul(probabilities, gathered).permute(2, 1, 0, 3)
    actual = actual.float()
    expected_finite = bool(torch.isfinite(expected).all())
    actual_finite = bool(torch.isfinite(actual).all())
    bad_bank_rows = ~torch.isfinite(bank_host).all(dim=-1)
    bad_bank_indices = torch.nonzero(bad_bank_rows, as_tuple=False).flatten()
    passed, pcc = comp_pcc(expected, actual, pcc=0.995) if expected_finite and actual_finite else (False, float("nan"))
    return {
        "pcc": float(pcc),
        "pcc_pass": bool(passed),
        "max_abs": float((expected - actual).abs().max()) if expected_finite and actual_finite else float("nan"),
        "q_finite": bool(torch.isfinite(q_host).all()),
        "bank_finite": bool(torch.isfinite(bank_host).all()),
        "bank_nonfinite_row_count": int(bad_bank_rows.sum()),
        "bank_nonfinite_first_rows": bad_bank_indices[:16].tolist(),
        "bank_nonfinite_last_rows": bad_bank_indices[-16:].tolist(),
        "local_bank_nonfinite_row_count": int(bad_bank_rows[:128].sum()),
        "compressed_bank_nonfinite_row_count": int(bad_bank_rows[128:].sum()),
        "logits_finite": bool(torch.isfinite(logits).all()),
        "probabilities_finite": bool(torch.isfinite(probabilities).all()),
        "expected_finite": expected_finite,
        "actual_finite": actual_finite,
        "logits_min": float(logits.min()),
        "logits_max": float(logits.max()),
        "probability_sum_min": float(probabilities.sum(dim=-1).min()),
        "probability_sum_max": float(probabilities.sum(dim=-1).max()),
    }


def main() -> None:
    args = parse_args()
    config = DeepSeekV4FlashConfig.from_json(args.checkpoint / "config.json")
    kind = config.layer_kind(args.layer)
    position = args.max_context - 1
    torch.manual_seed(args.seed)
    metrics: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "checkpoint": str(args.checkpoint.resolve()),
        "mesh_graph_descriptor": os.environ.get("TT_MESH_GRAPH_DESC_PATH"),
        "layer": args.layer,
        "layer_kind": {"attention": kind.attention.value, "router": kind.router.value},
        "max_context": args.max_context,
        "decode_position": position,
        "trace_region_size": args.trace_region_size,
        "trace_replays": args.trace_replays,
        "minimum_pcc": args.minimum_pcc,
        "gathered_softmax_variant": args.gathered_softmax_variant,
        "oracle": "independent Torch gathered-attention math plus exact physical cache samples",
        "status": "failed",
    }

    state, w1, w2, w3 = LayerCheckpoint(args.checkpoint, args.layer, config).materialize()
    local_pages = math.ceil(args.max_context / config.page_size)
    local_permutation = tuple(range(local_pages - 1, -1, -1))
    compressed_permutation = None
    compressed_pages = 0
    if kind.compress_ratio:
        compressed_pages = math.ceil(math.ceil(args.max_context / kind.compress_ratio) / config.page_size)
        compressed_permutation = tuple(range(compressed_pages - 1, -1, -1))
    metrics["page_tables"] = {
        "local": _table_record(local_permutation),
        "compressed": _table_record(compressed_permutation) if compressed_permutation else None,
    }

    parent = None
    trace = None
    try:
        parent = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(2, 2),
            trace_region_size=args.trace_region_size,
        )
        device = parent.create_submesh(ttnn.MeshShape(1, 1))
        decoder = FunctionalDecoder(
            device,
            args.layer,
            HostLayerWeights(state, w1, w2, w3),
            config=config,
            max_context=args.max_context,
            local_page_permutation=local_permutation,
            compressed_page_permutation=compressed_permutation,
        )
        memory = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        metrics["dram_after_build"] = {
            "total_bytes": memory.num_banks * memory.total_bytes_per_bank,
            "allocated_bytes": memory.num_banks * memory.total_bytes_allocated_per_bank,
            "free_bytes": memory.num_banks * memory.total_bytes_free_per_bank,
        }

        seeded: dict[str, object] = {}
        seeded["local"] = _seed_pages(
            decoder.cache.local,
            ((local_pages - 4, local_pages),),
            scale=0.05,
        )
        if decoder.cache.compressed is not None:
            compressed_ranges = (
                ((0, compressed_pages),) if kind.attention is AttentionKind.HCA else _page_ranges(compressed_pages)
            )
            seeded["compressed"] = _seed_pages(
                decoder.cache.compressed,
                compressed_ranges,
                scale=0.5 if kind.attention is AttentionKind.HCA else 0.05,
            )
            raw_pages = math.ceil(
                (2 * kind.compress_ratio if kind.attention is AttentionKind.CSA else kind.compress_ratio)
                / config.page_size
            )
            raw_ranges = ((local_pages - raw_pages, local_pages),)
            seeded["compressor_kv"] = _seed_pages(decoder.cache.compressor_kv, raw_ranges, scale=0.03)
            seeded["compressor_score"] = _seed_pages(decoder.cache.compressor_score, raw_ranges, scale=0.03)
        if decoder.cache.indexer is not None:
            indexer_logical_pages = compressed_pages
            seeded["indexer"] = _seed_pages(
                decoder.cache.indexer,
                _page_ranges(indexer_logical_pages),
                scale=0.05,
            )
            raw_pages = math.ceil((2 * kind.compress_ratio) / config.page_size)
            raw_ranges = ((local_pages - raw_pages, local_pages),)
            seeded["indexer_compressor_kv"] = _seed_pages(decoder.cache.indexer_compressor_kv, raw_ranges, scale=0.03)
            seeded["indexer_compressor_score"] = _seed_pages(
                decoder.cache.indexer_compressor_score, raw_ranges, scale=0.03
            )
        metrics["seeded_cache_ranges"] = seeded

        if kind.attention is AttentionKind.HCA:
            physical = ttnn.to_torch(decoder.cache.compressed.tensor).reshape(
                decoder.cache.compressed.rows, decoder.cache.compressed.width
            )
            logical_rows = []
            for physical_page in decoder.cache.compressed.host_page_table:
                start = physical_page * config.page_size
                logical_rows.append(physical[start : start + config.page_size])
            expected_bank = torch.cat(logical_rows, dim=0)
            gathered = ttnn.to_torch(
                decoder._cache_rows(decoder.cache.compressed, decoder.decode_compressed_ordinals)
            ).reshape(-1, config.head_dim)
            chunked_parts = []
            for start in range(0, decoder.cache.compressed.rows, 1024):
                end = min(start + 1024, decoder.cache.compressed.rows)
                ordinals = ttnn.slice(
                    decoder.decode_compressed_ordinals,
                    [0, start],
                    [1, end],
                )
                chunked_parts.append(decoder._cache_rows(decoder.cache.compressed, ordinals))
            chunked = ttnn.to_torch(ttnn.concat(chunked_parts, dim=1)).reshape(-1, config.head_dim)

            def gather_metrics(actual: torch.Tensor) -> dict[str, object]:
                bad_rows = torch.any(actual != expected_bank, dim=-1)
                bad_indices = torch.nonzero(bad_rows, as_tuple=False).flatten()
                return {
                    "exact": bool(torch.equal(actual, expected_bank)),
                    "finite": bool(torch.isfinite(actual.float()).all()),
                    "mismatched_row_count": int(bad_rows.sum()),
                    "first_mismatched_rows": bad_indices[:16].tolist(),
                }

            metrics["predecode_hca_cache_gather"] = {
                "monolithic": gather_metrics(gathered),
                "chunk_rows": 1024,
                "chunked_then_concat": gather_metrics(chunked),
                "production_strategy": "chunked_then_concat",
            }
            if not metrics["predecode_hca_cache_gather"]["chunked_then_concat"]["exact"]:
                raise AssertionError("chunked HCA compressed-cache gather corrupted seeded rows")

        gathered_capture: list[tuple[ttnn.Tensor, ...]] = []
        eager_gather_capture: dict[str, torch.Tensor] = {}
        eager_compressor_capture: list[torch.Tensor] = []
        gather_call_count = 0
        topk_capture: list[tuple[ttnn.Tensor, ttnn.Tensor]] = []
        original_gather = decoder._gathered_attention
        original_compressor_update = decoder._update_compressor_decode
        original_topk = decoder._indexer_topk

        def capture_compressor_update(*update_args, **update_kwargs):
            output = original_compressor_update(*update_args, **update_kwargs)
            if not eager_compressor_capture:
                eager_compressor_capture.append(ttnn.to_torch(output).clone())
            return output

        def capture_gather(q, bank, indices, mask):
            nonlocal gather_call_count
            original_softmax = ttnn.softmax
            if args.gathered_softmax_variant == "decoder-config":

                def configured_softmax(input_tensor, *softmax_args, **softmax_kwargs):
                    softmax_kwargs["numeric_stable"] = True
                    softmax_kwargs["compute_kernel_config"] = decoder.compute_kernel_config
                    return original_softmax(input_tensor, *softmax_args, **softmax_kwargs)

                ttnn.softmax = configured_softmax
            try:
                output = original_gather(q, bank, indices, mask)
            finally:
                ttnn.softmax = original_softmax
            if gather_call_count == 0:
                # capture_decode_trace performs one synchronized eager warmup
                # before capture.  Snapshot its live intermediates here;
                # transient TT handles inspected after trace replay may point at
                # allocator-reused storage and are not valid oracle evidence.
                eager_gather_capture.update(
                    {
                        "q": ttnn.to_torch(q).clone(),
                        "bank": ttnn.to_torch(bank).clone(),
                        "indices": ttnn.to_torch(indices).clone(),
                        "mask": ttnn.to_torch(mask).clone(),
                        "output": ttnn.to_torch(output).clone(),
                    }
                )
            gather_call_count += 1
            gathered_capture[:] = [(q, bank, indices, mask, output)]
            return output

        def capture_topk(*topk_args, **topk_kwargs):
            result = original_topk(*topk_args, **topk_kwargs)
            topk_capture[:] = [result]
            return result

        decoder._gathered_attention = capture_gather
        decoder._update_compressor_decode = capture_compressor_update
        if kind.attention is AttentionKind.CSA:
            decoder._indexer_topk = capture_topk

        hidden = torch.randn(1, 1, config.hc_mult, config.hidden_size, dtype=torch.bfloat16)
        input_ids = torch.randint(0, config.vocab_size, (1, 1), dtype=torch.int32)
        hidden_tt = ttnn.from_torch(hidden, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        input_ids_tt = ttnn.from_torch(input_ids, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        position_tt = ttnn.from_torch(
            torch.tensor([position], dtype=torch.int32),
            device=device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        trace = decoder.capture_decode_trace(hidden_tt, input_ids_tt, position_tt)
        replay_outputs = []
        for replay in range(args.trace_replays):
            trace.execute(device, blocking=True)
            if replay in (0, args.trace_replays - 1):
                replay_outputs.append(ttnn.to_torch(trace.output).float().clone())
        deterministic = torch.equal(replay_outputs[0], replay_outputs[-1])
        if not deterministic:
            raise AssertionError("full-context trace replay was not deterministic")
        metrics["traced_decode_deterministic"] = deterministic
        metrics["decode_output"] = {
            "finite": bool(torch.isfinite(replay_outputs[-1]).all()),
            "mean": replay_outputs[-1].mean().item(),
            "std": replay_outputs[-1].std().item(),
        }
        if eager_compressor_capture:
            compressor_host = eager_compressor_capture[0].float()
            metrics["compressor_update"] = {
                "finite": bool(torch.isfinite(compressor_host).all()),
                "min": float(compressor_host.min()),
                "max": float(compressor_host.max()),
                "mean": float(compressor_host.mean()),
                "std": float(compressor_host.std()),
            }

        q, bank, indices, mask, _ = gathered_capture[0]
        oracle_metrics = _attention_oracle(
            eager_gather_capture["q"],
            eager_gather_capture["bank"],
            eager_gather_capture["indices"],
            eager_gather_capture["mask"],
            eager_gather_capture["output"],
            ttnn.to_torch(decoder.attention_sink).clone(),
            config.head_dim,
        )
        metrics["gathered_attention_oracle"] = {
            **oracle_metrics,
            "gathered_bank_rows": eager_gather_capture["bank"].shape[0],
            "selected_rows_per_query": eager_gather_capture["indices"].shape[-1],
            "capture_phase": "first synchronized eager warmup inside gathered attention",
        }
        if not oracle_metrics["pcc_pass"]:
            raise AssertionError(
                "full-context gathered attention oracle failed: "
                f"finite={oracle_metrics['actual_finite']} pcc={oracle_metrics['pcc']}"
            )
        if topk_capture:
            selected, selected_mask = topk_capture[0]
            selected_host = ttnn.to_torch(selected).long().reshape(-1, config.index_topk)[0]
            selected_mask_host = ttnn.to_torch(selected_mask).float().reshape(-1, config.index_topk)[0]
            valid_selected = selected_host[selected_mask_host == 0]
            edge = 16 * config.page_size
            seeded_hits = (
                (
                    (valid_selected < edge)
                    | (valid_selected >= max(0, math.ceil(args.max_context / kind.compress_ratio) - edge))
                )
                .sum()
                .item()
            )
            metrics["indexer_selection"] = {
                "valid_count": valid_selected.numel(),
                "seeded_edge_hits": seeded_hits,
                "min": valid_selected.min().item() if valid_selected.numel() else None,
                "max": valid_selected.max().item() if valid_selected.numel() else None,
            }
        metrics["status"] = "passed"
    except BaseException as exc:
        metrics["error_type"] = type(exc).__name__
        metrics["error"] = str(exc)
        raise
    finally:
        if trace is not None and parent is not None:
            trace.release(device)
        if parent is not None:
            ttnn.close_mesh_device(parent)
        args.artifact_json.parent.mkdir(parents=True, exist_ok=True)
        args.artifact_json.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
