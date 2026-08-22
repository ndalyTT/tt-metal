"""Run a nonzero near-capacity prefill with exact attention/cache oracles."""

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

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.checkpoint import LayerCheckpoint
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.config import DeepSeekV4FlashConfig
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.functional_decoder import (
    ATTENTION_MASK_VALUE,
    FunctionalDecoder,
    HostLayerWeights,
    PagedTensor,
    PrefillPlan,
)
from models.common.utility_functions import comp_pcc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=6561)
    parser.add_argument("--max-context", type=int, default=1_048_576)
    parser.add_argument("--trace-region-size", type=int, default=268_435_456)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--minimum-pcc", type=float, default=0.995)
    parser.add_argument("--artifact-json", type=Path, required=True)
    return parser.parse_args()


def _table_record(table: tuple[int, ...]) -> dict[str, object]:
    encoded = ",".join(str(page) for page in table).encode()
    return {
        "algorithm": "reverse",
        "page_count": len(table),
        "non_identity": table != tuple(range(len(table))),
        "first_pages": list(table[:8]),
        "last_pages": list(table[-8:]),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _attention_oracle(
    capture: tuple[ttnn.Tensor, ...],
    sink: ttnn.Tensor,
    head_dim: int,
) -> tuple[float, float, int]:
    q, bank, indices, mask, output = capture
    q_host = ttnn.to_torch(q).float().permute(2, 1, 0, 3)
    bank_host = ttnn.to_torch(bank).float().reshape(-1, head_dim)
    indices_host = ttnn.to_torch(indices).long().reshape(q.shape[2], -1)
    mask_host = ttnn.to_torch(mask).float().reshape(q.shape[2], 1, 1, -1)
    padded_k = math.ceil(indices_host.shape[-1] / 128) * 128
    if padded_k != indices_host.shape[-1]:
        padding = padded_k - indices_host.shape[-1]
        indices_host = torch.nn.functional.pad(indices_host, (0, padding), value=0)
        mask_host = torch.nn.functional.pad(mask_host, (0, padding), value=ATTENTION_MASK_VALUE)
    safe = torch.where(mask_host[:, 0, 0] == 0, indices_host, torch.zeros_like(indices_host))
    gathered = bank_host[safe].reshape(q.shape[2], 1, -1, head_dim)
    logits = torch.matmul(q_host, gathered.transpose(-1, -2)) * head_dim**-0.5
    logits = logits + mask_host
    sink_host = ttnn.to_torch(sink).float().expand(q.shape[2], -1, -1, -1)
    probabilities = torch.softmax(torch.cat((logits, sink_host), dim=-1), dim=-1)[..., :-1]
    expected = torch.matmul(probabilities, gathered).permute(2, 1, 0, 3)
    actual = ttnn.to_torch(output).float()
    passed, pcc = comp_pcc(expected, actual, pcc=0.995)
    if not passed:
        raise AssertionError(f"long-context attention oracle failed: {pcc}")
    return float(pcc), (expected - actual).abs().max().item(), indices_host.shape[-1]


def _verify_cache_rows(
    source: ttnn.Tensor,
    cache: PagedTensor,
    logical_rows: list[int],
) -> list[dict[str, object]]:
    flat_cache = ttnn.reshape(cache.tensor, [cache.rows, cache.width])
    records = []
    for logical_row in logical_rows:
        physical_row = cache.host_page_table[logical_row // 32] * 32 + logical_row % 32
        expected = (
            ttnn.to_torch(ttnn.slice(source, [0, 0, logical_row, 0], [1, 1, logical_row + 1, cache.width]))
            .float()
            .reshape(1, cache.width)
        )
        actual = ttnn.to_torch(ttnn.slice(flat_cache, [physical_row, 0], [physical_row + 1, cache.width])).float()
        passed, pcc = comp_pcc(expected, actual, pcc=0.99999)
        exact = torch.equal(expected, actual)
        if not passed or not exact:
            raise AssertionError(f"cache mismatch logical={logical_row} physical={physical_row}: {pcc}")
        records.append(
            {
                "logical_row": logical_row,
                "physical_row": physical_row,
                "exact": exact,
            }
        )
    return records


def main() -> None:
    args = parse_args()
    config = DeepSeekV4FlashConfig.from_json(args.checkpoint / "config.json")
    kind = config.layer_kind(args.layer)
    if args.seq_len % 32 == 0:
        raise ValueError("long oracle requires a non-page-aligned logical length")
    torch.manual_seed(args.seed)
    metrics: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "checkpoint": str(args.checkpoint.resolve()),
        "mesh_graph_descriptor": os.environ.get("TT_MESH_GRAPH_DESC_PATH"),
        "layer": args.layer,
        "layer_kind": {"attention": kind.attention.value, "router": kind.router.value},
        "seq_len": args.seq_len,
        "max_context": args.max_context,
        "trace_region_size": args.trace_region_size,
        "input": "deterministic nonzero BF16 normal",
        "oracle": "last logical attention chunk in independent Torch plus exact physical cache samples",
        "minimum_pcc": args.minimum_pcc,
        "status": "failed",
    }
    state, w1, w2, w3 = LayerCheckpoint(args.checkpoint, args.layer, config).materialize()
    local_pages = math.ceil(args.max_context / config.page_size)
    compressed_pages = math.ceil(math.ceil(args.max_context / kind.compress_ratio) / config.page_size)
    local_permutation = tuple(range(local_pages - 1, -1, -1))
    compressed_permutation = tuple(range(compressed_pages - 1, -1, -1))
    metrics["page_tables"] = {
        "local": _table_record(local_permutation),
        "compressed": _table_record(compressed_permutation),
    }

    parent = None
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
        hidden = torch.randn(
            1,
            args.seq_len,
            config.hc_mult,
            config.hidden_size,
            dtype=torch.bfloat16,
        )
        input_ids = torch.randint(0, config.vocab_size, (1, args.seq_len), dtype=torch.int32)
        plan = decoder.prepare_prefill(args.seq_len, input_ids)
        hidden_tt = ttnn.from_torch(hidden, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

        fill_capture: list[tuple[ttnn.Tensor, ttnn.Tensor | None, ttnn.Tensor | None, PrefillPlan]] = []
        attention_capture: list[tuple[ttnn.Tensor, ...]] = []
        original_fill = decoder._fill_prefill_cache
        original_gather = decoder._gathered_attention

        def capture_fill(kv, compressed, indexer, prefill_plan):
            result = original_fill(kv, compressed, indexer, prefill_plan)
            fill_capture[:] = [(kv, compressed, indexer, prefill_plan)]
            return result

        def capture_gather(q, bank, indices, mask):
            output = original_gather(q, bank, indices, mask)
            attention_capture[:] = [(q, bank, indices, mask, output)]
            return output

        decoder._fill_prefill_cache = capture_fill
        decoder._gathered_attention = capture_gather
        start = time.perf_counter()
        output = decoder.prefill_forward(hidden_tt, plan)
        ttnn.synchronize_device(device)
        metrics["prefill_seconds"] = time.perf_counter() - start

        pcc, max_abs, padded_selected = _attention_oracle(attention_capture[0], decoder.attention_sink, config.head_dim)
        metrics["last_chunk_attention_oracle"] = {
            "pcc": pcc,
            "pcc_pass": pcc >= args.minimum_pcc,
            "max_abs": max_abs,
            "padded_selected_rows": padded_selected,
        }
        kv, compressed, indexer, _ = fill_capture[0]
        tail_start = max(0, args.seq_len - config.sliding_window)
        local_rows = sorted({tail_start, max(tail_start, args.seq_len - 32), args.seq_len - 1})
        cache_checks: dict[str, object] = {"local": _verify_cache_rows(kv, decoder.cache.local, local_rows)}
        if compressed is not None and compressed.shape[2]:
            compressed_rows = sorted({0, compressed.shape[2] // 2, compressed.shape[2] - 1})
            cache_checks["compressed"] = _verify_cache_rows(compressed, decoder.cache.compressed, compressed_rows)
        if indexer is not None and indexer.shape[2]:
            index_rows = sorted({0, indexer.shape[2] // 2, indexer.shape[2] - 1})
            cache_checks["indexer"] = _verify_cache_rows(indexer, decoder.cache.indexer, index_rows)
        metrics["cache_oracle"] = cache_checks

        last_output = ttnn.to_torch(
            ttnn.slice(
                output,
                [0, args.seq_len - 1, 0, 0],
                [1, args.seq_len, config.hc_mult, config.hidden_size],
            )
        ).float()
        metrics["last_output"] = {
            "finite": bool(torch.isfinite(last_output).all()),
            "mean": last_output.mean().item(),
            "std": last_output.std().item(),
            "min": last_output.min().item(),
            "max": last_output.max().item(),
        }
        if not metrics["last_output"]["finite"] or metrics["last_output"]["std"] == 0:
            raise AssertionError("long-context decoder output is not finite/nonconstant")
        metrics["status"] = "passed"
    except BaseException as exc:
        metrics["error_type"] = type(exc).__name__
        metrics["error"] = str(exc)
        raise
    finally:
        if parent is not None:
            ttnn.close_mesh_device(parent)
        args.artifact_json.parent.mkdir(parents=True, exist_ok=True)
        args.artifact_json.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
