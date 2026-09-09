#!/usr/bin/env python3
"""Rank routed gate/up layers by real-checkpoint TT BFP2 reconstruction damage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools.evaluate_expert_quantization import (
    metrics,
    reconstruct_mxfp4,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools.run_quantized_reference_cpu import (
    tt_bfp2b_round_trip,
)

DEFAULT_CHECKPOINT = Path("/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def _tensor_rows(
    checkpoint: Path,
    weight_map: dict[str, str],
    prefix: str,
    row_start: int,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    weight_key = f"{prefix}.weight"
    scale_key = f"{prefix}.scale"
    shard_name = weight_map[weight_key]
    if weight_map[scale_key] != shard_name:
        raise ValueError(f"weight/scale split across shards for {prefix}")
    shard = checkpoint / shard_name
    with safe_open(shard, framework="pt", device="cpu") as handle:
        weight_slice = handle.get_slice(weight_key)
        scale_slice = handle.get_slice(scale_key)
        shape = weight_slice.get_shape()
        end = min(row_start + rows, shape[0])
        if row_start < 0 or end - row_start != rows:
            raise ValueError(f"row slice [{row_start}, {end}) invalid for {prefix} shape={shape}")
        packed = weight_slice[row_start:end, :]
        scale = scale_slice[row_start:end, :]
    return packed, scale, shard_name


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve()
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    records = []
    by_layer: dict[int, list[dict[str, Any]]] = {layer: [] for layer in range(args.layers)}

    for layer in range(args.layers):
        for expert in args.experts:
            for projection in ("w1", "w3"):
                prefix = f"layers.{layer}.ffn.experts.{expert}.{projection}"
                packed, scale, shard = _tensor_rows(
                    checkpoint,
                    weight_map,
                    prefix,
                    args.row_start,
                    args.rows,
                )
                reference = reconstruct_mxfp4(packed, scale)
                candidate = tt_bfp2b_round_trip(reference)
                result = metrics(reference, candidate)
                record = {
                    "layer": layer,
                    "expert": expert,
                    "projection": projection,
                    "tensor_prefix": prefix,
                    "shard": shard,
                    "sampled_rows": [args.row_start, args.row_start + args.rows],
                    "values": reference.numel(),
                    **result,
                }
                records.append(record)
                by_layer[layer].append(record)
                print(
                    f"layer={layer:02d} expert={expert:03d} {projection} "
                    f"nmse={result['nmse']:.8f} pcc={result['pcc']:.8f}",
                    flush=True,
                )

    layers = []
    for layer, samples in by_layer.items():
        nmse = [float(sample["nmse"]) for sample in samples]
        pcc = [float(sample["pcc"]) for sample in samples]
        layers.append(
            {
                "layer": layer,
                "mean_nmse": sum(nmse) / len(nmse),
                "worst_nmse": max(nmse),
                "mean_pcc": sum(pcc) / len(pcc),
                "worst_pcc": min(pcc),
                "samples": len(samples),
            }
        )
    ranking = sorted(
        layers,
        key=lambda item: (item["mean_nmse"], item["worst_nmse"]),
        reverse=True,
    )
    payload = {
        "schema_version": 1,
        "status": "complete",
        "checkpoint": str(checkpoint),
        "method": (
            "activation-independent real-weight salience; expected isotropic "
            "linear-output NMSE is proportional to sampled weight NMSE"
        ),
        "layers": args.layers,
        "experts": list(args.experts),
        "projections": ["w1", "w3"],
        "row_start": args.row_start,
        "rows": args.rows,
        "ranking": ranking,
        "selected_top_layers": [item["layer"] for item in ranking[: args.select_layers]],
        "per_layer": sorted(layers, key=lambda item: item["layer"]),
        "records": records,
    }
    _write_json(args.output, payload)
    print(
        "selected_top_layers=" + ",".join(str(layer) for layer in payload["selected_top_layers"]),
        flush=True,
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument(
        "--experts",
        type=int,
        nargs="+",
        default=(0, 85, 170, 255),
    )
    parser.add_argument("--row-start", type=int, default=0)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--select-layers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.layers <= 43:
        parser.error("--layers must be within [1, 43]")
    if not 1 <= args.select_layers <= args.layers:
        parser.error("--select-layers must be within the evaluated layer range")
    if any(expert < 0 or expert >= 256 for expert in args.experts):
        parser.error("--experts must be within [0, 255]")
    if args.row_start < 0 or args.rows <= 0:
        parser.error("--row-start must be nonnegative and --rows positive")
    return args


if __name__ == "__main__":
    run(parse_args())
