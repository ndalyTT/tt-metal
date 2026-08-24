#!/usr/bin/env python3
"""Measure TT BFP8/BFP4 conversion error on a released dense FP8 matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.checkpoint import dequantize_block_fp8
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools.evaluate_expert_quantization import (
    metrics,
    round_trip_bfp,
)


def evaluate(shard: Path, tensor_prefix: str, batch: int, seed: int) -> dict[str, object]:
    with safe_open(shard, framework="pt", device="cpu") as checkpoint:
        stored_weight = checkpoint.get_tensor(f"{tensor_prefix}.weight")
        scale = checkpoint.get_tensor(f"{tensor_prefix}.scale")
    reference_weight = dequantize_block_fp8(stored_weight, scale)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    activations = torch.randn(batch, reference_weight.shape[1], generator=generator, dtype=torch.float32)
    reference_output = activations @ reference_weight.T

    report: dict[str, object] = {
        "shard": str(shard.resolve()),
        "tensor_prefix": tensor_prefix,
        "source_weight_shape": list(reference_weight.shape),
        "source_packed_bytes": stored_weight.numel() * stored_weight.element_size()
        + scale.numel() * scale.element_size(),
        "linear_batch": batch,
        "seed": seed,
        "formats": {},
    }
    formats = report["formats"]
    assert isinstance(formats, dict)
    for bits in (8, 4):
        quantized_weight, packed_bytes = round_trip_bfp(reference_weight, bits)
        candidate_output = activations @ quantized_weight.T
        formats[f"bfp{bits}_b"] = {
            "packed_bytes": packed_bytes,
            "bytes_per_weight": packed_bytes / reference_weight.numel(),
            "weight": metrics(reference_weight, quantized_weight),
            "linear_output": metrics(reference_output, candidate_output),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=Path)
    parser.add_argument("--tensor-prefix", required=True, help="tensor name without .weight/.scale suffix")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = evaluate(args.shard, args.tensor_prefix, args.batch, args.seed)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
