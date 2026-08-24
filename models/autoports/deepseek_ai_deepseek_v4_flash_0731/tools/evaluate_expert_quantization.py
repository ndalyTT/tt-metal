#!/usr/bin/env python3
"""Measure direct TT BFP4/BFP2 quantization error on a real DeepSeek expert.

The DeepSeek release stores routed expert matrices as two packed E2M1 values
per int8 byte plus one E8M0 scale per 32 values.  This tool reconstructs the
released values, round-trips them through tt-metal's host BFP tile packers,
and compares both weights and deterministic linear outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def reconstruct_mxfp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if weight.dtype != torch.int8 or weight.ndim != 2:
        raise ValueError(f"expected packed int8 rank-2 weight, got {weight.dtype} {tuple(weight.shape)}")
    packed = weight.view(torch.uint8)
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    values = torch.stack((FP4_TABLE[low.long()], FP4_TABLE[high.long()]), dim=-1).flatten(1)
    if values.shape[1] != scale.shape[1] * 32 or values.shape[0] != scale.shape[0]:
        raise ValueError(f"incompatible weight {tuple(values.shape)} and scale {tuple(scale.shape)}")
    return values * scale.float().repeat_interleave(32, dim=1)


def pcc(left: torch.Tensor, right: torch.Tensor) -> float:
    # Float32 reduction can round a near-perfect correlation slightly above 1.
    left = left.double().flatten()
    right = right.double().flatten()
    left = left - left.mean()
    right = right - right.mean()
    denom = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    return float(torch.dot(left, right) / denom) if denom else 1.0


def metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    difference = candidate.float() - reference.float()
    reference_energy = torch.mean(reference.float().square())
    error_energy = torch.mean(difference.square())
    return {
        "pcc": pcc(reference, candidate),
        "nmse": float(error_energy / reference_energy),
        "rmse": float(torch.sqrt(error_energy)),
        "mean_absolute_error": float(difference.abs().mean()),
        "max_absolute_error": float(difference.abs().max()),
    }


def round_trip_bfp(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    import ttnn

    utils = ttnn._ttnn.bfp_utils
    pack = getattr(utils, f"pack_bfp{bits}")
    unpack = getattr(utils, f"unpack_bfp{bits}")
    flat = np.ascontiguousarray(weight.float().numpy().reshape(-1))
    packed = pack(flat, row_major_input=True, is_exp_a=False)
    restored = unpack(packed, row_major_output=True, is_exp_a=False)
    return torch.from_numpy(np.asarray(restored).copy()).reshape_as(weight), int(np.asarray(packed).nbytes)


def evaluate(shard: Path, tensor_prefix: str, batch: int, seed: int) -> dict[str, object]:
    with safe_open(shard, framework="pt", device="cpu") as checkpoint:
        packed_weight = checkpoint.get_tensor(f"{tensor_prefix}.weight")
        scale = checkpoint.get_tensor(f"{tensor_prefix}.scale")
    reference_weight = reconstruct_mxfp4(packed_weight, scale)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    activations = torch.randn(batch, reference_weight.shape[1], generator=generator, dtype=torch.float32)
    reference_output = activations @ reference_weight.T

    report: dict[str, object] = {
        "shard": str(shard.resolve()),
        "tensor_prefix": tensor_prefix,
        "source_weight_shape": list(reference_weight.shape),
        "source_packed_bytes": packed_weight.numel() * packed_weight.element_size()
        + scale.numel() * scale.element_size(),
        "linear_batch": batch,
        "seed": seed,
        "formats": {},
    }
    formats = report["formats"]
    assert isinstance(formats, dict)
    for bits in (4, 2):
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
    parser.add_argument(
        "--tensor-prefix",
        default="layers.0.ffn.experts.0.w1",
        help="tensor name without .weight/.scale suffix",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=19)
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
