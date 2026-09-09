#!/usr/bin/env python3
"""Compare CPU and TT last-token hidden streams at every decoder boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def tensor_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    reference = reference.detach().float().cpu()
    candidate = candidate.detach().float().cpu()
    if reference.shape != candidate.shape:
        raise ValueError(f"capture shape mismatch: {tuple(reference.shape)} != {tuple(candidate.shape)}")
    reference_flat = reference.flatten()
    candidate_flat = candidate.flatten()
    if not torch.isfinite(reference_flat).all() or not torch.isfinite(candidate_flat).all():
        raise ValueError("capture contains non-finite values")
    centered_reference = reference_flat - reference_flat.mean()
    centered_candidate = candidate_flat - candidate_flat.mean()
    pcc_denominator = torch.linalg.vector_norm(centered_reference) * torch.linalg.vector_norm(centered_candidate)
    cosine_denominator = torch.linalg.vector_norm(reference_flat) * torch.linalg.vector_norm(candidate_flat)
    error = candidate_flat - reference_flat
    reference_power = torch.mean(reference_flat.square())
    stream_pcc = []
    if reference.ndim >= 3:
        for stream in range(reference.shape[-2]):
            stream_pcc.append(tensor_metrics(reference[..., stream, :], candidate[..., stream, :])["pcc"])
    return {
        "shape": list(reference.shape),
        "pcc": float(torch.dot(centered_reference, centered_candidate) / pcc_denominator),
        "cosine": float(torch.dot(reference_flat, candidate_flat) / cosine_denominator),
        "nmse": float(torch.mean(error.square()) / reference_power),
        "mae": float(torch.mean(error.abs())),
        "max_abs_error": float(error.abs().max()),
        "reference_rms": float(torch.sqrt(reference_power)),
        "candidate_rms": float(torch.sqrt(torch.mean(candidate_flat.square()))),
        "stream_pcc": stream_pcc,
    }


def load_capture(path: Path) -> dict[str, Any]:
    capture = torch.load(path, map_location="cpu", weights_only=False)
    if capture.get("schema_version") != 1:
        raise ValueError(f"unsupported capture schema in {path}")
    return capture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = load_capture(args.reference)
    candidate = load_capture(args.candidate)
    if reference["prompt_token_ids"] != candidate["prompt_token_ids"]:
        raise ValueError("capture prompt token ids differ")
    if "boundary_last_token" in reference or "boundary_last_token" in candidate:
        reference_boundaries = reference.get("boundary_last_token")
        candidate_boundaries = candidate.get("boundary_last_token")
        if reference_boundaries is None or candidate_boundaries is None:
            raise ValueError("both captures must contain boundary_last_token")
        common_boundaries = set(reference_boundaries) & set(candidate_boundaries)
        if not common_boundaries:
            raise ValueError("captures have no common boundary names")
        preferred_order = (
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
        )
        boundary_order = [name for name in preferred_order if name in common_boundaries]
        boundary_order.extend(sorted(common_boundaries - set(boundary_order)))
        records = [
            {
                "boundary": name,
                "layer": int(candidate.get("layer", 0)),
                **tensor_metrics(reference_boundaries[name], candidate_boundaries[name]),
            }
            for name in boundary_order
        ]
    else:
        records = None
    if records is not None:
        reference_layers = candidate_layers = {}
    else:
        reference_layers = {int(layer): value for layer, value in reference["layer_last_token"].items()}
        candidate_layers = {int(layer): value for layer, value in candidate["layer_last_token"].items()}
    if not set(candidate_layers).issubset(reference_layers):
        raise ValueError("candidate capture contains layers absent from the reference")

    if records is None:
        reference_embedding = reference["embedding_last_token"]
        candidate_embedding = candidate["embedding_last_token"]
        if reference_embedding.ndim + 1 == candidate_embedding.ndim and reference_embedding.shape == (
            *candidate_embedding.shape[:-2],
            candidate_embedding.shape[-1],
        ):
            reference_embedding = reference_embedding.unsqueeze(-2).expand_as(candidate_embedding)
        records = [
            {
                "boundary": "embedding",
                "layer": -1,
                **tensor_metrics(reference_embedding, candidate_embedding),
            }
        ]
        records.extend(
            {
                "boundary": "decoder",
                "layer": layer,
                **tensor_metrics(reference_layers[layer], candidate_layers[layer]),
            }
            for layer in sorted(candidate_layers)
        )
    payload = {
        "schema_version": 1,
        "status": "complete",
        "reference": str(args.reference.resolve()),
        "candidate": str(args.candidate.resolve()),
        "prompt_tokens": len(reference["prompt_token_ids"]),
        "records": records,
        "first_below_pcc": {
            str(threshold): next(
                (record["layer"] for record in records if record["pcc"] < threshold),
                None,
            )
            for threshold in (0.999, 0.99, 0.95, 0.9, 0.5)
        },
        "minimum_pcc": min(record["pcc"] for record in records),
        "maximum_nmse": max(record["nmse"] for record in records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps({key: payload[key] for key in ("first_below_pcc", "minimum_pcc", "maximum_nmse")}))


if __name__ == "__main__":
    main()
