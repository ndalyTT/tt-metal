"""Collect reproducible real-checkpoint statistics for functional-decoder inputs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.checkpoint import LayerCheckpoint
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.config import DeepSeekV4FlashConfig


def _stats(tensor: torch.Tensor) -> dict[str, object]:
    fp32 = tensor.float()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "mean": float(fp32.mean()),
        "std": float(fp32.std(correction=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 2, 3, 4])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = DeepSeekV4FlashConfig.from_json(args.checkpoint / "config.json")
    report: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint.resolve()),
        "layers": {},
    }
    for layer_idx in args.layers:
        state, w1, w2, w3 = LayerCheckpoint(args.checkpoint, layer_idx, config).materialize()
        tensors = {name: _stats(tensor) for name, tensor in sorted(state.items())}
        tensors[f"layers.{layer_idx}.ffn.experts.w1.stacked"] = _stats(w1)
        tensors[f"layers.{layer_idx}.ffn.experts.w2.stacked"] = _stats(w2)
        tensors[f"layers.{layer_idx}.ffn.experts.w3.stacked"] = _stats(w3)
        report["layers"][str(layer_idx)] = {
            "kind": {
                "attention": config.layer_kind(layer_idx).attention.value,
                "router": config.layer_kind(layer_idx).router.value,
            },
            "tensors": tensors,
        }
        print(f"collected layer {layer_idx}: {len(tensors)} tensors", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
