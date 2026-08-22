"""Isolate the full-context HCA softmax shape on one TT device.

The final HCA position has 8,320 gathered keys plus one attention-sink
logit.  This probe holds the exact logical shape and input fixed while
comparing the default, decoder-accuracy, unstable diagnostic, and explicit
padding variants of ``ttnn.softmax``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.functional_decoder import ATTENTION_MASK_VALUE
from models.common.utility_functions import comp_pcc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=8_321)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--artifact-json", type=Path, required=True)
    return parser.parse_args()


def _stats(expected: torch.Tensor, actual: torch.Tensor) -> dict[str, object]:
    expected = expected.float()
    actual = actual.float()
    finite = bool(torch.isfinite(actual).all())
    passed, pcc = comp_pcc(expected, actual, pcc=0.995) if finite else (False, float("nan"))
    sums = actual.sum(dim=-1)
    return {
        "finite": finite,
        "pcc": float(pcc),
        "pcc_pass": bool(passed),
        "max_abs": float((expected - actual).abs().max()) if finite else float("nan"),
        "probability_sum_min": float(sums.min()) if finite else float("nan"),
        "probability_sum_max": float(sums.max()) if finite else float("nan"),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    host = torch.randn(1, 1, 64, args.width, dtype=torch.bfloat16)
    expected = torch.softmax(host.float(), dim=-1)
    metrics: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "mesh_graph_descriptor": os.environ.get("TT_MESH_GRAPH_DESC_PATH"),
        "logical_shape": list(host.shape),
        "physical_width": ((args.width + 31) // 32) * 32,
        "seed": args.seed,
        "status": "failed",
    }

    parent = None
    try:
        parent = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(2, 2))
        device = parent.create_submesh(ttnn.MeshShape(1, 1))
        value = ttnn.from_torch(
            host,
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        compute_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        variants = {
            "default_stable": ttnn.softmax(value, dim=-1, numeric_stable=True),
            "decoder_config_stable": ttnn.softmax(
                value,
                dim=-1,
                numeric_stable=True,
                compute_kernel_config=compute_config,
            ),
            "default_unstable_diagnostic": ttnn.softmax(value, dim=-1, numeric_stable=False),
        }
        explicit_width = ((args.width + 31) // 32) * 32
        explicit = ttnn.pad(
            value,
            [(0, 0), (0, 0), (0, 0), (0, explicit_width - args.width)],
            ATTENTION_MASK_VALUE,
        )
        variants["decoder_config_explicit_padding"] = ttnn.slice(
            ttnn.softmax(
                explicit,
                dim=-1,
                numeric_stable=True,
                compute_kernel_config=compute_config,
            ),
            [0, 0, 0, 0],
            [1, 1, 64, args.width],
        )
        metrics["variants"] = {name: _stats(expected, ttnn.to_torch(result)) for name, result in variants.items()}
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
