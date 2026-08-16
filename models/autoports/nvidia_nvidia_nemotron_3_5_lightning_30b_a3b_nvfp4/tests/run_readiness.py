# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Readiness-check driver for the 1x4 QuietBox2 Blackhole mesh.

The shared readiness CLIs (`python -m models.common.readiness_check.*`) only
know the N150/N300/T3K/TG mesh labels; this wrapper opens the (1,4) ring with
FABRIC_1D_RING + the full-model trace region and calls the same programmatic
entry points, so the checks themselves are the canonical shared harness.

Usage:
  python .../tests/run_readiness.py prefill        --reference <refpt>
  python .../tests/run_readiness.py teacher_forcing --reference <refpt>
  python .../tests/run_readiness.py autoregressive --hf-model <dir> [--max-new-tokens N]
"""

import argparse
import os
from pathlib import Path

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

MODEL_DIR = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["prefill", "teacher_forcing", "autoregressive"])
    ap.add_argument("--reference", type=Path, default=MODEL_DIR / "readiness_aime24_chat.refpt")
    ap.add_argument("--hf-model", default="/home/ttuser/nemo35lightning/hf_dequant_bf16")
    ap.add_argument("--prompt-file", type=Path, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--output-dir", type=Path, default=MODEL_DIR / "readiness_autoregressive")
    ap.add_argument("--max-seq-len", type=int, default=1048576)
    ap.add_argument("--lm-head-dtype", default=None, choices=[None, "bfp8", "bfp4", "bf16"])
    args = ap.parse_args()

    build_kwargs = {"max_seq_len": args.max_seq_len}
    if args.lm_head_dtype:
        from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import FullModelPolicy

        build_kwargs["full_policy"] = FullModelPolicy(
            lm_head_dtype={"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b, "bf16": ttnn.bfloat16}[args.lm_head_dtype]
        )

    mesh = open_full_model_mesh()
    try:
        if args.check == "prefill":
            from models.common.readiness_check.run_prefill_check import run_prefill_check

            run_prefill_check(
                model_dir=MODEL_DIR, reference_path=args.reference, mesh_device=mesh, build_kwargs=build_kwargs
            )
        elif args.check == "teacher_forcing":
            from models.common.readiness_check.run_teacher_forcing import run_teacher_forcing

            run_teacher_forcing(
                model_dir=MODEL_DIR, reference_path=args.reference, mesh_device=mesh, build_kwargs=build_kwargs
            )
        else:
            from models.common.readiness_check.run_autoregressive import DEFAULT_PROMPT_FILE, run_autoregressive

            run_autoregressive(
                model_dir=MODEL_DIR,
                hf_model_id=args.hf_model,
                prompt_file=args.prompt_file or DEFAULT_PROMPT_FILE,
                mesh_device=mesh,
                output_dir=args.output_dir,
                max_new_tokens=args.max_new_tokens,
                build_kwargs=build_kwargs,
            )
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
