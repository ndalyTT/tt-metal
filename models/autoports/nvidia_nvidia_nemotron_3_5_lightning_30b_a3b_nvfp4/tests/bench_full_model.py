# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Full 52-layer model smoke + benchmark.

Measures (batch 1, the primary single-user latency profile):
  - model build time and per-device DRAM usage (context-contract evidence);
  - prefill TTFT at prompt 128 (vLLM primary profile shape);
  - trace-verified greedy token-out decode t/s/u over a 128-token window;
  - teacher-forced decode timing (token-out path with forced-token writes);
  - host-work counters for the steady-state loop.

Run: python .../tests/bench_full_model.py [--gen-len 128] [--prompt-len 128]
     [--lm-head-dtype bfp8|bfp4] [--lm-head-lofi]
"""

import argparse
import os
import time

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import (
    FullModelPolicy,
    open_full_model_mesh,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=1048576)
    ap.add_argument("--lm-head-dtype", default=None, choices=["bfp8", "bfp4", "bf16"])
    ap.add_argument("--lm-head-style", default=None, choices=["1d", "ds"])
    args = ap.parse_args()

    # Default: no explicit full_policy -> the model resolves the selected
    # precision config (or NEMOTRON_PRECISION_CONFIG). Explicit LM-head flags
    # keep the old A/B behavior for the FullModelPolicy; note the decoder
    # MultichipPolicy still comes from the resolved precision config in that
    # case (set NEMOTRON_PRECISION_BASELINE=1 to force pure code defaults).
    fpol = None
    if args.lm_head_dtype or args.lm_head_style:
        fpol = FullModelPolicy(
            lm_head_dtype={"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b, "bf16": ttnn.bfloat16}[
                args.lm_head_dtype or "bfp4"
            ],
            lm_head_style=args.lm_head_style or "1d",
        )

    mesh = open_full_model_mesh()
    try:
        t0 = time.time()
        gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=args.max_seq_len, full_policy=fpol)
        print(f"BUILD_S {time.time()-t0:.0f}", flush=True)
        try:
            view = gen.model.device_dram_usage()
            print(f"DRAM_VIEW {view}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"DRAM_VIEW unavailable: {e}", flush=True)

        torch.manual_seed(0)
        prompt = torch.randint(10, 100000, (args.prompt_len,)).tolist()

        # Warm generate: compiles prefill + captures decode/sampler traces.
        t0 = time.time()
        out = gen.generate(prompt, 4, next_input=None, enable_trace=True, stop_on_eos=False)
        print(f"WARM_GEN_S {time.time()-t0:.1f} tokens={out}", flush=True)

        # Warmed prefill TTFT (prefill + first sampled token readback).
        gen.reset()
        t0 = time.time()
        gen.generate(prompt, 1, next_input=None, enable_trace=True, stop_on_eos=False)
        ttft = time.time() - t0
        print(f"TTFT_MS {ttft*1000:.1f} (prompt {args.prompt_len})", flush=True)

        # Trace-verified greedy token-out decode window.
        gen.reset()
        gen.reset_counters()
        t0 = time.time()
        toks = gen.generate(prompt, args.gen_len, next_input=None, enable_trace=True, stop_on_eos=False)
        total = time.time() - t0
        decode_steps = len(toks) - 1
        # decode window excludes prefill: re-measure by timing the pure loop
        gen.reset()
        gen.generate(prompt, 2, next_input=None, enable_trace=True, stop_on_eos=False)  # prefill + step
        gen.reset_counters()
        t0 = time.time()
        n = args.gen_len
        # steady-state replay loop via low-level step: reuse generate's internals
        for _ in range(n):
            gen._traced_step(sample_on_device=True)
        tok = gen._read_tokens()
        dt = time.time() - t0
        print(
            f"TOKEN_OUT_DECODE ms/tok {dt/n*1000:.2f}  t/s/u {n/dt:.2f} (window {n}, last tok {int(tok[0])})",
            flush=True,
        )
        print(f"COUNTERS {gen.counters}", flush=True)
        print(f"E2E_GEN {len(toks)} tokens in {total:.2f}s ({len(toks)/total:.2f} t/s incl prefill)", flush=True)

        # Per-token loop including the caller-visible token readback each step.
        gen.reset()
        gen.generate(prompt, 2, next_input=None, enable_trace=True, stop_on_eos=False)
        gen.reset_counters()
        t0 = time.time()
        for _ in range(n):
            gen._traced_step(sample_on_device=True)
            gen._read_tokens()
        dt = time.time() - t0
        print(f"TOKEN_OUT_WITH_READBACK ms/tok {dt/n*1000:.2f}  t/s/u {n/dt:.2f}", flush=True)

        # Teacher-forcing-style decode (forced-token write every step).
        gen.reset()
        gen.reset_counters()
        forced = torch.randint(10, 100000, (args.gen_len,)).tolist()
        t0 = time.time()
        gen.generate(prompt, args.gen_len, next_input=lambda i, p: forced[i], enable_trace=True)
        dt = time.time() - t0
        print(f"TEACHER_FORCED e2e {dt:.2f}s  decode ms/tok {(dt-ttft)/max(decode_steps,1)*1000:.2f}", flush=True)
        print(f"COUNTERS_TF {gen.counters}", flush=True)
        print("BENCH_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
