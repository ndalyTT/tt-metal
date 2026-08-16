# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Reduced full-model profiling variant: ONE real layer of each kind
(mamba 0, moe 1, attention 5) plus the real full-model-only terminal path —
embedding, final norm, vocab-sharded LM head, split sampling, plus_one.

Tracy/device-profiler runs use this variant instead of the 52-layer stack
(profiler buffers overflow beyond ~1000 ops/session — stage-02 tooling note).
Signposts: PERF_PREFILL / PERF_DECODE windows.

Run under tracy:
  python -m tracy -r -p -v .../tests/bench_full_reduced.py [--decode-only]
"""

import argparse
import os
import time

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

try:
    from tracy import signpost
except ImportError:

    def signpost(_):
        pass


LAYERS = [0, 1, 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-only", action="store_true")
    ap.add_argument("--prefill-s", type=int, default=512)
    ap.add_argument("--decode-iters", type=int, default=8)
    args = ap.parse_args()

    mesh = open_full_model_mesh()
    try:
        # warmup=False keeps the profiled op count small (device-profiler
        # buffers overflow beyond ~1000 ops/session); the single generate
        # below is the compile+capture pass.
        gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=8192, layer_indices=LAYERS, warmup=False)
        torch.manual_seed(0)
        prompt = torch.randint(10, 100000, (args.prefill_s,)).tolist()

        # Warm + capture traces (prefill compile included).
        gen.generate(prompt, 3, next_input=None, enable_trace=True, stop_on_eos=False)

        if not args.decode_only:
            gen.reset()
            t0 = time.time()
            signpost("PERF_PREFILL")
            gen.generate(prompt, 1, next_input=None, enable_trace=True, stop_on_eos=False)
            signpost("PERF_PREFILL_END")
            print(f"warmed prefill+first-token s={args.prefill_s}: {(time.time()-t0)*1000:.1f} ms", flush=True)

        gen.reset()
        gen.generate(prompt, 2, next_input=None, enable_trace=True, stop_on_eos=False)
        ttnn.synchronize_device(mesh)
        t0 = time.time()
        signpost("PERF_DECODE")
        for _ in range(args.decode_iters):
            gen._traced_step(sample_on_device=True)
        gen._read_tokens()
        signpost("PERF_DECODE_END")
        dt = time.time() - t0
        print(
            f"traced decode (reduced, {args.decode_iters} replays): {dt/args.decode_iters*1000:.2f} ms/tok", flush=True
        )
        print("REDUCED_BENCH_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
