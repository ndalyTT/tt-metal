# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""TTFT decomposition probe (stage 06, optimized full model).

Times the warmed single-chunk prefill path at a given prompt length,
attributing wall time to embed / per-layer-kind stack / terminal
(final norm + LM head + sampler + token readback), two ways:

- DISPATCH view: no syncs inside the pass (enqueue return time); shows
  where host dispatch is spent when the device is the bottleneck the
  sections still sum to the e2e time because the queue backs up.
- SYNC view: ttnn.synchronize_device after each section; upper-bounds
  per-section device+dispatch time (syncs add overhead but attribute
  device time to the section that spends it).

Run: python .../tests/probe_ttft_breakdown.py [--prompt-len 128]
     [--layers N] (optional reduced stack for quick iteration)
"""

import argparse
import os
import time

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    mesh = open_full_model_mesh()
    try:
        gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=args.max_seq_len)
        m = gen.model
        torch.manual_seed(0)
        prompt = torch.randint(10, 100000, (1, args.prompt_len))

        pt_dev = ttnn.from_torch(
            gen.page_table[:1],
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        def one_pass(sync):
            sec = {"embed": 0.0, "attention": 0.0, "mamba": 0.0, "moe": 0.0, "terminal": 0.0}

            def mark(name, t0):
                if sync:
                    ttnn.synchronize_device(mesh)
                sec[name] += time.perf_counter() - t0
                return time.perf_counter()

            t_start = time.perf_counter()
            t0 = t_start
            x = m.embed_tokens(prompt)
            x = ttnn.reshape(x, (1, 1, args.prompt_len, m.hidden))
            t0 = mark("embed", t0)
            for layer in m.layers:
                x = layer.prefill_forward(x, user_id=0, user_ids=[0], page_table=pt_dev, chunk_start_idx=0)
                if sync and layer.kind == "moe":  # sync per moe layer is too slow; per-kind accumulate below
                    pass
                t0 = mark(layer.kind, t0)
            rows = ttnn.reshape(x, (1, 1, args.prompt_len, m.hidden))
            last = ttnn.slice(rows, (0, 0, args.prompt_len - 1, 0), (1, 1, args.prompt_len, m.hidden))
            logits = m.lm_head_decode(last)
            m.sample_device(
                logits,
                k=gen._k_dev,
                p=gen._p_dev,
                temp=gen._temp_dev,
                seeds=gen._seed_dev,
                tt_out_tok=gen._tok_view(),
            )
            tok = gen._read_tokens()
            t0 = mark("terminal", t0)
            total = time.perf_counter() - t_start
            return sec, total, int(tok[0])

        # Warm (compile everything on this exact path).
        one_pass(sync=False)
        ttnn.synchronize_device(mesh)

        for view, sync in (("DISPATCH", False), ("SYNC", True)):
            accs, totals = None, []
            for _ in range(args.iters):
                gen.model.reset_states()
                sec, total, tok = one_pass(sync=sync)
                ttnn.synchronize_device(mesh)
                totals.append(total)
                accs = sec if accs is None else {k: accs[k] + v for k, v in sec.items()}
            n = args.iters
            print(
                f"{view} prompt={args.prompt_len} total={min(totals)*1000:.1f}ms  "
                + "  ".join(f"{k}={v/n*1000:.1f}ms" for k, v in accs.items())
                + f"  (last tok {tok})",
                flush=True,
            )
        print("PROBE_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
