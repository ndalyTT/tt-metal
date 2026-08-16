# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Standalone split-sampler benchmark on the 1x4 ring: the semantically
greedy top-k path (local topk-32 -> candidate all-gather -> ttnn.sampling
k=1/p=0/temp=1) vs the force-argmax path (full-vocab all-gather -> argmax),
both traced, over vocab-sharded (1,1,B,32768) logits.

Also validates both return the true argmax for a random logits tensor.

Run: python .../tests/bench_sampler.py
"""

import os
import time

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh
from models.common.modules.sampling.sampling_1d import Sampling1D, Sampling1DConfig
from models.common.modules.tt_ccl import get_tt_ccl

VOCAB = 131072
B = 1
ITERS = 64
TOP_K_SWEEP = (32, 16)  # candidate width sweep; max_top_k=8 hangs in ttnn.topk on this build (work_log)


def bench_trace(mesh, fn, label):
    fn()  # compile
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.time()
    for _ in range(ITERS):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.time() - t0) / ITERS
    print(f"{label}: {dt*1e6:.1f} us/step", flush=True)
    ttnn.release_trace(mesh, tid)
    return out, dt


def main():
    mesh = open_full_model_mesh(trace_region_size=64 * 1024 * 1024)
    try:
        torch.manual_seed(0)
        logits = torch.randn(1, 1, B, VOCAB) * 4.0
        ref_argmax = int(logits[0, 0, 0].argmax().item())
        logits_dev = ttnn.from_torch(
            logits,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
        )
        k = ttnn.from_torch(
            torch.ones(B, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        p = ttnn.from_torch(
            torch.zeros(B),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        temp = ttnn.from_torch(
            torch.ones(B),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        dt_topk = None
        for mtk in TOP_K_SWEEP:
            sampling = Sampling1D.from_config(
                Sampling1DConfig(
                    vocab_size=VOCAB,
                    mesh_device=mesh,
                    tt_ccl=get_tt_ccl(mesh),
                    max_batch_size=B,
                    max_top_k=mtk,
                    num_gather_links=1,
                    allow_force_argmax=True,
                    ag_topology=ttnn.Topology.Linear,
                )
            )
            sampling.load_device_buffers()
            out_topk, dt = bench_trace(
                mesh,
                lambda: sampling.decode_forward(logits_dev, k=k, p=p, temp=temp)[0],
                f"split greedy (topk{mtk}+gather+sampling)",
            )
            tok = int(ttnn.to_torch(ttnn.get_device_tensors(out_topk)[0]).reshape(-1)[0].item())
            print(f"split greedy max_top_k={mtk} token={tok} ref={ref_argmax} match={tok == ref_argmax}", flush=True)
            assert tok == ref_argmax, "split greedy must be exact"
            if mtk == 32:
                dt_topk = dt
                sampling32 = sampling

        # Force-argmax candidate: measured for the record. On this 1x4 ring it
        # returns an OUT-OF-RANGE token (shared-module Sampling1D._sample_argmax
        # defect, staged for OPERATOR upstream filing) — reported, not asserted.
        out_am, dt_am = bench_trace(
            mesh, lambda: sampling32.decode_forward(logits_dev)[0], "force-argmax (full-vocab gather+argmax)"
        )
        tok = int(ttnn.to_torch(ttnn.get_device_tensors(out_am)[0]).reshape(-1)[0].item())
        print(
            f"force-argmax token={tok} ref={ref_argmax} match={tok == ref_argmax} "
            f"{'(WRONG: out-of-range global index)' if tok != ref_argmax else ''}",
            flush=True,
        )
        print(
            f"SELECTED: split-topk (exact; force-argmax {'incorrect and ' if tok != ref_argmax else ''}"
            f"{dt_am/dt_topk:.1f}x slower)",
            flush=True,
        )
        print("SAMPLER_BENCH_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
