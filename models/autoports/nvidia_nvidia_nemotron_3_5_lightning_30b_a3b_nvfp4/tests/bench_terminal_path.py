# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Terminal-path profiling microbench: the full-model-only decode ops —
embedding -> final RMSNorm -> vocab-sharded LM head -> split sampling
(topk32 + candidate all-gather + ttnn.sampling) -> plus_one — traced and
replayed, with NO decoder layers.

The 52-layer (and even 3-layer) sessions overflow the device-profiler op
budget (~1000 ops/session, stage-02 tooling note), so per-kind decoder
reports come from stage-04's tracy runs and this bench covers the ops the
full-model stage added. Signposts: PERF_DECODE window over 8 replays.

Run under tracy:
  python -m tracy -r -p -v .../tests/bench_terminal_path.py
"""

import argparse
import os
import time

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import (
    NemotronLightningModel,
    open_full_model_mesh,
)

try:
    from tracy import signpost
except ImportError:

    def signpost(_):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-head-ibw", type=int, default=None)
    args = ap.parse_args()
    mesh = open_full_model_mesh(trace_region_size=64 * 1024 * 1024)
    try:
        from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import FullModelPolicy

        fpol = FullModelPolicy(lm_head_in0_block_w=args.lm_head_ibw) if args.lm_head_ibw else None
        model = NemotronLightningModel(mesh, max_batch_size=1, max_seq_len=8192, layer_indices=[], full_policy=fpol)
        tok = ttnn.from_torch(
            torch.tensor([[[[42]]]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        pos = ttnn.from_torch(
            torch.tensor([5], dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        pt = ttnn.from_torch(
            torch.arange(128, dtype=torch.int32).reshape(1, 128),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        k = ttnn.from_torch(
            torch.ones(1, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        p = ttnn.from_torch(
            torch.zeros(1),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        t = ttnn.from_torch(
            torch.ones(1),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        def step():
            logits = model.ttnn_decode_forward(tok, pos, pt)
            model.sample_device(logits, k=k, p=p, temp=t, seeds=None, tt_out_tok=tok)

        step()  # compile
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        step()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)

        t0 = time.time()
        signpost("PERF_DECODE")
        for _ in range(8):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        signpost("PERF_DECODE_END")
        dt = (time.time() - t0) / 8
        print(f"terminal path traced: {dt*1e6:.1f} us/step", flush=True)
        tok_val = int(ttnn.to_torch(ttnn.get_device_tensors(tok)[0]).reshape(-1)[0].item())
        print(f"sampled token {tok_val}", flush=True)
        print("TERMINAL_BENCH_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
