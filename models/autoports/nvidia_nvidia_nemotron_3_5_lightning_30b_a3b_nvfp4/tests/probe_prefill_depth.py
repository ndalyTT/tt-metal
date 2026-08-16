# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Long-prompt prefill depth probe (stage 06).

Replicates model.prefill_tokens' internal 16K-chunk loop with per-chunk,
per-layer-kind wall-time attribution (sync per section), to identify the
term that grows with chunk depth (stage-05 observed ~35 s/chunk at depth 0
but ~23 min/chunk average over the first 10 chunks of a 1M prompt).

Run: python .../tests/probe_prefill_depth.py [--chunks 6] [--tail 321]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--tail", type=int, default=321)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument(
        "--ep", type=int, default=None, help="force moe_ep_prefill on (1) / off (0); default policy otherwise"
    )
    args = ap.parse_args()

    mesh = open_full_model_mesh()
    try:
        kw = {}
        if args.ep is not None:
            from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import (
                MultichipPolicy,
            )

            kw["policy"] = MultichipPolicy(moe_ep_prefill=bool(args.ep))
        m = NemotronLightningModel(mesh, max_batch_size=1, max_seq_len=args.max_seq_len, **kw)
        chunk = m.fpol.prefill_chunk
        S = args.chunks * chunk + args.tail
        assert S <= args.max_seq_len
        torch.manual_seed(0)
        tokens = torch.randint(10, 100000, (1, S))
        blocks = m.paged.max_num_blocks
        pt = torch.arange(blocks, dtype=torch.int32).reshape(1, blocks)
        pt_dev = ttnn.from_torch(
            pt,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        n_chunks = -(-S // chunk)
        for ci in range(n_chunks):
            s0, s1 = ci * chunk, min((ci + 1) * chunk, S)
            t_chunk = time.perf_counter()
            sec = {"embed": 0.0, "attention": 0.0, "mamba": 0.0, "moe": 0.0}
            t0 = time.perf_counter()
            x = m.embed_tokens(tokens[:, s0:s1])
            x = ttnn.reshape(x, (1, 1, s1 - s0, m.hidden))
            ttnn.synchronize_device(mesh)
            sec["embed"] += time.perf_counter() - t0
            for layer in m.layers:
                t0 = time.perf_counter()
                x = layer.prefill_forward(x, user_id=0, user_ids=[0], page_table=pt_dev, chunk_start_idx=s0)
                ttnn.synchronize_device(mesh)
                sec[layer.kind] += time.perf_counter() - t0
            dt = time.perf_counter() - t_chunk
            print(
                f"CHUNK {ci} start={s0} len={s1-s0}: {dt:.1f}s  " + "  ".join(f"{k}={v:.1f}s" for k, v in sec.items()),
                flush=True,
            )
            ttnn.deallocate(x)
        print("DEPTH_PROBE_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
