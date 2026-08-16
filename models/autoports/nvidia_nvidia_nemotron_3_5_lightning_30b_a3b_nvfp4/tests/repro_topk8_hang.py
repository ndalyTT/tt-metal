# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Minimal repro: ttnn.topk with k=8 hangs on this build/mesh.

WARNING: this script is EXPECTED TO HANG the device (observed 2026-08-16
during the full-model sampler sweep: Sampling1D configured with
max_top_k=8 never returned from its first ttnn.topk call; the process had
to be killed and the board reset with `tt-smi -r`). k=32 and k=16 on the
same shapes complete and are exact. Staged for OPERATOR upstream filing
alongside tests/repro_trace_prefill_hang.py — do not run in automated
suites.

Shape under test: bf16 TILE (1, 1, 1, 32768) per device on the 1x4
QuietBox2 Blackhole ring (the vocab-sharded logits shard), dim=-1.

Run manually: python .../tests/repro_topk8_hang.py [--k 8]
"""

import argparse

import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    mesh = open_full_model_mesh(trace_region_size=32 * 1024 * 1024)
    try:
        torch.manual_seed(0)
        x = ttnn.from_torch(
            torch.randn(1, 1, 1, 131072) * 4.0,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
        )
        idx = ttnn.from_torch(
            torch.arange(32768, dtype=torch.int32).reshape(1, 1, 1, 32768).to(torch.int16),
            dtype=ttnn.uint16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        print(f"calling ttnn.topk k={args.k} on (1,1,1,32768) bf16 per device...", flush=True)
        vals, idxs = ttnn.topk(x, k=args.k, dim=-1, indices_tensor=idx)
        print("TOPK_RETURNED", vals.shape, flush=True)  # k=8: never reached on this build
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
