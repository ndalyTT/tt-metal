# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Generate single-chip TTNN baseline outputs for the multichip comparison.

Runs the stage-02 OptimizedDecoder on a 1x1 mesh for one layer kind with
fixed seeds (S=333 non-aligned prefill + 3 decode steps, permuted page table)
and saves inputs + outputs to a .pt file. The multichip suite replays the
identical inputs on the 1x4 mesh and PCC-compares.

This runs in a separate process from the multichip tests because interleaving
single-device (1x1 submesh) ops with mesh CCLs deadlocks
reduce_scatter_minimal_async on this system — see
tests/repro_submesh_ccl_hang.py and doc/multichip_decoder/triage/.

Usage: python tests/gen_singlechip_baseline.py --kind mamba --out /tmp/b.pt
"""

import argparse

import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import (
    KIND_LAYER,
    from_tt,
    load_config,
    load_state_dict,
    make_page_table,
    rand_hidden,
    to_tt,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.optimized_decoder import OptimizedDecoder

BLOCK = 64
S, STEPS = 333, 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["mamba", "attention", "moe"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--real-weights", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(11)
    cfg = load_config()
    sd = load_state_dict(args.kind, real_weights=args.real_weights)
    total_ctx = S + STEPS + BLOCK
    bpu = -(-total_ctx // BLOCK)
    paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=bpu + 8)
    pt_torch = make_page_table(1, bpu, paged.max_num_blocks, seed=5)

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    try:
        dec = OptimizedDecoder.from_state_dict(
            sd,
            hf_config=cfg,
            layer_idx=KIND_LAYER[args.kind],
            mesh_device=mesh,
            max_batch_size=1,
            max_seq_len=512,
            paged_config=paged,
        )
        pt = to_tt(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        x = rand_hidden(1, S, cfg.hidden_size)
        out_p = from_tt(dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, S, -1)), page_table=pt)).reshape(1, S, -1)

        xds, decode_outs = [], []
        cur = torch.tensor([S], dtype=torch.int32)
        for _ in range(STEPS):
            xd = rand_hidden(1, 1, cfg.hidden_size)
            od = dec.decode_forward(
                to_tt(mesh, xd.reshape(1, 1, 1, -1)),
                cur_pos_tensor=to_tt(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                page_table=pt,
            )
            xds.append(xd)
            decode_outs.append(from_tt(od).reshape(1, 1, -1))
            cur += 1
    finally:
        ttnn.close_mesh_device(mesh)

    torch.save(
        {
            "kind": args.kind,
            "S": S,
            "steps": STEPS,
            "pt": pt_torch,
            "x": x,
            "prefill_out": out_p,
            "xds": xds,
            "decode_outs": decode_outs,
            "real_weights": args.real_weights,
        },
        args.out,
    )
    print(f"[gen-baseline] wrote {args.out}")


if __name__ == "__main__":
    main()
