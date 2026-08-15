# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fast iteration driver: one layer kind, real weights, prefill + decode PCC.

Usage: python .../debug_driver.py --kind mamba --seq 128 --steps 4 [--batch 1]
"""

import argparse

import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import (
    FunctionalDecoder,
    PagedCacheConfig,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.reference import (
    build_reference_block,
    reference_decode_step,
    reference_prefill,
)
from models.common.utility_functions import comp_pcc

KIND_LAYER = {"mamba": 0, "attention": 5, "moe": 1}


def make_page_table(batch, blocks_per_user, max_num_blocks, seed=0):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(max_num_blocks, generator=g)[: batch * blocks_per_user]
    return perm.reshape(batch, blocks_per_user).to(torch.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(KIND_LAYER))
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=0, help="chunked prefill chunk size (0 = one shot)")
    ap.add_argument("--trace", action="store_true", help="run decode via captured trace replay")
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = hw.load_hf_config()
    lyr = KIND_LAYER[args.kind]
    sd = hw.load_block_state_dict(lyr, config=cfg)
    ref = build_reference_block(cfg, lyr, sd)

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    try:
        B, S = args.batch, args.seq
        total = S + args.steps
        block = 64
        blocks_per_user = -(-(total + 63) // block) + 1
        paged = PagedCacheConfig(block_size=block, max_num_blocks=max(64, B * blocks_per_user + 8))
        dec = FunctionalDecoder.from_state_dict(
            sd,
            hf_config=cfg,
            layer_idx=lyr,
            mesh_device=mesh,
            max_batch_size=B,
            max_seq_len=max(S, args.chunk or S),
            paged_config=paged,
        )
        pt_torch = make_page_table(B, blocks_per_user, paged.max_num_blocks)
        pt = ttnn.from_torch(pt_torch, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)

        x = (torch.randn(B, S, cfg.hidden_size) * 0.5).to(torch.bfloat16).float()

        # Reference prefill
        ref_out, cache = reference_prefill(ref, x)

        # TTNN prefill
        xt = ttnn.from_torch(x.reshape(1, B, S, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        if args.chunk:
            assert B == 1
            outs = []
            for s0 in range(0, S, args.chunk):
                s1 = min(s0 + args.chunk, S)
                xc = ttnn.from_torch(
                    x[:, s0:s1].reshape(1, 1, s1 - s0, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh
                )
                oc = dec.prefill_forward(xc, user_id=0, page_table=pt, chunk_start_idx=s0)
                outs.append(ttnn.to_torch(oc).float())
            tt_out = torch.cat(outs, dim=2).reshape(B, S, -1)
        else:
            out = dec.prefill_forward(xt, page_table=pt, user_ids=list(range(B)))
            tt_out = ttnn.to_torch(out).float().reshape(B, S, -1)

        passing, pcc = comp_pcc(ref_out, tt_out, 0.995)
        print(f"PREFILL kind={args.kind} B={B} S={S} chunk={args.chunk}: pcc={pcc} pass={passing}")

        # Decode steps
        cur_pos = torch.full((B,), S, dtype=torch.int32)
        if args.trace:
            steps_x = [(torch.randn(B, 1, cfg.hidden_size) * 0.5).to(torch.bfloat16).float() for _ in range(args.steps)]
            # Persistent device inputs; step 0 doubles as compile/warmup.
            xdt = ttnn.from_torch(
                steps_x[0].reshape(1, 1, B, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh
            )
            cpt = ttnn.from_torch(cur_pos, dtype=ttnn.int32, device=mesh)
            out0 = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
            ttnn.synchronize_device(mesh)
            ref_d = reference_decode_step(ref, steps_x[0], cache)
            passing, pcc = comp_pcc(ref_d, ttnn.to_torch(out0).float().reshape(B, 1, -1), 0.995)
            print(f"DECODE warmup pos={cur_pos.tolist()}: pcc={pcc} pass={passing}")
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            out_t = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            for step in range(1, args.steps):
                cur_pos += 1
                xh = ttnn.from_torch(steps_x[step].reshape(1, 1, B, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                ch = ttnn.from_torch(cur_pos, dtype=ttnn.int32)
                ttnn.copy_host_to_device_tensor(xh, xdt)
                ttnn.copy_host_to_device_tensor(ch, cpt)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                ref_d = reference_decode_step(ref, steps_x[step], cache)
                tt_d = ttnn.to_torch(out_t).float().reshape(B, 1, -1)
                passing, pcc = comp_pcc(ref_d, tt_d, 0.995)
                print(f"DECODE traced step={step} pos={cur_pos.tolist()}: pcc={pcc} pass={passing}")
            ttnn.release_trace(mesh, tid)
        else:
            for step in range(args.steps):
                xd = (torch.randn(B, 1, cfg.hidden_size) * 0.5).to(torch.bfloat16).float()
                ref_d = reference_decode_step(ref, xd, cache)
                xdt = ttnn.from_torch(
                    xd.reshape(1, 1, B, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh
                )
                cpt = ttnn.from_torch(cur_pos, dtype=ttnn.int32, device=mesh)
                od = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
                tt_d = ttnn.to_torch(od).float().reshape(B, 1, -1)
                passing, pcc = comp_pcc(ref_d, tt_d, 0.995)
                print(f"DECODE step={step} pos={cur_pos.tolist()}: pcc={pcc} pass={passing}")
                cur_pos += 1
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
