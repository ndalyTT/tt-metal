# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Minimal repro: ttnn.sparse_matmul silently mis-computes with
out_block != (1, 1) when per_core_M > 1 on the is_input_a_sparse path.

Measured on Blackhole p300c (1x1 mesh), tt-metal @ this checkout:

    ob=(1,1) osw=1 : PCC ~0.9936  (bfp4 quantization baseline)
    ob=(1,2) osw=2 : PCC ~0.836   (structurally wrong, all experts)
    ob=(1,2) osw=1 : PCC ~0.0002  (garbage)

With per_core_M == 1 (decode-shaped calls) a wide out_block matches the
(1,1) result bit-for-bit, so the optimized decoder only uses wide out_blocks
for single-M-tile sparse matmuls. No host/device assert fires in any case:
the result is silently wrong. Upstream issue to file against tt-metal.

Run: python tests/repro_sparse_matmul_out_block.py
"""

import torch

import ttnn


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    torch.manual_seed(1)
    E, T, K, N = 128, 256, 1920, 2688
    act_t = torch.randn(1, E, T, K) * 0.1
    w_t = torch.randn(1, E, K, N) * 0.02
    union = torch.zeros(1, 1, 1, E)
    union[0, 0, 0, torch.randperm(E)[:100]] = 1.0
    ref = torch.zeros(1, E, T, N)
    for e in range(E):
        if union[0, 0, 0, e] > 0:
            ref[0, e] = act_t[0, e].float() @ w_t[0, e].float()

    act = ttnn.from_torch(act_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh)
    sp = ttnn.from_torch(union, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
    from models.common.utility_functions import comp_pcc

    def pc(obw, osw):
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(7, 6),
            in0_block_w=12,
            out_subblock_h=1,
            out_subblock_w=osw,
            out_block_h=1,
            out_block_w=obw,
            per_core_M=T // 32,
            per_core_N=2,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        )

    mask = union[0, 0, 0].bool()
    for name, (obw, osw) in {"ob1x1_osw1": (1, 1), "ob1x2_osw2": (2, 2), "ob1x2_osw1": (2, 1)}.items():
        out = ttnn.sparse_matmul(
            act,
            w,
            sparsity=sp,
            nnz=None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([32, 32]),
            is_input_a_sparse=True,
            program_config=pc(obw, osw),
            dtype=ttnn.bfloat8_b,
        )
        o = ttnn.to_torch(out).float().reshape(1, E, T, N)
        _, pcc = comp_pcc(ref[0, mask], o[0, mask], 0.99)
        print(f"{name}: pcc={pcc}")
    ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
