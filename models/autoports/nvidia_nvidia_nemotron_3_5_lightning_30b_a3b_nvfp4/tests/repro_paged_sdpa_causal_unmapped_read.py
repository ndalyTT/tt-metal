# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Minimal reproducer: causal paged SDPA decode silently reads unmapped blocks
when k_chunk_size does not divide page_table_cols * block_size.

The paged *non-causal* path validates this
(sdpa_decode_device_operation.cpp:329: (page_table_shape[1] * k_shape[2]) %
k_chunk_size == 0) but the causal path does not, and the kernel iterates whole
K chunks over the virtual range, so the last chunk reads physical blocks that
the page table never mapped -> silent garbage that varies with unrelated
allocations (observed as a nondeterministic PCC ~0 decode and a bitwise
determinism failure in the NemotronH functional-decoder suite before the
model-side guard; see work_log step 12).

Run standalone: python tests/repro_paged_sdpa_causal_unmapped_read.py
Expected (buggy) behavior: max |out - ref| is large for k_chunk_size=512 with
a 7-block (448-token) page table, and near-zero for k_chunk_size=64.
Suggested fix in tt-metal: extend the divisibility TT_FATAL to the causal
paged path (or mask reads beyond the mapped virtual length).
"""

import torch

import ttnn


def main():
    torch.manual_seed(0)
    B, nkv, nq, dh, block = 1, 2, 32, 128, 64
    cols = 7  # virtual length 448: not divisible by 512
    max_blocks = 64
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    try:
        # Fill the whole physical cache with garbage, then map only `cols` blocks.
        # NaNs model uninitialized DRAM: finite out-of-window K is discarded by
        # the causal cur_pos mask, but NaN survives masking (NaN * 0 = NaN),
        # which is why the original failure was nondeterministic (it depended
        # on what previous allocations left in the unmapped blocks).
        k_cache_t = torch.full((max_blocks, nkv, block, dh), float("nan"))
        v_cache_t = torch.full((max_blocks, nkv, block, dh), float("nan"))
        pt = torch.randperm(max_blocks)[: B * cols].reshape(B, cols).to(torch.int32)
        S = 300  # tokens actually cached (< 448)
        k_lin = torch.randn(nkv, S, dh) * 0.5
        v_lin = torch.randn(nkv, S, dh) * 0.5
        for blk in range(cols):  # zero-init all *mapped* blocks first
            k_cache_t[pt[0, blk]] = 0.0
            v_cache_t[pt[0, blk]] = 0.0
        for t in range(S):
            blk, off = t // block, t % block
            k_cache_t[pt[0, blk], :, off] = k_lin[:, t]
            v_cache_t[pt[0, blk], :, off] = v_lin[:, t]
        k_cache = ttnn.from_torch(k_cache_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        v_cache = ttnn.from_torch(v_cache_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        pt_t = ttnn.from_torch(pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)

        q = torch.randn(1, B, nq, dh) * 0.5
        q_t = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        cur = ttnn.from_torch(torch.tensor([S - 1], dtype=torch.int32), device=mesh)

        # fp32 reference over the S cached tokens
        qh = q[0, 0].reshape(nkv, nq // nkv, dh)
        att = torch.einsum("krd,ktd->krt", qh, k_lin) * dh**-0.5
        att = att.softmax(-1)
        ref = torch.einsum("krt,ktd->krd", att, v_lin).reshape(nq, dh)

        for k_chunk in (64, 512):
            pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(8, 8), exp_approx_mode=False, q_chunk_size=0, k_chunk_size=k_chunk
            )
            out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_t,
                k_cache,
                v_cache,
                cur_pos_tensor=cur,
                page_table_tensor=pt_t,
                program_config=pc,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            o = ttnn.to_torch(out).float().reshape(-1)[: nq * dh].reshape(nq, dh)
            print(
                f"k_chunk_size={k_chunk}: max|out-ref| = {float((o - ref).abs().max()):.4f} "
                f"(virtual_len=448, divisible={448 % k_chunk == 0})"
            )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
