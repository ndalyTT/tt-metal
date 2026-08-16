# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Minimal repro attempt: ttnn.sparse_matmul with a BFLOAT4_B output dtype
under mesh trace capture.

Observed in the datatype-sweep stage (AUTODEBUG_c04.md + runs/e2_*.log):
in the full MoE decode graph, ANY sparse_matmul emitting bfloat4_b makes
trace capture fail with `TT_FATAL: Writes are not supported during trace
capture` (a program-binary upload inside capture) even though the identical
eager step compiled first and the program cache is stable across eager
iterations. bfp8/bf16 outputs never trigger it.

This standalone strips the model away: one sparse matmul, eager x2 (compile
+ cache-stability check), then trace capture of the same call. Run with
--dtype bfp4 and --dtype bfp8 to compare. If bfp4 fails here too, this is a
clean upstream repro; if it passes, the blocker is graph-context dependent
(record both outcomes).

Staged for OPERATOR upstream filing; not filed from autonomous runs.
"""

import argparse

import torch

import ttnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfp4", choices=["bfp4", "bfp8"])
    args = ap.parse_args()
    out_dtype = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b}[args.dtype]

    E, hidden, inter, T = 8, 256, 128, 32
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=8 * 1024 * 1024)
    try:
        x = ttnn.from_torch(
            torch.randn(1, 1, T, hidden),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        w = ttnn.from_torch(
            torch.randn(1, E, hidden, inter),
            dtype=ttnn.bfloat4_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        sp = torch.zeros(1, 1, 1, E)
        sp[..., :3] = 1.0
        sparsity = ttnn.from_torch(
            sp,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        # Same 1D mcast config family the model's _sparse_pc emits (inter=128
        # -> 4 N tiles on a 2x2 grid, per_core_N=1, K=8 tiles, ibw=8).
        pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(2, 2),
            in0_block_w=8,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=1,
            per_core_N=1,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        )

        def run():
            return ttnn.sparse_matmul(
                x,
                w,
                sparsity=sparsity,
                nnz=None,
                program_config=pc,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                output_tile=ttnn.Tile([32, 32]),
                dtype=out_dtype,
            )

        o = run()
        ttnn.deallocate(o)
        n1 = mesh.num_program_cache_entries()
        o = run()
        ttnn.deallocate(o)
        n2 = mesh.num_program_cache_entries()
        print(f"eager cache entries: {n1} -> {n2}", flush=True)

        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        o = run()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        ttnn.release_trace(mesh, tid)
        print(f"REPRO_PASS dtype={args.dtype} (no capture failure)", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
