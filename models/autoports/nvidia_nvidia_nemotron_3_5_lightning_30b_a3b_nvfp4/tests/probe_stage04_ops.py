# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Stage-04 standalone op probes on the 1x4 mesh.

--probe topk        : ttnn.topk(k=6) latency at width 128 vs padded 256/512
                      (is there a faster multi-core path at wider widths?)
--probe mm_rs       : fused ttnn.experimental.matmul_reduce_scatter_async for
                      the prefill row-parallel wo shape (2048x1024 @ 1024x2688,
                      scatter dim 3) vs separate matmul + reduce_scatter.
--probe rs2_ag1     : stability of reduce_scatter@2links -> all_gather@1link
                      composite (the 2+2 composite corrupts; mixed untested).
                      Runs 32 iterations and checks vs torch each time.
--probe ccl_bfp8_pf : prefill rs+ag all-reduce wall time bf16 vs bfp8 payload
                      at (1,1,2048,2688).
"""

import argparse
import time

import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import (
    get_ccl_manager,
    open_multichip_mesh,
)

TILE = 32


def _trace_time(mesh, fn, iters=64):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t0) / iters
    ttnn.release_trace(mesh, tid)
    return dt, out


def probe_topk(mesh):
    torch.manual_seed(7)
    x = torch.randn(1, 1, TILE, 128)
    for width in (128, 256, 512):
        xt = torch.full((1, 1, TILE, width), -1e9)
        xt[..., :128] = x
        dev = ttnn.as_tensor(
            xt,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        dt, out = _trace_time(mesh, lambda: ttnn.topk(dev, k=6, dim=-1, sorted=True))
        vals = ttnn.to_torch(ttnn.get_device_tensors(out[0])[0]).float()
        ref_vals, _ = torch.topk(xt.float(), k=6, dim=-1)
        ok = torch.allclose(vals, ref_vals, atol=0.05, rtol=0.02)
        print(f"[topk] width={width}: {dt * 1e6:.1f} us/iter correct={ok}")


def probe_mm_rs(mesh):
    torch.manual_seed(7)
    ccl = get_ccl_manager(mesh)
    S, Kl, N = 2048, 1024, 2688
    x = torch.randn(1, 1, S, Kl) * 0.1
    w = torch.randn(Kl, N) * 0.1
    xt = ttnn.as_tensor(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    wt = ttnn.as_tensor(
        w,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def sep():
        mm = ttnn.matmul(xt, wt, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.experimental.reduce_scatter_minimal_async(
            mm,
            dim=3,
            multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
            num_links=1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring,
            cluster_axis=1,
            barrier_semaphore=ccl.get_barrier_semaphore(),
        )

    dt, _ = _trace_time(mesh, sep, iters=16)
    print(f"[mm_rs] separate matmul + rs: {dt * 1e6:.0f} us/iter")

    import os

    GX, GY = int(os.environ.get("MMRS_GX", 8)), int(os.environ.get("MMRS_GY", 6))
    try:
        grid = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        sems = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(3)]
        rep = ttnn.ReplicateTensorToMesh(mesh)
        inter_buf = ttnn.from_torch(
            torch.zeros(1, 1, S, N),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        out_buf = ttnn.from_torch(
            torch.zeros(1, 1, S, N // 4),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )

        mm_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(GX, GY),  # rows below GY: matmul; rows >= GY: RS workers
            in0_block_w=4,
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=-(-S // TILE // GY),
            per_core_N=-(-N // TILE // GX),
            transpose_mcast=False,
            fused_activation=None,
        )
        ck = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, packer_l1_acc=True
        )

        def fused():
            return ttnn.experimental.matmul_reduce_scatter_async(
                xt,
                wt,
                persistent_intermediate_buffer=inter_buf,
                persistent_output_buffer=out_buf,
                dim=3,
                multi_device_global_semaphore=sems,
                reduce_scatter_core_grid_offset=(0, GY),
                num_links=1,
                topology=ttnn.Topology.Ring,
                memory_config_rs=ttnn.DRAM_MEMORY_CONFIG,
                memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
                program_config=mm_pc,
                compute_kernel_config=ck,
            )

        dt, _ = _trace_time(mesh, fused, iters=16)
        print(f"[mm_rs] fused matmul_reduce_scatter_async: {dt * 1e6:.0f} us/iter")
    except Exception as e:
        print(f"[mm_rs] fused op failed: {type(e).__name__}: {str(e)[:900]}")


def probe_rs2_ag1(mesh):
    torch.manual_seed(7)
    ccl = get_ccl_manager(mesh)
    rows, width = 2048, 2688
    parts = [torch.randn(1, 1, rows, width) for _ in range(4)]
    ref = sum(parts)
    dev = ttnn.as_tensor(
        torch.cat(parts, dim=0),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    for rs_links, ag_links in ((2, 1), (1, 2)):
        bad = 0
        for i in range(32):
            s = ttnn.experimental.reduce_scatter_minimal_async(
                dev,
                dim=3,
                multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
                num_links=rs_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=ttnn.Topology.Ring,
                cluster_axis=1,
                barrier_semaphore=ccl.get_barrier_semaphore(),
            )
            g = ttnn.experimental.all_gather_async(
                s,
                dim=3,
                cluster_axis=1,
                mesh_device=mesh,
                topology=ttnn.Topology.Ring,
                multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
                num_links=ag_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                barrier_semaphore=ccl.get_barrier_semaphore(),
            )
            for d, t in enumerate(ttnn.get_device_tensors(g)):
                err = (ttnn.to_torch(t).float() - ref).abs().max().item()
                if err > 0.5:
                    bad += 1
                    print(f"[rs{rs_links}_ag{ag_links}] iter {i} dev {d}: maxerr {err:.3f}")
            s.deallocate(True)
            g.deallocate(True)
        print(f"[rs{rs_links}_ag{ag_links}] corrupt device-readbacks over 32 iters: {bad}")


def probe_ccl_bfp8_pf(mesh):
    torch.manual_seed(7)
    ccl = get_ccl_manager(mesh)
    rows, width = 2048, 2688
    x = torch.randn(1, 1, rows, width)

    for dtype, name in ((ttnn.bfloat16, "bf16"), (ttnn.bfloat8_b, "bfp8")):
        dev = ttnn.as_tensor(
            x,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        def ar():
            s = ttnn.experimental.reduce_scatter_minimal_async(
                dev,
                dim=3,
                multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
                num_links=1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=ttnn.Topology.Ring,
                cluster_axis=1,
                barrier_semaphore=ccl.get_barrier_semaphore(),
            )
            return ttnn.experimental.all_gather_async(
                s,
                dim=3,
                cluster_axis=1,
                mesh_device=mesh,
                topology=ttnn.Topology.Ring,
                multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
                num_links=1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                barrier_semaphore=ccl.get_barrier_semaphore(),
            )

        dt, _ = _trace_time(mesh, ar, iters=16)
        print(f"[ccl_bfp8_pf] rs+ag S={rows} payload={name}: {dt * 1e6:.0f} us/iter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True, choices=["topk", "mm_rs", "rs2_ag1", "ccl_bfp8_pf"])
    args = ap.parse_args()
    mesh = open_multichip_mesh()
    try:
        {"topk": probe_topk, "mm_rs": probe_mm_rs, "rs2_ag1": probe_rs2_ag1, "ccl_bfp8_pf": probe_ccl_bfp8_pf}[
            args.probe
        ](mesh)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
