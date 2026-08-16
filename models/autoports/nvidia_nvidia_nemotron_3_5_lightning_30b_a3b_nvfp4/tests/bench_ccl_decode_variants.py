# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Decode-size all-reduce variants on the QuietBox2 1x4 Blackhole ring.

Candidates for the per-layer decode collective (32x2688 bf16 partials):
  A. all_gather_async(dim=0) + fast_reduce_nc          [+ barrier]
  B. same, no barrier semaphore
  C. same, L1 output memory configs
  D. all_reduce_async one-shot (Ring)
  E. reduce_scatter_minimal_async only (sharded-residual contract probe)
  F. all_gather_async only (payload-latency floor probe)
"""

import time

import torch

import ttnn

TP = 4
HIDDEN = 2688
ITERS = 128


def time_traced(mesh, fn):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    for _ in range(ITERS):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t0) / ITERS * 1e6
    ttnn.release_trace(mesh, tid)
    return dt


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, TP), trace_region_size=32 * 1024 * 1024)
    import sys

    sys.path.insert(0, ".")
    from models.demos.gpt_oss.tt.ccl import CCLManager

    ccl = CCLManager(mesh, num_links=1, topology=ttnn.Topology.Ring)

    torch.manual_seed(0)
    partials = torch.randn(TP, 1, 32, HIDDEN)
    want = partials.sum(dim=0).unsqueeze(0)
    x = ttnn.from_torch(
        partials,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )

    def check(out, name, gather_dim=None):
        got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
        errs = []
        for d in range(TP):
            errs.append((got[d].reshape(1, 32, HIDDEN) - want).abs().max().item())
        rel = max(errs) / want.abs().max().item()
        print(f"  {name}: max rel err {rel:.4f} {'OK' if rel < 0.02 else 'BAD'}")
        return rel < 0.02

    def ag(barrier=True, mem=ttnn.DRAM_MEMORY_CONFIG, links=1):
        return ttnn.experimental.all_gather_async(
            x,
            dim=0,
            cluster_axis=1,
            mesh_device=mesh,
            topology=ttnn.Topology.Ring,
            multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
            num_links=links,
            memory_config=mem,
            barrier_semaphore=ccl.get_barrier_semaphore() if barrier else None,
        )

    def variant_a():
        g = ag(True)
        return ttnn.experimental.fast_reduce_nc(g, dims=[0], output=None, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def variant_b():
        g = ag(False)
        return ttnn.experimental.fast_reduce_nc(g, dims=[0], output=None, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def variant_c():
        g = ag(False, ttnn.L1_MEMORY_CONFIG)
        return ttnn.experimental.fast_reduce_nc(g, dims=[0], output=None, memory_config=ttnn.L1_MEMORY_CONFIG)

    def variant_d():
        return ttnn.experimental.all_reduce_async(
            x, cluster_axis=1, mesh_device=mesh, topology=ttnn.Topology.Ring, num_links=1
        )

    def variant_e():
        return ttnn.experimental.reduce_scatter_minimal_async(
            x,
            dim=3,
            multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
            num_links=1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring,
            cluster_axis=1,
            barrier_semaphore=ccl.get_barrier_semaphore(),
        )

    def variant_f():
        return ag(False)

    for name, fn, verify in (
        ("A ag+reduce+barrier", variant_a, True),
        ("B ag+reduce no-barrier", variant_b, True),
        ("C ag+reduce L1 no-barrier", variant_c, True),
        ("D all_reduce_async", variant_d, True),
        ("E reduce_scatter only", variant_e, False),
        ("F all_gather only", variant_f, False),
    ):
        try:
            out = fn()
            if verify:
                check(out, name)
            dt = time_traced(mesh, fn)
            print(f"[{name}] {dt:.1f} us/iter")
        except Exception as e:
            print(f"[{name}] FAILED {type(e).__name__}: {str(e)[:300]}")

    ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
