# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CCL microbenchmark for the multichip-decoder plan on the QuietBox2 (2xP300)
1x4 Blackhole ring.

Measures, for decode-size and prefill-size activations:
  - all_gather_async (dim=1 stack) + fast_reduce_nc   (1 CCL + local reduce)
  - reduce_scatter_minimal_async + all_gather_async   (2 CCLs, bandwidth-optimal)
at num_links in {1, 2}, with correctness checks against torch.

Usage: python .../bench_ccl_microbench.py
"""

import time

import torch

import ttnn

TP = 4
HIDDEN = 2688
ITERS = 64


def run_case(mesh, ccl, kind, rows, links, results):
    torch.manual_seed(0)
    # Per-device partial tensors: device d holds partial_d; allreduce = sum_d partial_d.
    partials = torch.randn(TP, 1, rows, HIDDEN)
    want = partials.sum(dim=0, keepdim=False).unsqueeze(0)  # (1,1,rows,HIDDEN)
    x = ttnn.from_torch(
        partials.reshape(TP, 1, rows, HIDDEN),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )  # each device: (1,1,rows,HIDDEN)

    def ag_reduce():
        g = ttnn.experimental.all_gather_async(
            x,
            dim=0,
            cluster_axis=1,
            mesh_device=mesh,
            topology=ttnn.Topology.Ring,
            multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
            num_links=links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            barrier_semaphore=ccl.get_barrier_semaphore(),
        )
        return ttnn.experimental.fast_reduce_nc(g, dims=[0], output=None, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def rs_ag():
        s = ttnn.experimental.reduce_scatter_minimal_async(
            x,
            dim=3,
            multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
            num_links=links,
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
            num_links=links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            barrier_semaphore=ccl.get_barrier_semaphore(),
        )

    for name, fn in (("ag+reduce", ag_reduce), ("rs+ag", rs_ag)):
        try:
            out = fn()
            got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
            ok = True
            for d in range(TP):
                dev = got[d : d + 1] if got.shape[0] == TP else got
                err = (dev.reshape(1, 1, rows, HIDDEN) - want).abs().max().item()
                rel = err / want.abs().max().item()
                if rel > 0.02:
                    ok = False
            # warm + trace timing
            fn()
            ttnn.synchronize_device(mesh)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            r = fn()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(ITERS):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            dt = (time.perf_counter() - t0) / ITERS * 1e6
            ttnn.release_trace(mesh, tid)
            results.append((kind, rows, links, name, ok, dt))
            print(f"[{kind} rows={rows} links={links}] {name}: correct={ok} {dt:.1f} us/iter")
        except Exception as e:
            results.append((kind, rows, links, name, False, None))
            print(f"[{kind} rows={rows} links={links}] {name}: FAILED {type(e).__name__}: {e}")


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, TP), trace_region_size=32 * 1024 * 1024)
    print("mesh open:", mesh.shape)
    import sys

    sys.path.insert(0, ".")
    from models.demos.gpt_oss.tt.ccl import CCLManager

    ccl = CCLManager(mesh, num_links=1, topology=ttnn.Topology.Ring)
    results = []
    for links in (1, 2):
        run_case(mesh, ccl, "decode", 32, links, results)
    for links in (1, 2):
        run_case(mesh, ccl, "prefill", 2048, links, results)
    print("\nSummary:")
    for r in results:
        print(r)
    ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
