# Repro v2: trace-region growth across release+recapture cycles in the SERVING
# configuration (FABRIC_1D_RING + CCL inside the trace + two live traces +
# non-blocking replays), matching the stage-10 TTI-release crash:
#   TT_FATAL mesh_trace.cpp:78 after 624 decode/sampler release+recapture
#   cycles ("Creating trace buffers of size 620748800B ... only 536870912B").
# The plain single-trace capture/execute(blocking)/release loop does NOT leak
# (tests/repro_mesh_trace_release_leak.py, NO_LEAK at 300 cycles), so this
# script reproduces the serving pattern and prints the trace-region allocator
# stats each cycle to localize the growth.
#
# Ingredients are toggleable to bisect:
#   --no-ccl        traced body without the all_gather+fast_reduce collective
#   --blocking      replay with blocking=True before release
#   --one-trace     single trace instead of the model+sampler pair
import argparse
import sys

import torch

import ttnn

sys.path.insert(0, "/home/ttuser/nemo35lightning/tt-metal")
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import (  # noqa: E402
    get_ccl_manager,
    open_multichip_mesh,
)

ap = argparse.ArgumentParser()
ap.add_argument("--no-ccl", action="store_true")
ap.add_argument("--blocking", action="store_true")
ap.add_argument("--one-trace", action="store_true")
ap.add_argument("--cycles", type=int, default=40)
args = ap.parse_args()

mesh = open_multichip_mesh(trace_region_size=64 * 1024 * 1024)
try:
    ccl = None if args.no_ccl else get_ccl_manager(mesh)
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, 2688),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def body_a(t):
        for _ in range(10):
            t = ttnn.add(t, t)
        if ccl is not None:
            g = ttnn.experimental.all_gather_async(
                t,
                dim=0,
                cluster_axis=1,
                mesh_device=mesh,
                topology=ttnn.Topology.Ring,
                multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
                num_links=1,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                barrier_semaphore=ccl.get_barrier_semaphore(),
            )
            t = ttnn.experimental.fast_reduce_nc(g, dims=[0], output=None, memory_config=ttnn.L1_MEMORY_CONFIG)
        return t

    def body_b(t):
        for _ in range(5):
            t = ttnn.relu(t)
        return t

    def trace_stats():
        try:
            v = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
            return f"trace_view total={v.total_bytes_per_bank} alloc={v.total_bytes_allocated_per_bank} free={v.total_bytes_free_per_bank}"
        except Exception as e:  # noqa: BLE001
            return f"trace_view unavailable ({type(e).__name__})"

    body_a(x)
    body_b(x)
    ttnn.synchronize_device(mesh)
    print(f"warm: {trace_stats()}", flush=True)

    fatal = None
    try:
        for i in range(args.cycles):
            ta = ttnn.begin_trace_capture(mesh, cq_id=0)
            body_a(x)
            ttnn.end_trace_capture(mesh, ta, cq_id=0)
            tb = None
            if not args.one_trace:
                tb = ttnn.begin_trace_capture(mesh, cq_id=0)
                body_b(x)
                ttnn.end_trace_capture(mesh, tb, cq_id=0)
            for _ in range(3):
                ttnn.execute_trace(mesh, ta, cq_id=0, blocking=False)
                if tb is not None:
                    ttnn.execute_trace(mesh, tb, cq_id=0, blocking=False)
            if args.blocking:
                ttnn.synchronize_device(mesh)
            ttnn.release_trace(mesh, ta)
            if tb is not None:
                ttnn.release_trace(mesh, tb)
            if i % 5 == 0:
                print(f"cycle {i}: {trace_stats()}", flush=True)
    except Exception as e:  # noqa: BLE001
        fatal = i
        print(f"LEAK_REPRODUCED at cycle {i}: {e}", flush=True)

    if fatal is None:
        ttnn.synchronize_device(mesh)
        print(f"final: {trace_stats()}", flush=True)
        print(f"COMPLETED {args.cycles} serving-pattern release/recapture cycles", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
