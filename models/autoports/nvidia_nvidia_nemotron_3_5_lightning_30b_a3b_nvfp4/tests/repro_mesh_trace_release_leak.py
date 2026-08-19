# Repro: repeated mesh trace capture/release cycles exhaust the trace region.
#
# Observed in TTI release serving (stage 10): the vLLM generator releases and
# re-captures its decode+sampling traces whenever a novel prefill shape
# compiles new programs. After 624 such cycles over ~4.2 h of mmlu_pro
# traffic, ttnn.end_trace_capture died with
#   TT_FATAL mesh_trace.cpp:78: get_trace_buffers_size() <= trace_region_size
#   ("Creating trace buffers of size 620748800B ... only 536870912B")
# even though every previously captured trace id had been released via
# ttnn.release_trace. This script reproduces the growth standalone: with a
# 4 MB trace region and a ~0.3 MB trace, capture->execute->release in a loop
# should run indefinitely if release returns space; a leak kills it within
# ~a dozen cycles.
#
# Usage: python models/autoports/.../tests/repro_mesh_trace_release_leak.py
# (QuietBox2 Blackhole 1x4; any idle mesh works)
import torch

import ttnn

TRACE_REGION = 4 * 1024 * 1024
CYCLES = 300

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=TRACE_REGION)
try:
    x = ttnn.from_torch(
        torch.randn(1, 1, 512, 512),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def body(t):
        for _ in range(30):
            t = ttnn.add(t, t)
            t = ttnn.relu(t)
        return t

    body(x)  # warm/compile outside capture
    ttnn.synchronize_device(mesh)

    fatal_cycle = None
    try:
        for i in range(CYCLES):
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            body(x)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            ttnn.release_trace(mesh, tid)
            if i % 25 == 0:
                print(f"cycle {i} ok", flush=True)
    except Exception as e:  # noqa: BLE001
        fatal_cycle = i
        print(f"LEAK_REPRODUCED: capture/release cycle {i} failed: {e}", flush=True)

    if fatal_cycle is None:
        print(f"NO_LEAK: {CYCLES} capture/release cycles survived in a {TRACE_REGION}B region", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
