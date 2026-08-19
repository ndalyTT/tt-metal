# Repro: a FAILED trace capture must not permanently consume trace-region
# budget ("phantom bytes").
#
# Bug (tt-metal, pre-fix): MeshTrace::populate_mesh_buffer incremented the
# device trace_buffers_size counter BEFORE validating region fit / creating
# the MeshBuffer, and ~MeshTraceBuffer only decrements when mesh_buffer was
# actually created. So every failed end_trace_capture left the counter
# permanently inflated by the failed trace's padded size. In the stage-10 TTI
# release run, four failed prefill-trace captures (~100+ MB each) poisoned the
# counter until even a ~1 MB decode-trace capture hit
#   TT_FATAL mesh_trace.cpp:78 "Creating trace buffers of size 620748800B ..."
# and killed the vLLM engine 4.2 h into mmlu_pro.
#
# This script: tiny 1 MB trace region; (1) capture a trace larger than the
# region -> expect a caught failure; release the half-open capture
# best-effort (same degradation path the serving generator uses); (2) capture
# a small trace -> MUST succeed. Pre-fix, step 2 fails with phantom bytes.
import torch

import ttnn

TRACE_REGION = 1024 * 1024

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=TRACE_REGION)
try:
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def big(t, n):
        for _ in range(n):
            t = ttnn.relu(t)
        return t

    # warm/compile
    big(x, 5)
    ttnn.synchronize_device(mesh)

    # Step 1: capture that cannot fit the 1 MB region.
    failed = False
    tid = None
    try:
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        big(x, 6000)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    except Exception as e:  # noqa: BLE001
        failed = True
        print(f"STEP1_CAPTURE_FAILED (expected): {type(e).__name__}", flush=True)
        if tid is not None:
            try:
                ttnn.release_trace(mesh, tid)
            except Exception:  # noqa: BLE001
                pass
    if not failed:
        print("STEP1_UNEXPECTED_SUCCESS: enlarge the traced body", flush=True)
        raise SystemExit(2)

    # Step 2: a small capture must still fit — no phantom bytes left behind.
    try:
        tid2 = ttnn.begin_trace_capture(mesh, cq_id=0)
        big(x, 5)
        ttnn.end_trace_capture(mesh, tid2, cq_id=0)
        ttnn.execute_trace(mesh, tid2, cq_id=0, blocking=True)
        ttnn.release_trace(mesh, tid2)
        print("STEP2_OK: small capture succeeded after a failed capture (no phantom bytes)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"POISON_REPRODUCED: small capture failed after a failed capture: {e}", flush=True)
        raise SystemExit(1)
finally:
    ttnn.close_mesh_device(mesh)
