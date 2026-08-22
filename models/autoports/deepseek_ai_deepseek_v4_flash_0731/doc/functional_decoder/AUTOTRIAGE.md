# AUTOTRIAGE

## Diagnosis

The profiler-only layer-0 hang was caused by the evidence harness reading profiler data through the opened 2x2 parent mesh while decoder work was submitted through its 1x1 child submesh.  The first `ttnn.ReadDeviceProfiler(parent)` after model construction faned the read across all four parent devices and blocked in the real-time profiler/dispatch path.  This is not evidence of a decoder kernel deadlock: the same production decoder completed the unprofiled correctness runs, and live triage found healthy ARC heartbeats plus passing watcher, circular-buffer, L1, and initial NoC-location checks.

There was a second harness defect in teardown.  The runner closed a parent with a live child submesh without first calling `parent.quiesce_devices()`.  TTNN's own `MeshDevice` binding explicitly requires quiescing a carved parent before close to drain shared command queues and clear the child's in-use state.  That explains the earlier `cq ID 0 is in use by parent mesh ID 0 during close of mesh ID 1` failures after otherwise useful submesh profiler captures; it does not justify switching profiler reads to the parent.

## Triage Evidence

The live capture is preserved in `triage/profiler_parent_flush/tt-triage.txt`; the machine-readable check summary is `triage/profiler_parent_flush/triage-summary.txt`.

- The process had completed decoder construction (`REAL_GATE build_seconds=15.065`) and then stopped before the first `PERF_PREFILL` signpost, exactly at the build-time profiler flush.
- `check_arc.py`, `dump_watcher_ringbuffer.py`, `check_cb_inactive.py`, `check_l1_status.py`, `check_eth_status.py`, and `check_noc_locations.py` all completed as pass in the triage summary.
- Device call stacks were concentrated in dispatch/profiler firmware: `cq_realtime_profiler`, `cq_realtime_profiler_push`, `dispatch_subordinate_realtime_profiler`, and CQ dispatch waits.
- Several NoC-counter and binary-integrity checks observed a non-idle live workload.  They do not isolate a decoder op: triage sampled while the profiler flush was outstanding, and the later “broken during triage” reports explicitly say those cores were halted by the triage procedure itself.
- The blocked C++ read did not unwind after two terminal interrupts.  It was terminated by exact PID and all devices were reset before further hardware use.

## Source Evidence

- `tools/run_real_layer_gate.py` opened a 2x2 parent, carved a 1x1 child, ran every tensor and trace operation on the child, but its profiler helper called `ttnn.ReadDeviceProfiler(parent)`.
- `ReadMeshDeviceProfilerResults` in `tt_metal/impl/profiler/tt_metal_profiler.cpp` iterates `mesh_device.get_devices()` and reads each device before post-processing.  Passing the parent therefore changes the scope from the active child to all four devices.
- `MeshDevice.quiesce_devices` is documented in `ttnn/core/distributed/distributed_nanobind.cpp` as the required operation before closing a mesh with carved submeshes; otherwise close can throw that its CQ is still in use by a child.
- Repository tests profile carved workloads with `ttnn.ReadDeviceProfiler(submesh_device)`, including CCL stress and Blackhole CI tests.  The active execution mesh is the correct profiler-read scope.

## Downstream Effects

The parent-read experiment cannot be used as performance evidence.  It hung before either timing window and required a reset.  Earlier submesh captures that reached post-processing can still help diagnose the teardown issue, but incomplete signpost windows or failed process exits are not final gate evidence.  Decoder correctness artifacts are unaffected because they were produced in separate, reset, non-profiler processes.

## Proposed Fix

Keep profiler scope and work scope identical:

1. Read and synchronize profiler data through the 1x1 `device` submesh.
2. Preserve mid-run drains so warmup/build records cannot exhaust profiler storage before measured windows.
3. Release any trace, call `parent.quiesce_devices()`, and only then close the parent mesh.
4. Treat a profiling process as valid evidence only if both signpost windows are present, profiler post-processing succeeds, and the runner exits cleanly.
5. Continue to reset and health-check the board between the serialized layer-kind captures.

Validation after applying this model-local fix passed for layers 0, 2, 3, and 4.  Every combined Tracy runner exited zero, every close completed without a CQ ownership error, post-processing exited zero, and both filtered `tt-perf-report` windows contain device operations.  The retained provenance and reports are under `tracy/layer{0,2,3,4}`.

## Uncertainty

The capture proves a profiler/dispatch ownership mismatch and rules against a normal decoder-kernel hang, but it does not prove which internal profiler semaphore or CQ record was the first unsatisfied dependency.  A framework-level root-cause fix would require an isolated TT-Metal reproducer and is outside this model-local stage.  The model-local correction is independently supported by the public submesh teardown contract, existing profiler uses in repository tests, and the four clean validation captures above.
