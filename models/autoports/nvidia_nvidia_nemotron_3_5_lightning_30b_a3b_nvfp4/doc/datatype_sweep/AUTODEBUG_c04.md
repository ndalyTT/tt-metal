# AUTODEBUG: c04_moeact_bfp4 decode trace-capture crash

`TT_FATAL: Writes are not supported during trace capture. trace id: 0` (x4 devices)
during the 3-layer smoke (`tests/smoke_precision_config.py`), only when
`activations.moe_activation_dtype: bfp8 -> bfp4` (`MultichipPolicy.moe_act_dtype =
ttnn.bfloat4_b`). Inspection-only pass (no device runs). All paths below are relative
to `models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/` unless they
start with `tt_metal/` or `ttnn/`.

---

## Direct observations (from logs + source, no interpretation)

1. **The exact assert is the MeshBuffer shard-write one.** Of the three
   "Writes are not supported during trace capture" TT_FATALs, only
   `FDMeshCommandQueue::write_shard_to_device` formats a trace id
   (`tt_metal/distributed/fd_mesh_command_queue.cpp:665`); the other two
   (`:486` write_shard_to_core, `:525` dram_core_counter) print no id. The observed
   message includes `trace id: 0`, so the write is a **MeshBuffer write**
   (host-payload upload to a replicated/sharded mesh buffer).

2. **Four parallel TT_FATAL lines = the per-device thread-pool fan-out.**
   `enqueue_write_shard_to_sub_grid` (replicated layout) dispatches
   `write_shard_to_device` per device coordinate on the dispatch thread pool
   (`tt_metal/distributed/mesh_command_queue_base.cpp:186-196`); each of the 4
   worker threads logs the TT_FATAL before throwing — matching the 4 identical
   `critical` lines at 21:17:34.863.

3. **`trace id: 0` = the model decode trace, not the sampler trace.** Mesh trace
   ids come from a global counter starting at 0
   (`tt_metal/distributed/mesh_trace.cpp:40-41`). In this smoke no prefill trace is
   captured before decode (the smoke's direct `prefill_tokens` call bypasses the
   traced-prefill visit counting, and generate()'s prefill is a first visit → eager
   only, `tt/generator.py:409-484`), so the first `begin_trace_capture` is the model
   decode trace at `tt/generator.py:351`; the sampler trace (`:357`) would be id 1.
   The crash happened **inside the model decode trace capture, before
   `end_trace_capture`**.

4. **Position within the capture, from the benign matmul warnings.** The two
   `Mismatch between computed ... Using computed config`
   (`ttnn/cpp/ttnn/operations/matmul/device/matmul_device_operation.cpp:825-830`)
   warnings are the mamba layer's decode DRAM-sharded projections:
   - shard [32,96], provided grid {0,0}-{3,6} = 28 cores → `in_proj`
     (n_proj_out 2576 padded to 2688, `resid_cores: int = 28`;
     `tt/multichip_decoder.py:367-369`, grid from `_grid_for_cores(28)` →
     y=7,x=4, `tt/optimized_decoder.py:208-227`);
   - shard [32,192], provided grid {0,0}-{1,7} = 16 cores → `out_proj`
     (hidden 2688 padded to 6*32*16 = 3072, `mamba_out_cores: int = 16`;
     `tt/multichip_decoder.py:370-373`).
   They appear **identically in the passing c00 log** (lines 66-69 of
   `doc/datatype_sweep/smoke/c00_baseline_bfp4lofi.log`) — benign, but they
   time-stamp the capture: eager pass warnings at 21:17:32.935/32.964, capture pass
   at 34.847/34.851, crash at **34.863 (+12 ms after mamba `out_proj`)**. The MoE
   layer (layer 1) is dispatched immediately after the mamba layer's all-reduce.

5. **Timing anomaly.** In c00, everything after the same point — rest of the model
   capture, `end_trace_capture`, the entire sampler capture, and the log line — takes
   **10 ms** (55.526 → 55.536). c04 spent **12 ms** before the write and never
   finished the model capture. The capture pass is enqueue-only, so those extra
   milliseconds must have gone somewhere host-side — consistent with a **JIT program
   compile** happening inside the capture pass before the fatal write.

6. **Reads also assert during capture**, with a different message
   (`Reads are not supported during trace capture.`,
   `tt_metal/distributed/fd_mesh_command_queue.cpp:573` and `:712`). Any host
   fallback that round-trips a device tensor (read → torch → write) would have died
   on the **read** first, with the read message. The observed write therefore
   carried a payload constructed on the host **without reading the device**: either
   a brand-new host tensor, or **program kernel binaries**.

7. **Only two non-test callers can reach `write_shard_to_device` mid-decode**:
   - host tensor upload (`tt_metal/impl/tensor/tensor_apis.cpp:210/254/395-400`,
     i.e. `from_torch`/`as_tensor`/`copy_host_to_device_tensor`), and
   - **program binary upload on first enqueue of a MeshWorkload**:
     `EnqueueMeshWorkload` runs `compile() → load_binaries() →
     generate_dispatch_commands()` on every call
     (`tt_metal/distributed/distributed.cpp:99-104`), and `load_binaries` for a
     never-before-enqueued workload allocates the kernel-bin MeshBuffer and calls
     `mesh_cq.enqueue_write_shard_to_sub_grid(...)`
     (`tt_metal/distributed/mesh_workload.cpp:129-193`, write at `:175`) — exactly
     the observed assert with the trace id, fanned out to 4 devices.
   (Global-semaphore creation also writes (`tt_metal/impl/buffers/global_semaphore.cpp:91`),
   but the CCL manager preallocates all semaphores at init and only cycles indices —
   `models/demos/gpt_oss/tt/ccl.py:39-88` — nothing is created per call.)

8. **The traced decode path contains no host-tensor creation.**
   `ttnn_decode_forward` (`tt/model.py:447-462`), the decoder layers and mixers have
   no `from_torch`/`as_tensor` (grep-verified); the code was explicitly audited for
   this (the AR persistent buffer is preallocated at init precisely to keep
   `ttnn.as_tensor` out of the runtime pass, comment at
   `tt/multichip_decoder.py:910-913`). No ttnn C++ op uploads host tensors during
   execution (repo grep: only the unused `copy_to_device_filtered`).

9. **What the bfp4 knob actually changes in the traced graph.** The config delta is
   exactly `activations.moe_activation_dtype bfp8 -> bfp4` (verified by diffing
   `doc/datatype_sweep/configs/c00...json` vs `c04...json`; mapping at
   `tt/precision.py:152-200`, consumed as `ad = self.pol.moe_act_dtype` at
   `tt/optimized_decoder.py:1505`). In the decode MoE layer this changes:
   - sparse up matmul output dtype (`tt/optimized_decoder.py:1523-1532`),
   - `unary_chain` relu² in/out dtype (`:1537-1539`),
   - sparse down matmul (is_input_a_sparse) in/out dtype (`:1547-1557`),
   - routed-combine matmul in1/output dtype (`dtype=ad`, `:1574-1581`),
   - the `hidden_pad→hidden` slice input dtype (`:1586-1587`) and the
     `Bt<TILE` slice (`:1710-1711`),
   - `ttnn.add(routed, shared)` in0 dtype (`:1712`), whose **output dtype is
     input-a's dtype** (`ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/binary_ng_device_operation.cpp:254-255,648`)
     → the MoE mixer now **emits bfloat4_b partials**, and
   - a **structurally new op that exists in no passing configuration**:
     `ttnn.typecast(t, bfloat8_b)` on the mixer output in `_all_reduce_decode`
     (`tt/multichip_decoder.py:930-934`; in c00 `t.dtype == pay == bfp8` so the
     branch is never taken).

10. **The mixer's dtype contract is violated by the knob.** The decoder pins the MoE
    decode all-reduce persistent buffer to bfp8 with the comment "The MoE mixer
    emits BFP8 partials regardless of the CCL policy"
    (`tt/multichip_decoder.py:902-906`), and `tt/precision.py:161-163` repeats that
    assumption. With `moe_act_dtype=bfp4` that invariant is false: the activation
    dtype leaks out of the sparse-expert intermediates, through the combine matmul
    and the routed+shared add, all the way to the CCL boundary.

11. **Controlled contrasts.** c00 (bfp8) and c01 (kv bfp4) capture fine;
    `tests/check_precision_propagation.py` ran a *prefill* (never captured) with
    `moe_act_dtype=bfp4` successfully. So every bfp4 op executes fine eagerly; only
    the *captured* decode dispatch dies — the signature of a host write, not a
    numerics/validation failure.

---

## Headline finding

**Mechanism:** during the decode trace capture (trace id 0), a program in the
bfp4-variant MoE decode segment is enqueued **whose MeshWorkload has never been
enqueued before** (`program_binary_status_` empty), so `EnqueueMeshWorkload →
load_binaries` performs a replicated kernel-binary MeshBuffer write
(`tt_metal/distributed/mesh_workload.cpp:175`) → `write_shard_to_device` hits the
trace-capture assert (`tt_metal/distributed/fd_mesh_command_queue.cpp:665`) on all
4 dispatch threads. The ~12 ms host-side stall before the write (vs. 10 ms for the
*entire* remaining capture sequence in c00) matches a JIT compile of that program
inside the capture pass. This is the already-known platform bug family ("programs
compiled after/during trace capture wedge the device",
`tests/repro_trace_prefill_hang.py`), which also explains the post-crash spin and
the corrupted kernel `.text` in the triage (the resident kernels — sampler topk,
`eltwise_binary_no_bcast` — are simply the tail of the *eager* pass, the last work
the device actually executed; the corruption is aftermath, not cause).

**Why only bfp4:** the c04 graph contains op-programs that exist in no other
configuration (observation 9) — bfp4-output sparse matmuls, bfp4 relu² chain,
bfp4-in eltwise add, bfp4 slices, bfp4-in1 combine matmul, and the entirely new
`typecast(bfp4→bfp8)` at `tt/multichip_decoder.py:934`. One of these compiles (or
re-compiles) during the capture pass instead of being cache-warm from the eager
pass at `tt/generator.py:336-348`.

**Model-level root cause (independent of which op misses):** `moe_act_dtype` was
meant to control the *sparse expert intermediates* (`tt/optimized_decoder.py:69`),
but it propagates out of the mixer through the combine matmul
(`tt/optimized_decoder.py:1574-1581`, `dtype=ad`) and the routed+shared add
(`:1712`), breaking the documented "mixer emits BFP8 partials" contract
(`tt/multichip_decoder.py:902-906`) and dragging the residual/CCL boundary ops into
untested bfp4 variants.

### Remaining uncertainty (stated honestly)

Static analysis could not identify *which* of the bfp4-variant programs misses the
program cache at capture time, nor why the eager pass at `tt/generator.py:338-346`
did not pre-warm it: all host-visible hash inputs (op attributes + tensor specs;
tensor hashes exclude buffer addresses — `ttnn/api/ttnn/tensor/tensor.hpp:257` with
empty storage attributes, `ttnn/api/ttnn/tensor/storage.hpp:198`) are deterministic
across the eager and capture passes. Two sub-hypotheses remain, distinguished by
experiment E1 below:

- **H1a — per-call recompile:** one bfp4-variant op produces a fresh
  MeshWorkload/program on *every* invocation (hash instability or a non-cached
  path in that op's bfp4 branch). Eager pass: compiles + uploads binaries (legal).
  Capture pass: compiles again → fatal write. Predicts program-cache entry growth
  on every eager decode step.
- **H1b — eager/capture hash divergence:** some hash input (spec, attribute, or
  factory index) differs between the two passes only under bfp4. Predicts stable
  cache entries across repeated eager steps, with the miss appearing only inside
  capture.

## Refuted hypotheses (from the task's candidate list)

- **(d) sampler trace being captured:** refuted. Trace ids start at 0
  (`mesh_trace.cpp:40-41`); the failing capture is id 0 = the model decode trace;
  the sampler capture (would-be id 1) never started. The corrupted topk kernels are
  the eager pass's sampler run left resident on the device (aftermath).
- **(c) host torch fallback for an unsupported-bfp4 op:** refuted for the observed
  message. A fallback must read the input first and would die with
  `Reads are not supported during trace capture.`
  (`fd_mesh_command_queue.cpp:712`), not the write assert. Also, all bfp4 ops
  demonstrably executed on device in the eager pass and in the bfp4 prefill check.
- **(a) lazy per-dtype host constant (LUT/scalar) upload:** refuted for the model
  code (observation 8: no host tensor creation in the traced path; AR buffers and
  CCL semaphores preallocated) and for ttnn C++ ops (grep, observation 7). The
  write payload is program binaries, not a constant tensor.
- **(b) matmul "Using computed config" fallback as the trigger:** demoted. The two
  warnings appear identically (same shapes, same count, same positions) in passing
  c00 runs, so the override itself is benign; its only evidentiary value is
  time-stamping the capture position (mamba layer) 12 ms before the crash.

## Predictions of the headline finding

1. c04 with `enable_trace=False` (pure eager decode) completes without the fatal —
   already indirectly evidenced by the eager pass and the bfp4 prefill check.
2. The failure is deterministic on the *first* decode `_compile_and_capture`, before
   any trace replay — matches the log (single decode step, then crash).
3. Under H1a, `mesh_device.num_program_cache_entries()` grows on every eager c04
   decode step (and is stable in c00). Under H1b it is stable in both, and only the
   capture pass misses.
4. Pinning the mixer output back to bfp8 (fix F1/F2) makes c04 capture succeed with
   c00-like graph structure; the sparse intermediates stay bfp4, so the sweep still
   measures what it intended.

## Smallest device experiments (to run later, in order; no capture until the last)

- **E1 (safe, decisive between H1a/H1b, no trace at risk):** modify a scratch copy
  of the smoke to run the decode step *eagerly two or three times* (duplicate the
  eager block `tt/generator.py:338-348`, never calling `begin_trace_capture`),
  printing `mesh.num_program_cache_entries()` after each step, under c04 and c00.
  Growth on step 2+ only under c04 identifies per-call recompile (H1a) — and the
  entry delta counts how many ops are affected — without ever wedging the device.
- **E2 (identify the op, still capture-free if E1 shows growth):** bisect the six
  bfp4 consumption sites by overriding to bfp8 one at a time in a scratch copy
  (up `:1523`, unary/act, down `:1547`, combine `:1574-1581`, the add path, the
  typecast input) and rerun E1's counter probe; the site whose bfp8 pin stops the
  entry growth is the offending op. If E1 showed no growth (H1b), instead run one
  c04 attempt with op debug logging (`enable_logging` / `tt::LogOp` debug) inside a
  try/except and read the last dispatched op before the fatal; expect a tt-smi
  reset afterwards.
- **E3 (validate the fix):** apply F1, rerun the c04 smoke end-to-end
  (`--compare` vs c00 JSON). Expect SMOKE_OK, PCC close to c00 (only the sparse
  intermediates change precision).

## Candidate fixes (smallest first)

- **F1 (model, recommended):** stop `moe_act_dtype` at the mixer boundary —
  restore the documented bfp8-partials contract. In `_experts`
  (`tt/optimized_decoder.py:1574-1581`) and the EP twin
  (`tt/multichip_decoder.py:793-800`), emit the routed combine at
  `ttnn.bfloat8_b if ad == ttnn.bfloat4_b else ad` (or unconditionally
  `self.dtype`/bfp8), keeping `dtype=ad` for the up/act/down intermediates only.
  This removes every bfp4-only op after the down matmul (combine output, slices,
  add, typecast) from the traced graph, honors
  `tt/multichip_decoder.py:902-906`, and matches the knob's stated intent
  (`tt/optimized_decoder.py:69`: "sparse expert intermediates").
- **F2 (equivalent, more explicit):** `routed = ttnn.typecast(routed, ttnn.bfloat8_b)`
  at the end of `_experts` when `ad == bfloat4_b` — one extra op per layer, but the
  typecast then also runs (and compiles) in prefill and in the eager pass.
  Weaker than F1 if the offending op is the typecast itself.
- **F3 (config layer, defensive):** in `tt/precision.py` document/enforce that
  `moe_activation_dtype=bfp4` applies to sparse intermediates only (pair with F1);
  optionally reject bfp4 until F1 lands so the sweep can't wedge a board.
- **F4 (platform, root fix if E1 confirms H1a):** fix the offending op's
  `compute_program_hash`/caching in tt-metal so its bfp4 variant caches like the
  bfp8 one; file with the E1/E2 evidence. Note: a "warm up twice before capture"
  generator workaround does *not* help under H1a (the third, captured, dispatch
  still recompiles) — only under H1b.

## Other potential issues (not the crash, found on the way)

- **Latent persistent-AR-buffer miss:** if `ccl_bfp8_decode` were ever False with
  `moe_act_dtype=bfp4`, the mixer's bfp4 output would silently miss the pinned-bfp8
  persistent AG buffer lookup (`tt/multichip_decoder.py:936`, `_ar_bufs` keyed by
  `(shape, dtype)` at `:922-926`) and the decode all-gather would run without its
  persistent output — a perf/allocation regression with no warning. F1 removes
  the possibility.
- **`precision.py` validates CCL payload dtypes but not the mixer-output dtype
  interaction** (`tt/precision.py:160-163` comment assumes the bfp8-partials
  invariant that c04 breaks) — worth an assertion once F1 lands.
