# Optimized vLLM serving work log — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 09 (optimized-vllm). Mesh: QuietBox2 Blackhole 2x p300c = 4 chips,
MeshShape(1,4) (`P300x2`), FABRIC_1D_RING, TP=4. Starting point: stage 08
(vllm-integration) COMPLETE with stage-review clean-pass — serving already
measured at the standalone full-model bound (primary B=1 TPOT 15.42 ms vs
standalone 15.40 ms). This stage optimizes the serving path in place:
audit for avoidable overhead, run candidate experiments, and produce
same-harness before/after evidence.

Precision config: datatype-sweep-selected `c00_baseline_bfp4lofi`,
consumed by default (adapter passes no explicit policy; `server.log`
banner `precision config: c00_baseline_bfp4lofi` in every launch).
Context contract: `doc/context_contract.json` supported context
1,048,576 == served `--max-model-len` (no capability reduction).

**Engine-mode note (established mid-stage, see Step 10):** for this
model+adapter, vLLM resolves `async_scheduling=None` (no flag) to
**True**; the explicit `--async-scheduling` flag is a no-op vs the
default, and only `--no-async-scheduling` forces the sync engine
(offline `create_engine_config` preflight: None→True, True→True,
False→False; the TT plugin disables async only when the model lacks
`supports_async_decode`). Every default launch below therefore ran with
async scheduling resolved ON — including the stage-08 BEFORE primary,
which used the identical default launch, so BEFORE/AFTER are same-regime.
Stage-08 docs mislabeled default launches "sync engine"; an erratum is
appended to `doc/vllm_integration/work_log.md`.

## Step 0 — baseline (BEFORE) designation

BEFORE = the stage-08 final artifacts, measured 2026-08-17 on this same
machine, harness (`run_vllm_server`), mesh (P300x2), TT config
(`{"trace_region_size": 536870912, "fabric_config": "FABRIC_1D_RING"}`),
sampling mode (`sample_on_device_mode: all`), and workload shapes.
Snapshotted to `doc/optimized_vllm/before/` before any rerun (the runner
overwrites `readiness_vllm/`); `before/` bytes verified to match the
committed stage-08 artifacts.

- Primary single-user 128/128/1 conc-1 greedy, server `--max-num-seqs 1`,
  default engine mode (no scheduling flag → async scheduling resolved ON,
  see engine-mode note), warmed (`before/vllm_benchmark.json`):
  TTFT p50/p99 109.25/109.25 ms; TPOT mean/p99 15.418/15.418 ms;
  ITL p50/p99 15.401/15.830 ms; aggregate output throughput 61.90 tok/s;
  TPOT-derived decode 64.86 t/s/u.
- CI serving-burst 100/100/32 (no concurrency cap) greedy, server
  `--max-num-seqs 32 --async-scheduling` (flag redundant with the default
  resolution) (`before/vllm_ci_serving_benchmark.json`):
  TTFT p50/p99 5083.4/5084.5 ms; TPOT mean/p99 54.50/86.49 ms;
  ITL p50/p99 50.67/130.33 ms; aggregate 309.77 tok/s (18.35 t/s/u
  TPOT-derived — burst admission + serialized prefills affect TPOT; not a
  headline decode number).
- Full-model comparison bound (datatype-sweep post-selection, standalone
  traced token-out, warmed p128/g128): TTFT 109.0 ms, 15.40 ms/tok =
  64.95 t/s/u.

## Step 1 — serving-path overhead audit (code + timing)

Read `tt/generator_vllm.py` + `tt/generator.py` decode path against the
$optimize / $tt-enable-tracing serving contract. Steady-state device-sampled
decode step (`decode_forward`, B=1 greedy), measured in this stage's final
primary run (`server.log`, NEMOTRON_VLLM_TIMING):

| step component | cost | notes |
|---|---|---|
| host prep (page-table mirror compare, need_sync eval, params cache hit) | 0.06–0.09 ms | zero host→device writes on steady steps |
| submit: 2x non-blocking `ttnn.execute_trace` enqueue (model trace + Sampling1D split-sampling trace) | 0.01 ms | `blocking=False`; `tt_out_tok` feeds the persistent decode token input on device |
| in-call read | 0.02 ms | async split active: `read_from_device=False` returns the device token tensor; deferred read is `.cpu(blocking=False)` + event |
| sync steps | 2/192 (request boundaries only) | no per-token host token/pos/RoPE/page-table/seed refresh |

(The stage-08 audit quoted "submit 2.2 ms" from its own timing run; this
stage's B=1 measurements consistently show ~0.01 ms. Both are overlapped
host costs with no TPOT effect; the stage-08 figure is superseded for B=1
by the numbers above, which come from the final measured server.)

Device step time = 15.4 ms (52-layer decode + split sampler). Host work
(~0.1 ms) is fully overlapped: measured TPOT equals the standalone traced
token-out bound (15.410 vs 15.40 ms, +0.07%), so there is **zero avoidable
vLLM-specific overhead in the measured single-user path**. The remaining
15.4 ms is the full-model decode device bound itself (stage-04 layer-stack
e2e bound 15.49 ms; device-time floor 13.05 ms with the ~2.3 ms gap being
mamba per-op dispatch inside the trace — decoder-stack scope, not serving).

Contract items verified in code (unchanged from stage 08, fresh audit):
- traced decode + canonical split sampling only; no adapter sampling
  strategy, no host argmax, no full-logits readback in the measured path;
  eager decode raises (`enable_trace=False` rejected).
- persistent trace inputs: token (`tok_dev`, fed by sampler `tt_out_tok`),
  position (`pos_dev`, `plus_one` on device), page table (`pt_dev`,
  mirror-compare write-on-change), sampler k/p/temp/seed (key-cached,
  written only on change; seeds only for sampled rows).
- async split: `decode_forward(read_from_device=False)` → device tensor;
  `read_decode_output(async_read=True)` → `.cpu(blocking=False)` + event;
  `process_decode_output_host` formats. `supports_async_decode=True` and
  vLLM exercises it — the default engine mode resolves async scheduling ON
  because of this capability (Step 10).
- no torch/from_torch/to_torch, tilize/untilize, reshard, or blocking
  readback on the steady decode path (from_torch only at prefill
  boundaries and sync-step merges, which are request-boundary events).

## Step 2 — candidate list

| # | candidate | type | status |
|---|---|---|---|
| C1 | engine scheduling mode for the B=1 primary | measured (Cycles B, E; Step 10) | **default (async-resolved) kept**: forced sync (`--no-async-scheduling`) is slower — warmed TPOT 15.851 ms (63.09 t/s/u) vs default 15.410 ms (64.89), +2.9%; the explicit `--async-scheduling` flag is a no-op vs default (A/A: 15.405 vs 15.410-15.418) |
| C2 | merge model + sampler traces into one `execute_trace` | analysis | rejected: saves ≤0.01–2.2 ms of *overlapped* host enqueue; TPOT already equals the device bound, so no headline gain is possible; separate traces are required by the penalties/host-sampling modes (sampler swapped out per-batch) |
| C3 | reduce prep work (page-table `torch.equal` mirror compare) | analysis | rejected: 0.06–0.09 ms, overlapped; removing the compare would force either per-step writes (contract violation) or staleness risk |
| C4 | burst engine scheduling mode | measured (Cycles F, D2; Step 10) | **negligible**: forced-sync burst 298.7 tok/s vs default-async 303.1–309.8 tok/s (≈1.5–2%); default kept. The stage-08 "sync 230.8 vs async 309.8 (+34%)" attribution to the flag is **refuted** — see Step 10 |
| C5 | burst prefill batching / chunked prefill | analysis | rejected: mixed-length batched prefill is a model contract limit (mamba integrates pad rows — stage-05 evidence) and the TT plugin force-disables chunked prefill for non-chunking model types; prefills serialize by design |
| C6 | B=32 decode TPOT reduction | out of scope | B=32 single-user TPOT spans ~40–52 ms across runs and both engine modes (Step 10 table) — batch-32 MoE expert-union + routing device cost with run-to-run variance, not serving orchestration; decoder-stack work; batch-1 is the headline target |
| C7 | TTFT reduction | analysis | rejected: serving TTFT 109.42 ms vs standalone 109.0 ms (traced prefill inherited from stage 06); no serving-side overhead to remove |

## Step 3 — fresh contract evidence (reduced target, no server)

`pytest tests/test_vllm_adapter.py tests/test_vllm_adapter_sampled.py -v`
(NEMOTRON_VLLM_LAYERS=0,1,5, B=4): **9/9 passed in 26.9 s**
(`doc/optimized_vllm/pytest_adapter_stage09.tail.log`). Covers: steady-state
zero host writes + garbage-stale-input immunity, reset-step device/host token
merge, page-table change detection (changed AND unchanged), mamba slot_remap,
async split == sync tokens, host-sampling logits determinism, penalties
effectiveness, non-aligned prompt lengths 37/333, mixed penalty/greedy row
determinism.

## Step 4 — Cycle B: B=1 explicit `--async-scheduling` (later proven A/A)

`run_vllm_server --stages serve,benchmark --max-num-seqs 1
--no-benchmark-ci-serving` with `--async-scheduling`, same TT
config/mesh/workload. Result
(`candidates/bench_b1_async_primary_benchmark.json`): TPOT mean
**15.405 ms** (64.92 t/s/u); TTFT was the unwarmed first visit (635.4 ms,
one-time length-128 prefill-trace capture — matches stage-08 first-visit
618 ms). At the time this was framed as async-vs-sync; stage review round 1
+ the engine-mode preflight (Step 10) established the BEFORE baseline also
ran async-resolved, making this an **A/A control**: it proves the explicit
flag changes nothing (15.405 vs 15.418/15.410, within the ±0.4% noise
band). The genuine sync control is Cycle E (Step 10).

## Step 5 — CI serving-burst AFTER (Cycles D, D2 — B=32 async)

`run_vllm_server --stages serve,benchmark --max-num-seqs 32` with
`--async-scheduling` (identical command to the BEFORE burst; flag redundant
with default resolution). Two independent cycles (D's files were later
overwritten by the Step-10 control cycle, so D2 provides the final
artifacts; both recorded):

- Cycle D: 32/32 completed, TTFT p50/p99 5290.4/5291.6 ms, TPOT mean/p99
  54.76/88.24 ms, aggregate 303.1 tok/s.
- Cycle D2 (final artifacts `readiness_vllm/vllm_ci_serving_*.json`):
  32/32 completed, **TTFT p50/p99 5230.6/5231.6 ms, TPOT mean/p99
  54.82/87.96 ms, ITL p50/p99 50.66/140.95 ms, aggregate 304.65 tok/s**
  (18.24 t/s/u TPOT-derived).

vs BEFORE 309.77 tok/s / 54.50 ms: **-1.7% aggregate / +0.6% TPOT —
parity within run-to-run variance (D vs D2 differ by 0.5%); no
regression.** The cycles' B=32 single-user primary runs are kept as
context in `candidates/bench_b32_async_primary_*.json` (TPOT 43.74 /
43.58 ms — see the Step-10 B=32 variance table).

## Step 6 — final serving gates AFTER (Cycle C, B=32 default mode)

Held `--stages serve` open (`--max-num-seqs 32`, no scheduling flag →
async-resolved default, same as every default launch) and attached stages:

- sampling `--sampling-profile full`: **61 passed / 11 failed / 1 skipped**
  (`readiness_vllm/sampling_tests.log`) — same counts and same *classified
  family* as stage 08, with the flaky membership stage 08 already
  documented ("note the flaky membership across runs... consistent with a
  sporadic device RNG glitch"). Exact drift vs `before/sampling_tests.log`
  (ANSI-stripped FAILED diff): shared 9 = `test_seeding`,
  `test_same_seeds_reproduce_across_batches`,
  `test_specific_seed_reproducible[42]`, `test_batch1_seed_reproducible[1]`,
  `test_uniform_seed_deterministic[32-0]`,
  `test_uniform_seed_deterministic[32-1]`,
  `test_different_presence_penalties`,
  `test_presence_penalty_mixed_batch`, `test_allowed_token_ids`;
  BEFORE-only = `test_specific_seed_reproducible[0]`,
  `test_uniform_seed_deterministic[10-0]`; AFTER-only =
  `test_specific_seed_reproducible[999]`,
  `test_batch1_seed_reproducible[0]`. All drift is inside the classified
  seeded-reproducibility family (rooted in the staged `ttnn.sampling`
  per-core RNG platform bug; repro chain in
  `tests/repro_adapter_sampled_loop.py` et al., stage-08 work log Step 5) —
  the drift itself is further evidence of that sporadic mechanism. Note the
  seeded failures include batch-1-request tests on the B=32 server (the
  sampler always runs 32 tile rows; padding rows draw too), so this is not
  "multi-row-request-only". The penalty margin pair
  (`test_different_presence_penalties`, `test_presence_penalty_mixed_batch`)
  and `test_allowed_token_ids` (tokenizer artifact; mask proven enforced)
  match stage 08 exactly. No new failure modes.
  Correctness/logprobs/isolation/structured-output/variety all pass.
- qualitative: runner raw completions collected
  (`readiness_vllm/vllm_qualitative_outputs.json`); chat-format qualitative
  (`doc/optimized_vllm/qualitative/`): **greedy byte-identical on all 6
  prompts to the stage-08 control** (which was itself byte-identical to the
  datatype-sweep standalone TT control) — zero regression through this
  stage's serving path; sampled (0.7/0.9) coherent and on-topic.
- `check_degenerate_output --scope vllm`: **clean**
  (`doc/optimized_vllm/degenerate_check.log`).
- direct checks (`readiness_vllm/vllm_direct_checks.json`, fresh this
  stage through the async-resolved default path): non-aligned token-id
  prompt lengths **33/333/1000/2049** (not divisible by tile 32 / block 64
  / k_chunk 512 / prefill chunk 16384) all serve and are greedy run-to-run
  deterministic; 8-way concurrent greedy burst deterministic and
  request-matched. (`readiness_vllm/vllm_direct_checks_async.json` is the
  stage-08 artifact, unchanged/committed — kept for history, not cited as
  this stage's evidence.)

## Step 7 — primary single-user AFTER (Cycles A, A2 — B=1 default mode)

Held `--stages serve` open (`--max-num-seqs 1`, **no scheduling flag —
identical default launch to the BEFORE primary server**; log confirms
"Asynchronous scheduling is enabled", i.e. the async-resolved default both
runs share) and attached the benchmark stage twice (first visit warms the
length-128 prefill trace; warmed run kept). Two independent cycles (A's
files were later overwritten by the Step-10 control cycles, so A2 provides
the final artifacts; both recorded):

- Cycle A: first visit TTFT 650.2 ms; warmed TTFT 109.83 ms, TPOT
  15.414 ms, ITL p50/p99 15.389/15.630 ms, 61.91 tok/s, 64.88 t/s/u.
- Cycle A2 (final artifacts `readiness_vllm/vllm_result.json` +
  `vllm_benchmark.json`): first visit TTFT 650.0 ms
  (`candidates/bench_b1_default_firstvisit_run2_*.json`); warmed **TTFT
  p50/p99 109.42/109.42 ms; TPOT mean/p99 15.410/15.410 ms; ITL p50/p99
  15.390/15.791 ms; aggregate 61.93 tok/s; decode 64.89 t/s/u.**

Adapter overhead evidence in the same runs (`server.log`,
NEMOTRON_VLLM_TIMING): per steady step prep 0.06–0.09 ms + submit 0.01 ms +
read+wait 0.02 ms, `sync_steps` 2/192 (request boundaries only) — ~0.1 ms
total host cost per 15.41 ms device step; no host token/position/
page-table/seed writes on steady steps. `server.log` also carries the
policy line `precision config: c00_baseline_bfp4lofi`.

## Step 8 — before/after and full-model comparison

| metric (workload) | BEFORE (stage 08) | AFTER (this stage, final) | Δ |
|---|---|---|---|
| TTFT p50, ms (128/128/1 conc-1, B=1 default mode, warmed) | 109.25 | 109.42 | +0.2% |
| TPOT mean, ms (same) | 15.418 | 15.410 | -0.05% |
| ITL p50/p99, ms (same) | 15.401/15.830 | 15.390/15.791 | ≈0 |
| aggregate output tok/s (same) | 61.90 | 61.93 | ≈0 |
| decode t/s/u = 1000/mean TPOT (same) | 64.86 | 64.89 | ≈0 |
| CI burst aggregate tok/s (100/100/32, B=32 async) | 309.77 | 304.65 | -1.7% (variance; D=303.1, D2=304.7) |
| CI burst TPOT mean/p99, ms (same) | 54.50/86.49 | 54.82/87.96 | +0.6% |
| CI burst TTFT p50, ms (same) | 5083 | 5231 | +2.9% (burst admission) |

Both rows compare identical launches (same runner flags, same resolved
engine mode, same TT config, mesh, workload shape, greedy temperature 0).

Full-model comparison: optimized full-model traced token-out decode
(datatype-sweep post-selection, same p128/g128 workload) = 15.40 ms/tok =
64.95 t/s/u; TTFT 109.0 ms. Serving AFTER = 15.410 ms / 64.89 t/s/u,
TTFT 109.42 ms → **vLLM decode is 0.07% off the standalone traced bound**
(TTFT +0.4%): serving-path overhead is fully overlapped, nothing avoidable
remains. No optimization change was kept because every measured candidate
(engine mode at B=1 and B=32) and analyzed candidate (C2/C3/C5/C6/C7) has
no headroom over the default path, which already sits at the device bound
inherited from the optimized full-model stage.

## Step 9 — cleanup, hardware discipline

- One `tt-smi -r` bounded reset between every server cycle (per
  $tt-device-usage and this board's known eth-core wedge on non-graceful
  fabric process death). All shutdowns were graceful (runner SIGTERM path,
  "Terminated cleanly"); process audit after each cycle: no leftover
  `EngineCore`/`api_server`/`vllm bench`/`run_vllm_server` processes.
  Final state: `tt-smi -ls --local` all 4 p300c chips visible.
- No Tracy, `tt-perf-report`, `TT_METAL_DEVICE_PROFILER`, live-server
  device profiler, serving-adapter profiler, or `ttnn.ReadDeviceProfiler`
  collection anywhere in this stage (intentional per skill — the
  `perf_summary.json` device-time field is null with the reason named).
- Note: `readiness_vllm/server.log` and `sampling_tests.log` are
  overwritten per launch by the shared runner; the stage-08 sampling log is
  preserved at `doc/optimized_vllm/before/sampling_tests.log`. Control-run
  server logs are preserved under `candidates/server_*.log.txt`.

## Step 10 — stage review round 1 (more-work-needed) and remediation

Independent stage-review subagent verdict: **more-work-needed** — P1: the
"sync engine" regime claim contradicted by `server.log` ("Asynchronous
scheduling is enabled" on the flag-less primary server), making the
original C1 an A/A and the inherited stage-08 sync/async deltas
unexplained; P2: "byte-for-byte identical" sampling-failure-set claim
false at test-ID level. Plus concerns: B=32 TPOT spread framing,
`vllm_direct_checks_async.json` staleness labeling, a mis-attributed
"sync 40.2 (this stage)" number, and a hard-check gap (resolved engine
mode not recorded in artifacts).

Remediation (all done):

1. **Engine-mode resolution established from code + offline preflight**
   (no device): `vllm/vllm/config/vllm.py` resolves
   `async_scheduling=None → True` for this model (no speculative config,
   supported executor, `mamba_cache_mode=none`); the TT plugin
   (`platform.py`) disables it only when the model lacks
   `supports_async_decode` (ours declares True). `EngineArgs.
   create_engine_config` preflight: **None→True, True→True, False→False.**
   So the BEFORE and AFTER primaries (both flag-less launches of the same
   checkout) ran the same async-resolved regime — the headline
   before/after comparison is valid; only the "sync" label was wrong.
   All docs relabeled "default engine mode (async scheduling resolved ON)".
2. **Genuine sync controls run** (`--no-async-scheduling`, log-verified
   "Asynchronous scheduling is disabled"):
   - Cycle E, B=1 primary, warmed
     (`candidates/bench_b1_forced_sync_warmed_*.json`,
     `candidates/server_b1_forced_sync.log.txt`): TTFT 109.61 ms, **TPOT
     15.851 ms = 63.09 t/s/u** → the async-resolved default (15.410) is
     **2.9% faster**; C1 verdict rewritten: default kept, with a real A/B.
   - Cycle F, B=32 + CI burst
     (`candidates/bench_b32_forced_sync_ci_burst_*.json`,
     `candidates/server_b32_forced_sync.log.txt`): **298.70 tok/s, TPOT
     55.57 ms, TTFT p50 5369.9 ms** ≈ the async-mode 303.1–309.8 tok/s
     band. **The stage-08 "sync 230.8 tok/s / TTFT 8604 ms" burst does NOT
     reproduce with async genuinely off** → the stage-08 +34% delta was
     not a scheduling-flag effect; that historical run is unattributable
     (its server log was overwritten; plausibly a different mid-stage-08
     working-tree state). Erratum appended to stage-08's work log; this
     stage's docs no longer cite 230.8-vs-309.8 as a flag effect.
   - Cycle F also gave a B=32 forced-sync single-user control
     (`candidates/bench_b32_forced_sync_primary_*.json`): TPOT 45.94 ms.
     B=32 single-user TPOT across runs/modes: 40.2 (stage-08 "sync"),
     43.58/43.74 (this stage, async), 45.94 (this stage, forced sync),
     51.4 (stage-08 "async") → a ~40–52 ms variance band independent of
     engine mode (MoE expert-union + routing over 32 rows); previous
     mode-attribution of this spread is dropped.
3. **Final default-path artifacts re-measured** after the control cycles
   overwrote them (Cycles D2 + A2, Steps 5/7): AFTER primary TTFT
   109.42 / TPOT 15.410 / 64.89 t/s/u; AFTER burst 304.65 tok/s —
   reproducing Cycles A/D within 0.5%.
4. **P2 fixed**: sampling claim corrected to family-identical with the
   exact 2+2 parameterization drift listed (Step 6), citing stage-08's own
   flaky-membership note as the control; `perf_summary.json` limitation
   rephrased (seeded nondeterminism affects seeded sampled requests on
   this server config generally — the 32-row sampler draws on padding rows
   too — not only multi-row-request batches).
5. **Concerns fixed**: B=32 numbers attributed per-run (table above);
   `vllm_direct_checks_async.json` explicitly labeled a stage-08 artifact
   (Step 6); resolved engine mode now recorded in `perf_summary.json`
   (`resolved_async_scheduling` fields) and in every table caption.

## Step 11 — stage review round 2: clean-pass

Same independent reviewer re-reviewed after remediation: **clean-pass, no
required work.** The reviewer independently re-derived every remediation
claim: engine-mode regime proven from the preserved server logs (A2
flag-less → async enabled; both forced-sync controls → disabled, same
precision/mesh/TT-config/max_model_len), C1 accepted as a genuine A/B
(forced-sync 15.851 ms sits ~15 cluster-widths outside the six-run default
cluster 15.405–15.430 with a coherent uniform ITL shift), the stage-08
+34% burst attribution confirmed refuted-by-control, the sampling drift
list matched byte-for-byte, final A2/D2 artifacts verified fresh and
reproducing A/D within 0.5%, and no implementation changes in either repo.

Reviewer hard-check gap addressed post-review: the offline engine-mode
resolution preflight is now archived
(`doc/optimized_vllm/preflight_async_resolution.log`: None→True,
True→True, False→False). Remaining recorded residuals (non-blocking, per
reviewer): D2's regime is command+rule-inferred (its server log was
overwritten by the shared runner; a runner option to archive per-cycle
server logs would close this class of gap); the forced-sync B=1 delta is
a single warmed run — re-measure rather than cite 15.851 as a precise
constant; the historical stage-08 230.8 tok/s run and 2.2 ms submit
reading remain unexplained but are quarantined by the erratum.

## Checkpoint commits

- tt-metal branch `agentic-research/hous/multigoal-claude` (local only,
  never pushed): **eb9afc661877e2bd12c74392e73216710dda8d6d**
  (optimized-vllm stage: docs, perf_summary, before/after + control
  artifacts, erratum; no implementation changes) + the follow-up
  SHA-record commit.
- vllm checkout: unchanged this stage (still
  `8aebd49515449643f3c6199e4e8f9cd2de662090`, dev @ bf98d556b + stage-08
  local commit; worktree clean).
