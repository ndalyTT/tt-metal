# Optimized full model — work log

Stage 06 of the autoport pipeline for
nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 on the QuietBox2
Blackhole 1x4 ring (TP=4, FABRIC_1D_RING). Starts from the stage-05
completed full model (doc/full_model/, checkpoint 4d691f9d081 +
828d00cee12) and optimizes the complete model/generator path. No vLLM
work here.

Skills: $multichip, $optimize, $tt-device-usage (+$tt-enable-tracing,
$qualitative-check, $stage-review, $autofix as referenced).

## Inherited baseline (stage-05 final, delivered code)

- TTFT 147.6 ms (prompt 128, warmed); token-out decode 15.39 ms/tok =
  64.97 t/s/u (128-replay traced window); TF decode 15.82 ms/tok
  (doc/full_model/bench_final_default.log).
- Layer-stack lower bound from stage-04 optimized multichip layer
  latencies (traced per-layer e2e): 6x106 + 23x298 + 23x348 us =
  15.49 ms/tok. Device-time-only bound: 6x92 + 23x182 + 23x343 =
  12.63 ms/tok + 0.42 ms measured terminal device work.
- Gates: TF + prefill top1 95 / top5 100 / top100 100 (AIME24 chat
  template reference, sha256 b5517a22…).
- Named leftovers assigned to this stage (doc/full_model/README known
  issues): (3) long-prompt prefill throughput — moe_seq_chunk=32 slice
  storm makes >100K-token eager prefill impractically slow (163,840 of
  1,048,001 tokens in 3.9 h, ~23 min/16K chunk at depth; ~35 s/chunk at
  depth 0 per pytest_long 33K run); TopK 124 us sampler op (vLLM-stage
  candidate); mamba decode launch-bound ~116 us/layer dispatch gap
  (stage-04 known issue #4, decoder-stack property).

## Plan

1. Baseline re-measurement on delivered code (bench_before.log).
2. MoE prefill moe_seq_chunk sweep (single MoE layer, S=2048 + S=16384),
   PCC + wall time; large-T retune per the stage-05 pointer.
3. Chunk-depth probe: identify the superlinear-with-depth prefill term
   (suspects: per-chunk program compiles from int chunk_start_idx
   offsets; SDPA over growing KV is expected linear-in-depth device work).
4. TTFT decomposition at prompt 128 (embed / layers / terminal / sampler;
   host-dispatch vs device time) and targeted fixes.
5. Decode: confirm token-out vs layer-stack bound on this stage's run;
   attack any avoidable full-model-only gap.
6. Refresh gates (prefill check, TF, autoregressive, qualitative,
   degenerate), watcher + fallback audits, tt-perf-report for the
   full-model path, perf_summary.json, context contract, README.
7. $stage-review to clean-pass; local commit; SHAs recorded here.

## Step 1 — health check + baseline (before) measurement

- `tt-smi -ls --local`: all 4 Blackhole p300c chips visible, healthy.
- Repo clean at 828d00cee12 (branch agentic-research/hous/multigoal-claude).
- Baseline run: `python tests/bench_full_model.py` (defaults = delivered
  stage-05 configuration) -> doc/optimized_full_model/bench_before.log.
- Result (matches stage-05 bench_final_default.log within noise): BUILD_S
  185; **TTFT 147.9 ms** (prompt 128); **token-out 15.39 ms/tok = 64.96
  t/s/u** (128-replay window, counters all-zero steady state, 1 final
  token readback); with per-step readback 15.42; TF 15.75 ms/tok.

## Step 2 — where the time actually is (before optimizing)

Analysis of stage-04 tracy artifacts
(doc/optimized_multichip_decoder/tracy/moe/prefill_perf_report.txt):

- MoE prefill is **device-bound on the sparse matmuls**, not on the
  moe_seq_chunk=32 host loop, at S=2048: each 32-token group costs ~705 us
  (up, 15 cores) + ~575 us (down, 88 cores) on device; 64 groups ~= 82 ms
  of the measured 89.6 ms.
- Root inefficiency: tile-granularity sparsity. A 32-token group's expert
  union at top_k=8 activates ~90-115 of 128 experts, so the "sparse"
  prefill computes ~86% of dense FLOPs while the up matmul runs on only
  15 of 110 cores (N tiles = 480/32 under TP intermediate sharding —
  stage-04 named limitation "structural 1D-grid limit").
- TTFT structure at prompt 128: MoE ~4 groups x 1.28 ms ~= 5.1 ms/layer
  x 23 layers ~= 118 ms of the 147.9 ms TTFT (to be confirmed by
  probe_ttft_breakdown.py).
- Decode is at the stage-04 layer-stack e2e bound (15.39 vs 15.49 ms);
  the remaining decode gap vs device-time bound (12.63+0.42=13.05) is
  per-layer op-launch latency inside the trace, dominated by mamba
  (~55 ops/step, ~116 us/layer gap — stage-04 known issue #4).

Candidate list (to be measured):

1. moe_seq_chunk retune for large T (named stage-05 handoff item) —
   collapses the eager per-chunk dispatch storm for >100K prompts; not
   expected to change S=2048 device time much (device-bound).
2. Prefill expert-parallel (EP) MoE weights: shard the 128 experts across
   the 4 devices for the *prefill* sparse matmuls (decode keeps the TP
   intermediate sharding + static-nnz contract untouched). Same per-device
   FLOPs, but up N tiles/device go 15 -> 60 (4x the 1D-grid cores) and
   down K tiles 15 -> 60 (bigger legal in0 blocks). Local-expert masking
   via sharded per-device selector constants; partial hidden sums flow
   through the existing per-layer all-reduce. Costs +~4.4 GiB/device
   DRAM for the prefill weight copies (still fits 1M context).
3. Per-chunk-depth cost growth in long prefill (compile storm from int
   chunk_start offsets + linear SDPA growth) — measure before acting.

## Step 3 — TTFT decomposition (probe_ttft_breakdown.py, prompt 128, warmed)

`probe_ttft_before.log` (max_seq_len=262144 build; iters=3, best-of):

- DISPATCH view (no syncs; enqueue-return attribution): total 143.4 ms —
  embed 0.2 / attention 2.3 / **mamba 79.6** / moe 56.5 / terminal 5.9.
- SYNC view (per-section sync; device+dispatch upper bound): total 198.8 —
  embed 0.5 / attention 3.2 / mamba 86.1 / **moe 107.7** / terminal 1.9.

Conclusions: TTFT is (a) host-dispatch-bound in the mamba prefill op storm
(~3.5 ms/layer of pure enqueue at S=128 — the chunked-scan issues ~100+
small ops/layer) and (b) device-bound in MoE (~4.7 ms/layer — the 15-core
sparse up + tile-union near-dense compute). Attention and the terminal
path are immaterial at prompt 128.

Planned fixes: EP-prefill MoE weights (device time) + traced single-chunk
prefill in the generator (removes the eager dispatch storm for warmed
prompt lengths; arbitrary lengths keep the eager path on first visit —
capture on second visit of a length, LRU-capped; extends the stage-05
trace-dirty machinery so novel-shape compiles release prefill traces too,
respecting the platform wedge bug repro_trace_prefill_hang.py).

## Step 4 — MoE prefill: EP (expert-parallel prefill weights) + moe_seq_chunk sweep

Implemented `moe_ep_prefill` in tt/multichip_decoder.py (_MoEMixerTP):
EP up/down prefill weight copies (experts sharded across devices, full
1920 padded intermediate), sharded-identity router-column selector,
local-expert sentinel (>=1 active expert/device/group; zero combine
weight -> exact zero contribution), EP combine consts (E_local=32), and
an `_experts` override that dispatches prefill to the EP path while
decode keeps the inherited TP static-nnz path bit-for-bit.

Sweep (tests/bench_multichip.py --kind moe, synthetic weights, S=333
correctness PCC vs CPU fp32 reference + warmed S=2048 prefill + traced
decode): TP vs EP x moe_seq_chunk {32, 256, 2048} -> moe_sweep.log:

| config | S=2048 prefill | prefill PCC (S=333) | traced decode |
|---|---|---|---|
| TP c32 (stage-04 default) | 89.5 ms | 0.99951 PASS | 349 us |
| **EP c32** | **48.4 ms (1.85x)** | 0.99950 PASS | 349 us |
| TP c256 | 93.4 ms | 0.99950 PASS | 348 us |
| EP c256 | 52.5 ms | 0.99950 PASS | 348 us |
| TP c2048 | 92.5 ms | 0.99950 PASS | 349 us |
| EP c2048 | 51.9 ms | 0.99950 PASS | 349 us |

Conclusions: EP wins 1.85x on MoE prefill at identical PCC; decode rows
identical everywhere (TP decode path untouched, as designed). Raising
moe_seq_chunk does NOT help at S=2048 — the single-layer path is
device-bound and the G>1 dense combine slightly loses to the per-32-group
combine-matmul loop — so **moe_seq_chunk stays 32** and the stage-05
"retune moe_seq_chunk" hypothesis is answered by measurement: the long-
prompt limiter needs the depth probe (step 6), not a chunk retune.
S=333 correctness covers the chunk loop + tail (c32/c256) and the G>1
single-call path (c2048) for both shardings, plus the EP sentinel.

EP geometry sweep (moe_ep_geo.log, S=2048 warmed prefill, policy-locked
BFP4/LoFi, sweeping only the block geometry): down in0_block_w 12/15/20/
30/60 -> 48.4 / 49.2 / 49.3 / 49.8 / 58.7 ms; up in0_block_w 42/28/21 ->
48.4 / 58.4 / 59.2 ms. **Selected: up (0,42), down (0,12)** (the
MultichipPolicy moe_ep_up/moe_ep_down defaults). K-tile counts: up 84
(2688), down 60 (1920). For the down row every larger legal divisor was
measured and lost. For the up row the values below 42 lose monotonically;
the one larger legal divisor, **ibw=84, was deliberately NOT measured**:
stage-03 recorded that `moe_up_pf=(0,84)` on this same dynamic-nnz
prefill sparse path (`nnz=None`, as `_experts_ep` uses) produced inf on
device 1 and poisoned the board across process restarts until a
`tt-smi -r` (doc/multichip_decoder/work_log.md step 8), and the policy
was pinned away from it. Whether that incident is specific to the TP
15-N-tile geometry is unknown; re-measuring ibw=84 under the EP 60-tile
grid is deliberately deferred (board-poisoning risk; only attempt with
reset recovery staged). This is a recorded op-contract/reliability
exclusion, not a measured rejection. (Corrected per stage-review round 1:
the original sentence here over-claimed "larger legal divisors measured
slower" for the up row.)

## Step 6 — long-prefill depth probe: the "1 day for 1M" claim does not reproduce

probe_prefill_depth.py --ep 0 --chunks 4 (TP policy, per-layer-kind sync
attribution, 65,857-token prompt, max_seq_len=262144 build) ->
probe_depth_tp_before.log:

    CHUNK 0..3 (16384 tokens each): 13.8 / 13.7 / 13.4 / 13.5 s
      per chunk = moe 11.1-11.6 s + mamba 1.8 s + attention 0.3-0.7 s
    tail CHUNK 4 (321 tokens): 4.1 s

Per-chunk cost is FLAT with depth (attention grows linearly as expected,
~0.1 s/16K-chunk per 16K depth; everything else constant). This is ~100x
faster than the stage-05 1M attempt's ~23 min/chunk average over the SAME
depth range (163,840 tokens in 3.9 h). The stage-05 extrapolation ("~1 day
for 1M, impractical") is therefore not reproducible on a clean host; that
run coincided with the documented log-tampering anomaly (an unattributed
process active on the host), and its throughput must be treated as
contaminated. The EP depth probe below re-measures the exact 163,840-token
range the 1M attempt covered.

probe_prefill_depth.py --ep 1 --chunks 10 (EP defaults, same build) ->
probe_depth_ep_after.log: **163,840 tokens + 321 tail in 90.2 s wall**
(vs 3.9 h in the stage-05 attempt over the same range — 156x). Per 16K
chunk: 8.2-9.6 s = moe 6.2 s (flat; was 11.1-11.6 TP) + mamba 1.8 s
(flat) + attention 0.1 -> 1.6 s (linear in depth, the expected chunked-
SDPA growth ~0.0102 s per 1K tokens of depth per chunk). Extrapolated
full-1M prefill: 64 x ~8.1 s flat + sum of the attention ramp
(~343 s) ~= **~14.4 min**, entirely practical — the context contract's
practical_limits note is rewritten from this measurement.

## Step 7 — full-model before/after (bench_after.log)

Same delivered-default harness as bench_before: **TTFT 147.9 -> 108.6 ms
(1.36x)**; token-out decode unchanged at 15.39 ms/tok = 64.96 t/s/u
(byte-identical decode path; greedy token sequences identical
before/after); TF 15.75 ms/tok; steady-state counters all zero (1 final
token readback). BUILD_S 198 (13 s of EP cache loads added).
COUNTERS_TF shows prefill_trace_replays=1 — the traced prefill path is
the measured TTFT path. Eager-path decomposition after EP
(probe_ttft_after.log): moe SYNC 107.7 -> 69.5 ms; mamba unchanged
(80 ms enqueue storm — bypassed by the prefill trace in the real path).

Remaining TTFT structure (traced): ~60 ms MoE device (4 near-dense
32-token expert-union groups/layer floor) + ~40 ms mamba device+launch +
~6 ms attention/terminal. Named limitations, decoder-stack scope: the
sparse down matmul's out_block=(1,1) pin (op corruption bug) and the
mamba small-op count.

## Step 8 — correctness suites + gates on the optimized path

- pytest trace suite: **11 passed** (pytest_trace.log) — two-step replay,
  on-device token feedback + position advance, page-table
  unchanged/changed, greedy<->sampled switching, repeated-greedy
  determinism, non-aligned prompt lengths 37/333/511 through the public
  path (now exercising the traced-prefill first-visit-eager /
  second-visit-capture machinery), no-host-fallback audits. The first
  runs of BOTH suites (trace and batch) exited 1 (validate_progress.log,
  19:32/19:37). The trace-suite failure was inspected before the rerun:
  a 300 s pytest fixture timeout during cold EP weight-cache generation
  (46 new BFP4 cache files, generated once per fingerprint). The batch
  suite's failing log was overwritten by the warm rerun, so its
  signature was not preserved; the same cause is inferred (same cold
  cache state, same module-fixture build, failed in the same ~5-minute
  window), not evidenced. Both warm reruns pass in full (11 + 4).
- pytest batch suite: **4 passed** (pytest_batch.log) — equal-length
  batched prefill == sequential, mixed-length slot invariance, batched
  decode determinism, batch-32 smoke.
- Teacher-forcing gate: top1 94 / top5 100 / top100 100 (bar: top5>=98,
  top100=100) — teacher_forcing.log. Prefill gate: top1 96 / top5 100 /
  top100 100 — prefill_check.log. Stage-05 was 95/95; the +-1 top-1
  movement is single greedy flips from the EP partial-sum order (both
  gates well above bars; same reference, sha256 b5517a22…).
- Autoregressive rerun: coherent, degenerate check exit 0 no findings
  (autoregressive_run.log, degenerate_check.json; the first invocation
  used the dequant path as --hf-model and exited 2 on directory
  resolution — rerun with the canonical model id).
- Qualitative suite rerun on the optimized path with a FRESH HF bf16
  control regenerated this stage (qualitative/, verdict pass, 10-38-token
  shared greedy prefixes, no repetition/echo/wrong-language).
- Pre-existing benign "Mismatch between computed MemoryConfig" warnings:
  identical count (184) in stage-05 and stage-06 autoregressive logs —
  not introduced by this stage.

## Step 9 — evidence collections + contract update

- Long suite (LONG_DOC_DIR -> this stage): **3 passed** on the EP 1M
  build (pytest_long.log) — 1M capacity + DRAM measurement, 33,001-token
  non-aligned public-path prefill, decode at positions 1,048,570+.
  dram_usage_1m.json: allocated 11.81e9 B/device (EP delta +4.336e9 vs
  stage-05 7.47e9), free 18.08e9 -> 1M fits with ~2.5x headroom.
- Sampler bench rerun on this mesh (sampler_bench.log): split greedy
  topk32 **236.9 us/step, exact**; topk16 265.4 (slower); force-argmax
  830.9 = 3.5x slower -> split-topk32 kept (semantically greedy k=1/p=0/
  temp=1 through the same sampler).
- tracy terminal path (tracy/): 499.9 us/step standalone traced (matches
  stage-05 507.9); rows: LM head 179 us BFP4/LoFi, TopK 124 us, sampling
  25 us, manual_seed 18 us — sampler ops ~1.4% of token-out decode, no
  ArgMax/full-vocab-gather/generic-TopK dominance.
- tracy EP MoE prefill (tracy/moe/): up sparse 32x2688x1920 **357 us on
  60 cores** (was 705 us on 15), down 32x1920x2816 **342 us on 88 cores**
  (was 575), both rows `LoFi ... x BFP4` — selected policy verified in
  the measured rows (OPT-013). First collection attempt failed on a
  script REPO_ROOT bug (ran from /tmp; "mkdir models: Permission
  denied") — fixed and rerun.
- Watcher (separate runs from profiling): terminal traced bench clean;
  full 52-layer traced generate() incl. traced prefill + TF clean
  (watcher/full_gen_watcher.log; TT_METAL_WATCHER=120 — the stage-04/05
  precedent interval, giving ~2 dump points over the ~2-minute
  full-generate run rather than the skill's continuous =10 cadence —
  with TT_METAL_WATCHER_DISABLE_ETH=1 per the stage-04 ACTIVE_ETH
  kernel-config-buffer limitation).
- context_contract.json updated: stage field, measured EP capacity at 1M
  (+4.04 GiB/device; batch-32 derived uniform context ~460K -> ~378K
  tokens/user with the moe_ep_prefill=False escape hatch named),
  practical_limits rewritten from the depth-probe measurements.
- Qualitative verdict written (qualitative/qualitative_verdict.json,
  fresh HF control regenerated this stage on CPU).
- degenerate_check.json regenerated (exit 0, no findings). Note on the
  exit-2 first invocation: `check_degenerate_output.py --hf-model` is
  used only to RESOLVE the autoport directory name, so it needs the
  canonical id (nvidia/NVIDIA-...); the dequant path
  (/home/ttuser/nemo35lightning/hf_dequant_bf16) remains the correct
  *control checkpoint* recorded in autoregressive_meta.json — the two
  are different parameters, and the final artifacts are consistent.

## Step 10 — stage-review round 1 remediation

Round-1 verdict: more-work-needed (1x P2 reporting defect + concerns).
All findings addressed:

1. P2 (up-ibw sweep over-claim): work_log step 4 + README corrected — up
   in0_block_w=84 was an explicit reliability EXCLUSION (stage-03 inf +
   board-poisoning incident on the same dynamic-nnz prefill sparse path,
   doc/multichip_decoder/work_log.md step 8), not a measured rejection;
   whether it is TP-geometry-specific is unknown and re-measuring is
   deliberately deferred.
2. README autoregressive wording softened to the measured truth (1-token
   shared greedy prefix, 4/128 positional agreement; stage-05 control
   5/128; both coherent).
3. Batch-suite first-run failure disclosed honestly (signature inferred,
   not preserved — see step 8).
4. Degenerate-check rerun note clarified (--hf-model resolves the
   autoport dir; the dequant path stays the control checkpoint).
5. Watcher-interval note added (=120 precedent vs the skill's =10).
6. Hard-check gap closed in code: `_note_prefill_shape` now uses a
   dedicated "ptrace" mode key for the persistent-input traced prefill
   path, so its first visit marks traces dirty even when the host-token
   eager path already compiled that length (removes the reviewer's
   host_sampling-first-then-traced wedge-hazard ordering).
7. Hard-check gap closed in tests: new
   `test_traced_prefill_equivalence_and_usage` asserts
   prefill_trace_replays == 0/0/1 over three visits of a novel length and
   token-identical outputs across eager, captured, and replayed prefill.
   Trace suite rerun on device: **12 passed** in 205 s (pytest_trace.log; replaces the 11-test log).

**Round-2 verdict: clean-pass** (same reviewer agent, round-2 report in
this stage's session transcript). Required work: none. Administrative
note (README pytest count 11 -> 12) fixed before the checkpoint commit.
Residual risks recorded by the reviewer match the stage's own
known-issues list (unmeasured EP up ibw=84 reliability exclusion,
inferred batch-suite first-failure cause, contamination attribution as
hypothesis, <=2048 traced-prefill coverage).

## Checkpoint

- repo: tt-metal, branch agentic-research/hous/multigoal-claude (local
  only, never pushed)
- stage commit: 716108e21d1 (optimized-full-model stage: EP prefill MoE
  + traced single-chunk prefill, tests, doc/optimized_full_model
  evidence, context_contract recompute; pre-commit hooks reformatted the
  staged Python/JSON, AST-preserving — black ran after the on-device
  test rerun, consistent with the stage-05 precedent).
- SHA-record commit: appended to this file in the follow-up bookkeeping
  commit.

## Step 5 — traced single-chunk prefill in the generator

Implemented in tt/generator.py + tt/model.py (`ttnn_prefill_forward`):
per-prompt-length prefill+first-token-sampling traces over persistent
token/page-table-row inputs, sampler writes `tt_out_tok` inside the same
trace. A length runs eagerly on first visit (programs compile while no
live capture is at risk) and is captured on a later visit — preserving
the stage-05 platform invariant "every live capture postdates every first
program compile" (repro_trace_prefill_hang.py). Novel-shape compiles
release ALL traces (decode + sampler + prefill) via the extended
`_refresh_traces_if_dirty`. LRU cap 4 traces; lengths > 2048 stay eager
(device-bound regime; trace-region budget). Eager fallback preserved for
host_sampling / multi-chunk / low-level `prefill_forward` callers, so
arbitrary non-aligned prompt lengths keep working through the public path.
