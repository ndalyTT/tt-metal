# Datatype sweep — work log

Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
Stage 07 (datatype-sweep), started 2026-08-16.
Hardware: QuietBox2 Blackhole, 2x p300c = 4 chips, MeshShape(1,4) physical
Ethernet ring, FABRIC_1D_RING. Branch: agentic-research/hous/multigoal-claude.

Acceptance bar (skill default; no user override): top-1 >= 90%, top-5 >= 98%,
top-100 at the existing readiness expectation (100%). Ranking metric:
trace-verified teacher-forcing decode t/s/u from the shared readiness runner
(run_teacher_forcing always passes enable_trace=True and requires the explicit
kwarg). Tie-break within measurement noise: simpler/safer config (baseline
default), then TTFT, then accuracy margin, then memory capacity.

## Step 0 — device health + orientation (2026-08-16 ~21:05)

- `timeout 60 tt-smi -ls --local`: all 4 Blackhole p300c chips visible.
- Mesh smoke (open/close MeshShape(1,4), trace_region_size=0): MESH_SMOKE_OK.
- Readiness reference `readiness_aime24_chat.refpt` inspected: format
  readiness_v1, k=100, 1 entry, prompt_tokens (1,166), generated_tokens
  (1,100) -> already the required AIME24 chat-template reference with 100
  generated tokens (generated in stage 05 from the bf16 dequant export via
  the HF chat template). No regeneration needed.
- Stage-06 baseline to refresh: TF gate top1 94/top5 100/top100 100,
  TF decode 56.32 t/s/u (teacher_forcing.log), prefill gate 96/100/100,
  warmed TTFT 108.6 ms, token-out 15.39 ms/tok = 64.96 t/s/u (bench_after.log).
- Active dtype policy (code defaults, stages 02-06 evidence):
  attn/mamba/moe-expert/moe-shared/LM-head weights BFP4+LoFi; KV cache BFP8;
  CCL all-reduce payload BFP8 (decode+prefill); MoE sparse intermediates BFP8;
  residual/activations BF16 (width-sharded L1 decode residual); router gate
  BF16 weights + HiFi4/fp32acc; logits BF16; split sampling (Sampling1D)
  over BF16 vocab-sharded logits; embedding BF16.

## Plan

1. Implement `tt/precision.py`: JSON precision-config loader that constructs
   MultichipPolicy + FullModelPolicy (+ residual dtype, layer exceptions) and
   becomes the DEFAULT construction path of NemotronLightningModel when no
   explicit policy is passed (env override NEMOTRON_PRECISION_CONFIG for sweep
   candidates; NEMOTRON_PRECISION_BASELINE=1 escape hatch to code defaults).
   Plumb the two hard-coded terminal-path knobs into policy fields so the
   selected config is fully constructible: lm_head fidelity (was hard-coded
   LoFi) and logits dtype (was hard-coded BF16).
2. Propagation check (reduced 3-layer build with a deviant config: assert every
   JSON field lands in live tensor dtypes / compute-kernel fidelities).
3. Refresh baseline through the canonical runners (TF + prefill + bench).
4. Smoke dtype-changers on a reduced model (kv_bfp4, moe_act_bfp4, w_bfp8,
   ccl_bf16, kv_bf16), then full-model sweep of the candidate matrix.
5. Pareto charts, selection, selected_precision_config.json as consumed
   default, post-selection token-out bench, qualitative suite, context
   contract re-check, README, stage review, commit.

## Step 1 — precision-config plumbing + propagation proof (21:10-21:25)

Code (tt/precision.py new; tt/model.py, tests/bench_full_model.py edited):

- `tt/precision.py`: JSON schema `nemotron_lightning_precision_v1` ->
  (MultichipPolicy, FullModelPolicy, extras). Loader raises on ANY key or
  value the runtime cannot construct (no silently-ignored fields possible).
  Resolution: NEMOTRON_PRECISION_BASELINE=1 -> code defaults;
  NEMOTRON_PRECISION_CONFIG=<path> -> candidate; else
  doc/datatype_sweep/selected_precision_config.json when present; else code
  defaults. NemotronLightningModel consumes it whenever the caller passes no
  explicit policy/full_policy -> readiness runners, bench harness, and any
  build_generator caller (vLLM stage) consume the selected config by default.
- Per-layer `layer_exceptions` are real: model builds each MultichipDecoder
  with dataclasses.replace()-derived per-layer policies.
- Two previously hard-coded terminal knobs promoted to consumed policy
  fields: FullModelPolicy.lm_head_lofi (was hard-coded LoFi at 3 matmul
  sites) and FullModelPolicy.logits_dtype (was hard-coded BF16; the
  Sampling1D sampler reads this tensor, so it is the sampling input dtype).
- bench_full_model.py now uses the resolved precision config unless explicit
  LM-head flags are passed (old A/B behavior preserved).

Propagation check (tests/check_precision_propagation.py, 4 real layers
mamba0/moe1/moe3/attn5, probe config deviating from the code default in
every consumed field, incl. a layer-1 moe_expert exception):
PROPAGATION_OK — all live-object assertions passed
(doc/datatype_sweep/propagation_check.log): weight tensor dtypes BFP8
(exception layer BFP4 incl. its EP prefill copy), router fp32, LM head BFP8
+ HiFi2 ck, KV BF16, attention decode-AR persistent buffer BF16 while MoE
AR buffer stays pinned BFP8, moe_act BFP4, max_top_k 16, and a REAL 37-token
(non-aligned) prefill produced BFLOAT8_B logits on device with finite values
— proving logits.dtype and the prefill path run under the deviant policy.

## Step 2 — reduced-model smokes (dtype-semantics gate before full runs)

Smokes (3-layer mamba0/moe1/attn5 generator, 71-token non-aligned prefill +
8 traced greedy decode steps; tests/smoke_precision_config.py; logs+JSON in
doc/datatype_sweep/smoke/): c00 baseline reference, then c01_kv_bfp4 and
c04_moeact_bfp4 compared against it (logit PCC + decode-token agreement).
c02_kv_bf16 (functional-decoder KV dtype), c03_ccl_bf16 (stage-04 measured
per-layer), c05-c08 (BFP8/BFP4 weight+fidelity variants measured per-layer
in stages 02/04/05) are known-constructible dtypes — no semantics smoke
needed before their full-model runs.

### Candidate-matrix exclusions (recorded up front, with reasoning)

- CCL BFP4 payload: NOT in the matrix. Not a matmul weight group (no
  BFP4+LoFi obligation). Exclusion is an asymmetry argument (wording
  corrected post-review — the c03 run later showed the payload axis is not
  free upward: BF16 payload costs ~1% token-out, 15.39 -> 15.54): at BFP8
  the decode AR (~35 us x 52 layers) sits under the launch-bound shadow of
  the 15.39 ms/tok step (stage-04/06 evidence), so halving payload bytes
  again has a capped, near-zero recoverable gain, while adding BFP4
  partial-sum quantization of the residual stream every layer on a platform
  where CCL inf-corruption events have poisoned boards across processes
  (stage-03/04 logs). Excluded by capped-gain + risk; c03 (BF16 CCL)
  provides the full-model yes/no evidence around the BFP8 point.
- Router weights BFP8: skill marks router numerics sensitive and explicitly
  low-priority ("not typically a performance bottleneck"); router gate is
  2688x128 = ~0.02% of decode weight bytes, chain is launch-bound (~80 us
  replicated incl. single-core TopK). No perf headroom -> excluded.
- Embedding <BF16: ttnn.embedding requires a row-major table; BFP8/BFP4 are
  tile-layout block formats — not constructible for the lookup path (loader
  enforces bf16). Also not a matmul.
- Residual/activation dtype <BF16: the width-sharded L1 residual contract,
  sharded RMSNorm and mixer entry paths are constructed for BF16; the
  transfer precision that matters (AR payload) is already swept via the CCL
  axis. A BFP8 residual would be a decoder-stack rearchitecture outside
  datatype-policy scope; recorded as a limitation, loader enforces bf16.
- mamba conv/SSM state dtype: semantic state (fp32 SSM selected in stage 02
  after measured accuracy cliffs); not re-swept — recorded policy.

### Smoke results (21:15-21:35)

- c00 baseline: SMOKE_OK (reference logits saved, smoke/c00_*.json).
- c01_kv_bfp4: SMOKE_OK — prefill last-position logit PCC vs baseline
  1.000000, top1 match; greedy decode tokens diverge after 3/9 steps
  (free-running divergence on a 3-layer stack with a random high-entropy
  prompt — not a semantics failure; full-model TF gate decides). KV BFP4 is
  mechanically fine: paged_fill_cache typecasts the fill to the cache dtype,
  paged_update_cache accepts BF16 updates into the BFP4 cache, SDPA reads it.
- c04_moeact_bfp4: FAILED during decode trace capture —
  `TT_FATAL: Writes are not supported during trace capture` (x4 devices) at
  21:17:34, then the process spun (log frozen, utime climbing). tt-triage
  captured while live (triage/tt-triage-c04.txt + triage-summary-c04.txt):
  dump_running_operations shows kernel .text data mismatches
  (writer_local_topk / topk_local / eltwise_binary_no_bcast ELF vs L1) — the
  known post-capture-abort kernel-corruption family (stage-05
  repro_trace_prefill_hang). Root event: an op in the decode graph takes a
  host write (program-cache miss/binary upload) during capture ONLY when
  moe_act_dtype=bfp4. Marked as a candidate blocker to hand to $autofix
  after the device-serialized sweep completes (activation dtype switch, not
  a BFP4 weight group — no BFP4+LoFi weight obligation attached).
- Recovery: killed pids 2071045/2071046, `tt-smi -r` (all 4 chips back),
  mesh smoke MESH_SMOKE_OK. Infrastructure recovery, not a model result.

## Step 3 — full-model sweep runs (baseline first)

Baseline c00 refresh (21:25-21:50, runs/c00_baseline_bfp4lofi/), run through
the NEW JSON-config construction path (NEMOTRON_PRECISION_CONFIG=c00 json):

- TF gate: top1 94/100, top5 100/100, top100 100/100; trace-verified TF
  decode 56.19 t/s/u (stage-06: 94/100/100 @ 56.32 — reproduced).
- Prefill gate: top1 96/100, top5 100/100, top100 100/100 (= stage-06).
- Bench (warmed, prompt128/gen128): TTFT 108.7 ms, token-out 15.39 ms/tok =
  64.96 t/s/u, TF-style decode 15.81 ms/tok, steady-state counters all zero
  except the single final token readback; BENCH_OK.
- Conclusion: the JSON->policy plumbing reproduces the stage-06 optimized
  model bit-for-comparable (same gates, same perf); baseline refreshed.

Then candidates c01, c02, c03, c07, c08, c05, c06 serially (each: TF gate +
prefill gate + bench; logs in runs/<cid>/). c04 excluded pending $autofix
(trace-capture blocker above); a source-only $autodebug subagent launched in
parallel (device untouched) to diagnose it -> AUTODEBUG_c04.md.

Candidate results as they land (full table in sweep_results.json):

- c01_kv_bfp4: TF 93/100/100 @ 56.18 t/s/u; prefill 96/100/100; TTFT 106.6;
  token-out 15.40 (64.95). PASSES bar; decode within noise of baseline
  (56.19); no speed win -> tie-break keeps the safer BFP8 KV (long-context
  accuracy evidence at 1M exists only for bfp8; selecting bfp4 KV would also
  require 1M re-proof + contract recompute for zero measured gain).
- c02_kv_bf16: TF 95/100/100 @ 55.92 t/s/u; prefill 96/100/100; TTFT 118.0;
  token-out 15.43 (64.80). +1 top1 vs baseline but strictly slower (decode
  and TTFT) — dominated; canonical-safe KV point for the Pareto.

- c03_ccl_bf16: TF 95/100/100 @ 56.25 t/s/u; prefill 95/100/100; TTFT 108.6;
  token-out 15.54 (64.36). TF-decode within noise of baseline but token-out
  clearly slower (+0.15 ms/tok) — the BFP8 CCL payload keeps its win; BF16
  point recorded for the Pareto (the CCL yes/no switch evidence).
- c07_bfp4_hifi2: TF 94/100/100 @ 55.33 t/s/u; prefill 96/100/100; TTFT
  109.2; token-out 15.61. Same accuracy as LoFi, ~1.5% slower — the direct
  BFP4 LoFi-vs-HiFi2 comparison the skill requires; LoFi kept.
- c08_lmhead_bfp8: TF 93/100/100 @ 56.01 t/s/u; prefill 95/100/100; TTFT
  108.9; token-out 15.48. Dominated (slower AND -1 top1 vs baseline) —
  re-establishes the stage-05 BFP4 LM-head selection inside the sweep matrix.

- c05_w_bfp8_hifi2 (canonical accuracy-leaning): TF 94/100/100 @ 54.55
  t/s/u; prefill 96/99/100 (top5 0.99 still >= 0.98 bar); TTFT 126.4;
  token-out 15.95. Same TF top1 as baseline, ~3% slower decode — the
  NVFP4-native checkpoint gains nothing from BFP8 weights; dominated.
- c06_w_bfp8_lofi: TF 95/100/100 @ 54.94; prefill 96/100/100; TTFT 127.1;
  token-out 15.78. The required BFP8 LoFi-vs-HiFi2 comparison on the
  dominant decode groups: LoFi is faster than HiFi2 at BFP8 too (54.94 vs
  54.55 TF; 15.78 vs 15.95 token-out) — do-not-assume-HiFi2 confirmed; still
  slower than the BFP4 baseline.

All 8 evaluated configs PASS the accuracy bar. TF-decode ranking puts c03
(56.25) marginally above c00 (56.19) — 0.1%, within the observed TF noise
(c00 measured 56.19 / 56.32 across two runs in this+prior stage) — while
token-out (the no-host-write regime) clearly favors c00 (15.39 vs 15.54
ms/tok) in agreement with the stage-04 per-layer traced evidence (BFP8 AR
payload: attn 118->111 us). Per the skill's conflict rule, taking a second
TF sample of both c00 and c03 before selecting.

## Step 4 — $autodebug report for the c04 blocker (subagent, source-only)

AUTODEBUG_c04.md (fresh xhigh-effort subagent, no device use, ran during the
sweep). Mechanism found with citations:

- The fatal write is a PROGRAM-BINARY upload for a program compiled during
  the capture pass (`write_shard_to_device`,
  tt_metal/distributed/fd_mesh_command_queue.cpp:665; EnqueueMeshWorkload
  compile()->load_binaries(), distributed.cpp:99-104; binary write in
  mesh_workload.cpp:175). trace id 0 = the model decode trace; the corrupted
  topk kernels in triage are post-crash aftermath, not the capture target
  (hypothesis d refuted). Host-tensor-upload (a) and host-fallback (c)
  refuted by audit; the matmul "computed config" warnings appear identically
  in passing c00 (b refuted as stated).
- Root cause: `moe_act_dtype` LEAKS out of the MoE mixer — the routed-expert
  combine matmul emits dtype=ad (tt/optimized_decoder.py:1574-1581) and
  binary add propagates input-a dtype, so with ad=bfp4 the mixer emits BFP4
  all-reduce partials, violating the documented "MoE emits BFP8 partials
  regardless of CCL policy" contract (tt/multichip_decoder.py:902-906) and
  introducing bfp4-only programs (incl. a new typecast(bfp4->bfp8) at
  multichip_decoder.py:934); one of them JIT-compiles inside capture.
- Verification experiment E1 (to run post-sweep, capture-free): eager decode
  steps printing num_program_cache_entries() growth under c04.
- Smallest fix F1: emit the routed combine at BFP8 when ad==bfp4 (keeps BFP4
  for the sparse up/act/down intermediates; restores the mixer AR contract).

## Step 5 — $autofix loop for c04 (post-sweep, device serialized)

Hypothesis-by-hypothesis record (commands + logs in runs/):

1. H-recompile ("some bfp4 op recompiles per call"): E1 probe
   (tests/probe_c04_cache_growth.py; runs/e1_c00*.log, e1_c04*.log): program
   cache stable across 4 eager decode steps for BOTH configs (c00: 300->300,
   c04: 302->302). REFUTED — eager path compiles once; the extra compile
   happens only inside capture.
2. H-payload-leak ("bfp4 AR payload emission causes the capture write"):
   implemented F1 (routed-combine output floored to BFP8 when
   moe_act_dtype=bfp4, both the decode path in tt/optimized_decoder.py and
   the EP prefill path in tt/multichip_decoder.py + fallback-path typecast).
   Re-ran the c04 smoke (smoke/c04_moeact_bfp4_f1.log): SAME TT_FATAL during
   capture. As the capture-blocker cause: REFUTED. F1 is KEPT anyway as a
   verified-by-inspection contract restoration (the mixer's documented
   ">= BFP8 emitted partials" invariant + persistent AG buffer lookup were
   both silently broken by ad=bfp4); it is a no-op for every evaluated
   config (out_d == ad when ad >= bfp8), so no measured number changes.
3. H-single-site ("one specific matmul's bfp4 output is the trigger"): E2
   bisection (tests/probe_c04_bisect.py monkeypatching sparse_matmul):
   down-forced-bfp8/up-bfp4 (runs/e2_down_bfp8.log) AND
   up-forced-bfp8/down-bfp4 (runs/e2_up_bfp8.log) BOTH hit the TT_FATAL.
   REFUTED — the trigger is generic to bfp4 sparse-matmul outputs.
4. Minimal platform repro (tests/repro_sparse_bfp4_trace_capture.py): ONE
   ttnn.sparse_matmul (1x4 mesh, 1D-mcast config, L1 out, Tile[32,32]) with
   dtype=bfloat4_b — eager x2 (cache 6->6 stable) then begin_trace_capture +
   same call -> `TT_FATAL: Writes are not supported during trace capture`
   (runs/repro_sparse_bfp4_capture.log). Identical call with dtype=bfloat8_b:
   REPRO_PASS, cache 7->7 (runs/repro_sparse_bfp8_control.log). Each bfp4
   fatal wedges the board (kernel .text corruption) — recovered each time
   with tt-smi -r + listing check (4 chips) before the next run.

EXACT TTNN BLOCKER (c04): ttnn.sparse_matmul with a BFLOAT4_B output dtype
compiles a program inside mesh trace capture (program-binary host write ->
TT_FATAL at fd_mesh_command_queue.cpp:665) even when the identical call ran
eagerly first and the program cache is stable; BFLOAT8_B output is clean.
Minimal repro staged for OPERATOR upstream filing:
tests/repro_sparse_bfp4_trace_capture.py (+ both logs). c04_moeact_bfp4 is
therefore not runnable as a traced full-model candidate on the current
platform and is recorded as blocked (regime "smoke+blocker"), not rejected
on accuracy/perf. It does not touch a weight group, so no BFP4+LoFi weight
obligation is attached to it; the selected config is unaffected (its sparse
matmuls emit BFP8).
Post-loop recovery verified: tt-smi -r + 4-chip listing before resuming
main-line runs.

## Step 6 — conflict resolution + selection (23:00-23:30)

- Second TF samples (runs/*/teacher_forcing_rerun2.log): c00 56.40 (first
  56.19, mean 56.30), c03 55.80 (first 56.25, mean 56.03). The initial
  c03>c00 ordering did not reproduce; TF ranking now agrees with token-out
  (15.39 vs 15.54) and the stage-04 per-layer traced evidence. Single-run
  TF noise ~+-0.4%.
- SELECTED: c00_baseline_bfp4lofi — fastest evaluated config passing top-1
  >= 90 / top-5 >= 98 / top-100 = 100 on trace-verified TF decode (mean of
  samples), also fastest token-out, model default, no capacity change.
- selected_precision_config.json written (= c00 + selection provenance);
  sweep_results.json/csv aggregated (9 rows: 8 evaluated + c04 blocker,
  each with dtype/fidelity policy, gates, TTFT, regime-labeled TF decode,
  token-out, commands, hardware, mesh, commit); Pareto charts rendered
  (tests/plot_pareto.py; dataviz-skill palette; visually checked — selected
  red point on the frontier, dotted bar lines at 90%/98%).

## Step 7 — post-selection verification on the DEFAULT path (23:30-23:50)

All runs below with NO env override — the model resolves
doc/datatype_sweep/selected_precision_config.json and logs
"precision config: c00_baseline_bfp4lofi":

- Post-selection token-out bench (post_selection_bench.log): TTFT 109.0 ms
  (prompt 128), token-out 15.40 ms/tok = 64.95 t/s/u, with-readback 15.44,
  TF-style 15.83, steady-state counters zero + 1 final readback, BENCH_OK.
  This is the number later reports/vLLM comparisons should use.
- Trace suite on the default path: 12 passed in 190 s
  (pytest_trace_selected.log) — includes non-aligned prompt lengths
  37/333/511 through the public generate(); non-aligned support re-affirmed
  (selected config changes no dtype/layout/chunking vs stage-06).
- Context contract: selected KV dtype unchanged (BFP8), memory footprint
  identical to the stage-06 build the contract was measured on -> note
  appended to doc/context_contract.json (no recomputation owed; rejected KV
  candidates recorded there).
- Mechanical README-vs-artifact number pass: scripted re-check of every
  README matrix number against sweep_results.json + post_selection_bench.log
  + pytest log + selected config -> MECHANICAL_PASS_OK (all match).
- Qualitative ($qualitative-check) rerun through the default path
  (qualitative/, qualitative_tt_run.log): all 6 chat-template prompts
  coherent; TT outputs byte-identical to stage-06 TT outputs (deterministic
  greedy, same policy — doubles as an end-to-end proof the JSON-default
  path reproduces the measured model); greedy prefixes vs HF control
  10/12/12/14/14/38 tokens (stage-06: same); no degenerate markers;
  verdict pass (qualitative/qualitative_verdict.json; HF control provenance
  in qualitative/hf_control_provenance.json).

## Step 8 — stage review + close-out

- Housekeeping before review: smoke JSON logit vectors trimmed (top-8 kept,
  COMPARE lines with full-vector PCC in the .log files), large logs gzipped
  (pytest_trace_selected.log.gz, qualitative_tt_run.log.gz,
  triage/tt-triage-c04.txt.gz).
- $stage-review: fresh independent subagent (xhigh), read-only, full goal
  contract + skill paths + artifact roots. VERDICT: **clean-pass, no
  required work**. Reviewer independently re-derived every matrix number
  from raw logs, re-sorted the ranking, verified trace enforcement in the
  shared harness, viewed both Pareto PNGs against the JSON, diffed the
  qualitative outputs against stage-06 (byte-identical text+token_ids), and
  confirmed the JSON-consumption proof and the c04 $autofix trail. Anomaly
  ledger: all 5 anomalies classified controlled.
- Reviewer minor concerns addressed post-review (none were required work):
  sweep_results commands now carry full repo-relative paths + the driver
  line (aggregator regenerated; numbers unchanged, charts re-rendered
  identical); c04 row gained tokens/reference/commit fields; CCL-BFP4
  exclusion prose reworded from "<0.1% roofline" to the correct asymmetry
  argument (c03 shows the payload axis costs ~1% upward; the downward gain
  is capped by the launch-bound shadow); README now flags the c00-vs-c01
  ordering as a noise-band tie broken toward the safer default (never cite
  it as a strict speed win); bench_full_model A/B-flag comment clarifies
  the decoder policy still resolves from the precision config;
  context_contract.json trailing newline restored.
- Checkpoint commit (stage-owned files only, never pushed):
  **75ab4ea5c3e47755bcbdd2692261903dd4fc4cb4** on branch
  agentic-research/hous/multigoal-claude (repo: tt-metal; the only touched
  repo — no vLLM work in this stage). Pre-commit hooks (black/isort/EOF)
  reformatted several files on the first attempt; second attempt committed
  clean. This SHA-record note is itself committed as a follow-up checkpoint
  (SHA in the commit log).
