# Datatype sweep — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 07: full-model weight / activation / CCL / KV-cache datatype and
compute-fidelity selection on QuietBox2 Blackhole (2x p300c = 4 chips,
MeshShape(1,4) ring, FABRIC_1D_RING, TP=4). No vLLM work here.

## Selected config (lead)

**`c00_baseline_bfp4lofi`** (`selected_precision_config.json`, consumed by
default — see "Config consumption proof"): all projection/expert/LM-head
weights **BFP4 + LoFi**, KV cache **BFP8**, CCL all-reduce payloads **BFP8**
(decode + prefill), MoE sparse intermediates **BFP8**, residual/activations
**BF16**, router gate **BF16 + HiFi4/fp32acc**, embedding **BF16**, logits &
split-sampling input **BF16**, no layer exceptions. This is the stage-02..06
measured policy, now re-earned against 8 evaluated full-model alternatives.

| metric (selected config) | value | regime |
|---|---|---|
| top-1 / top-5 / top-100 (teacher forcing) | **94% / 100% / 100%** | traced TF, AIME24 chat-template reference, 166-token prompt, 100 forced tokens, k=100 |
| top-1 / top-5 / top-100 (prefill all-position) | **96% / 100% / 100%** | run_prefill_check, same reference |
| trace-verified TF decode | **56.30 t/s/u** (samples 56.19 / 56.40) | run_teacher_forcing (enable_trace enforced), batch 1; ranking metric |
| warmed prefill TTFT | **108.7 ms** (sweep) / 109.0 ms (post-selection) | bench_full_model, prompt 128, traced prefill |
| **post-selection token-out decode** | **15.40 ms/tok = 64.95 t/s/u** | warmed batch-1 prompt-128/gen-128 traced token-out, no per-step readback, zero steady-state host writes, via the default selected-config path (`post_selection_bench.log`). Later reports/vLLM comparisons should use this number |
| acceptance thresholds | top-1 >= 90%, top-5 >= 98%, top-100 = 100% | skill default bar (no user override) |

Escape hatches: `NEMOTRON_PRECISION_BASELINE=1` (code defaults) or
`NEMOTRON_PRECISION_CONFIG=<json>` (any candidate) — same loader path.

## Pareto charts

![top-1 Pareto](top1_perf_pareto.png)
![top-5 Pareto](top5_perf_pareto.png)

x = full-model accuracy (traced teacher forcing), y = trace-verified TF
decode t/s/u, dotted line = minimum allowed accuracy, red = selected. Every
evaluated config passed the bar; the selected c00 sits on the frontier as
the fastest point (top-1 chart pairs it with c03 at +1 top-1 / -0.27 t/s/u;
on the top-5 chart all configs tie at 100% and c00 alone is the frontier).
Eager/untraced numbers were never used for ranking or plotting.

## Candidate matrix (all rows: full-model runs; details in sweep_results.json/csv)

| config | policy delta vs selected | TF top1/5/100 | TF decode t/s/u | prefill top1/5/100 | TTFT ms | token-out ms/tok | verdict |
|---|---|---|---|---|---|---|---|
| **c00_baseline_bfp4lofi** | — (selected) | 94/100/100 | **56.30** (2 samples) | 96/100/100 | 108.7 | **15.39** | **SELECTED: fastest passing** |
| c01_kv_bfp4 | KV cache BFP4 | 93/100/100 | 56.18 | 96/100/100 | 106.6 | 15.40 | passes, dead-even speed -> rejected (no win to justify KV precision loss; 1M-context accuracy evidence exists only for BFP8, and selecting it would obligate a 1M re-proof for zero measured gain) |
| c02_kv_bf16 | KV cache BF16 | 95/100/100 | 55.92 | 96/100/100 | 118.0 | 15.43 | dominated (slower decode + TTFT for +1 top-1); canonical-safe KV point |
| c03_ccl_bf16 | CCL payloads BF16 | 95/100/100 | 56.03 (2 samples) | 95/100/100 | 108.6 | 15.54 | the CCL yes/no switch: BFP8 payload keeps its win (see "TF-vs-token-out conflict") |
| c04_moeact_bfp4 | MoE sparse intermediates BFP4 | — | — | — | — | — | **blocked before full run**: exact TTNN blocker + $autofix evidence (below) |
| c05_w_bfp8_hifi2 | all weights BFP8+HiFi2 (canonical accuracy-leaning) | 94/100/100 | 54.55 | 96/99/100 | 126.4 | 15.95 | dominated: same top-1, ~3% slower — the NVFP4-native checkpoint gains nothing from BFP8 weights |
| c06_w_bfp8_lofi | all weights BFP8+LoFi | 95/100/100 | 54.94 | 96/100/100 | 127.1 | 15.78 | BFP8 fidelity pair: LoFi beats HiFi2 at BFP8 too; still slower than BFP4 |
| c07_bfp4_hifi2 | BFP4 weights at HiFi2 | 94/100/100 | 55.33 | 96/100/100 | 109.2 | 15.61 | BFP4 fidelity pair: HiFi2 buys zero accuracy, costs ~1.5% -> LoFi kept |
| c08_lmhead_bfp8 | LM head BFP8 | 93/100/100 | 56.01 | 95/100/100 | 108.9 | 15.48 | dominated (slower AND -1 top-1) — re-earns the stage-05 BFP4 LM head |

Per-group fidelity table (dominant matmul groups, dtype+fidelity measured
together at full model): BFP4+LoFi vs BFP4+HiFi2 = c00 vs c07 (kept LoFi);
BFP8+LoFi vs BFP8+HiFi2 = c06 vs c05 (LoFi faster, both rejected vs BFP4);
LM head BFP4+LoFi vs BFP8+LoFi = c00 vs c08 (kept BFP4). Every material
BFP4 group in the selected config runs LoFi (c00 IS the BFP4+LoFi candidate
for attn/mamba/MoE-expert/shared/LM-head); accuracy movements between all
passing configs are +-1..2 tokens/100 — single greedy flips, top-5/top-100
perfect everywhere (one 99% prefill top-5 on c05).

## TF-vs-token-out conflict resolution (c03 vs c00)

First TF samples put c03 at 56.25 vs c00 56.19 (+0.1%), while token-out
showed c00 clearly faster (15.39 vs 15.54 ms/tok) in agreement with the
stage-04 per-layer traced evidence (BFP8 AR payload: attn 118 -> 111 us).
Per the skill's conflict rule we took second TF samples through the same
runner: c00 56.40, c03 55.80 -> means 56.30 vs 56.03. TF ranking now agrees
with token-out; c00 is the fastest passing config on the ranking metric
itself (not via tie-break) against c03. Note the c00-vs-c01 ordering (56.30
vs 56.18, single c01 sample) IS within the ~+-0.4% single-run noise: treat
that pair as a tie broken toward the simpler/safer default (skill rule),
corroborated by token-out (15.39 vs 15.40) — do not cite c00 as strictly
faster than c01.

## c04 blocker (exact, with $autofix evidence)

`ttnn.sparse_matmul` with a **BFLOAT4_B output dtype** compiles a program
inside mesh trace capture — a program-binary host write ->
`TT_FATAL: Writes are not supported during trace capture`
(fd_mesh_command_queue.cpp:665) and a wedged board (kernel .text
corruption) — even when the identical call ran eagerly first and the
program cache is stable across eager iterations. The identical call with a
BFLOAT8_B output passes. Minimal repro + control (staged for OPERATOR
upstream filing, not filed from autonomous runs):
`tests/repro_sparse_bfp4_trace_capture.py`
(`runs/repro_sparse_bfp4_capture.log`, `runs/repro_sparse_bfp8_control.log`).
$autofix trail (work_log step 5, AUTODEBUG_c04.md): host-tensor-upload /
host-fallback / sampler-trace hypotheses refuted from source; E1 eager
cache-growth probe refuted per-call recompile; F1 (AR-payload >= BFP8 floor,
kept as a contract restoration, no-op for all measured configs) did not
clear it; E2 up/down bisection reproduced on both sides -> generic to bfp4
sparse-matmul outputs. c04 is a smoke+blocker row in sweep_results.json,
not a Pareto point. The selected config is unaffected (its sparse matmuls
emit BFP8).

## Config consumption proof (JSON -> measured runtime)

1. `tt/precision.py` loader raises on ANY unconsumed key/value; it builds
   MultichipPolicy + FullModelPolicy (+ per-layer exceptions via
   dataclasses.replace, residual dtype) and is the DEFAULT resolution in
   `NemotronLightningModel` (readiness runners, bench, and build_generator
   callers all pass no explicit policy).
2. `tests/check_precision_propagation.py` (`propagation_check.log`,
   PROPAGATION_OK): a probe config deviating in EVERY field was asserted
   against LIVE objects — device weight tensor dtypes (incl. a per-layer
   exception + its EP prefill copy), compute-kernel math fidelities, KV
   cache dtype, persistent decode-AR buffer dtypes (attn BF16 vs MoE pinned
   BFP8), max_top_k, and BFLOAT8_B logits produced by a real non-aligned
   prefill. Two knobs were hard-coded before this stage and are now consumed
   policy fields: LM-head fidelity and logits dtype.
3. Every sweep row was measured through this loader
   (NEMOTRON_PRECISION_CONFIG=<candidate>), and accuracy/perf moved with the
   JSON as expected; the post-selection bench + trace suite + qualitative
   ran with NO env override and logged `precision config:
   c00_baseline_bfp4lofi` from `selected_precision_config.json`
   (`post_selection_bench.log`, `pytest_trace_selected.log.gz`).
4. Dtype/fidelity-in-measured-rows: stage-06 tt-perf-report rows
   (doc/optimized_full_model/tracy/) verify `LoFi ... x BFP4` on the
   dominant MoE matmuls for this same policy; this stage's c07/c05/c06
   fidelity/dtype flips moved measured decode time in the expected
   direction, confirming the knobs reach the kernels.

## Capability contract

Selected KV dtype is unchanged (BFP8) and the selected config is
byte-identical in memory footprint to the optimized-full-model build the
stage-06 contract was measured on -> `doc/context_contract.json` capacity
numbers carry over (note appended there); advertised context 1,048,576
unchanged, `capability_reduction: none`. KV candidates that would change
capacity (bfp4, bf16) were evaluated and rejected, so no recomputation is
owed. Non-aligned prompt support re-verified on the selected default path:
166-token TF gate + `pytest tests/test_full_model_trace.py` 12 passed
(includes 37/333/511 non-aligned lengths) (`pytest_trace_selected.log.gz`).

## Qualitative ($qualitative-check, selected config)

Chat/instruct model (non-empty chat_template) — all prompts rendered via
`apply_chat_template(..., add_generation_prompt=True)`; suite rerun through
the selected-config default path (`qualitative/`, prompt-format metadata +
rendered prompts + TT outputs; HF bf16-dequant control from stage 06, same
deterministic greedy suite, provenance in
`qualitative/hf_control_provenance.json`). Verdict:
`qualitative/qualitative_verdict.json`.

## Rejections / exclusions recorded without full-model runs

- CCL BFP4 payload: excluded by asymmetry, not exact roofline arithmetic.
  The c03 measurement itself shows the payload axis is not free (doubling
  payload to BF16 costs ~1% token-out, 15.39 -> 15.54), but the gain
  direction is capped: at BFP8 the AR sits under the launch-bound shadow of
  the 15.4 ms step, so halving payload bytes again cannot recover a
  comparable amount — while adding per-layer BFP4 partial-sum quantization
  of the residual on a platform with documented CCL inf-poisoning history.
  c03 provides the measured CCL dtype switch around the selected BFP8 point.
- Router BFP8, embedding <BF16, residual <BF16, mamba fp32 SSM state:
  skill-designated sensitive/non-bottleneck or not constructible (loader
  enforces); details in work_log "Candidate-matrix exclusions".

## Limitations

1. Accuracy gate = 100-token AIME24 chat-template reference (the pipeline's
   readiness standard); dtype effects at longer generation lengths / other
   domains are not re-measured here. KV BFP4's clean 166+100-token result
   specifically must NOT be read as long-context evidence.
2. TF decode t/s/u single-run noise is ~+-0.4%; the c00-vs-c03 ordering was
   therefore established with 2 samples each plus the token-out regime.
3. c04 (BFP4 MoE intermediates) is platform-blocked, not evaluated; if the
   upstream sparse_matmul capture bug is fixed, rerun it (its AR emission is
   already guarded to BFP8 by F1).
4. layer_exceptions is proven by the propagation probe but the selected
   config uses none (uniform BFP4 passes the bar; per the skill's default
   search, restore steps were never needed because nothing failed).

## Artifacts

- `sweep_results.json` / `sweep_results.csv` — full matrix (9 rows: 8
  evaluated + c04 blocker row), per-row dtype/fidelity policy, accuracy,
  TTFT, TF decode (regime-labeled), token-out, commands, hardware, mesh,
  commit, pass/fail.
- `selected_precision_config.json` — selected config + selection provenance.
- `configs/` — all candidate JSONs; `runs/<cid>/` — per-candidate TF /
  prefill / bench logs + status; `smoke/` — reduced-model dtype smokes.
- `top1_perf_pareto.png`, `top5_perf_pareto.png` (tests/plot_pareto.py).
- `propagation_check.log`, `post_selection_bench.log`,
  `pytest_trace_selected.log.gz`, `qualitative/`, `qualitative_tt_run.log.gz`.
- c04 evidence: `AUTODEBUG_c04.md`, `smoke/c04_*.log`, `runs/e1_*.log`,
  `runs/e2_*.log`, `runs/repro_sparse_bfp?_*.log`, `triage/`,
  `tests/repro_sparse_bfp4_trace_capture.py`.
- `work_log.md` — step-by-step commands, results, recoveries, decisions.

## Code changes (this stage)

- `tt/precision.py` (new): precision-config loader/default resolution.
- `tt/model.py`: loader as default policy source; per-layer exceptions;
  `lm_head_lofi` + `logits_dtype` promoted to consumed FullModelPolicy
  fields (were hard-coded).
- `tt/optimized_decoder.py`, `tt/multichip_decoder.py`: MoE emitted-partial
  dtype floored at BFP8 (F1; no-op for every evaluated config).
- `tests/bench_full_model.py`: defaults to the resolved precision config.
- New tests/tools: `check_precision_propagation.py`,
  `smoke_precision_config.py`, `run_sweep_candidate.sh`,
  `aggregate_sweep_results.py`, `plot_pareto.py`, `probe_c04_cache_growth.py`,
  `probe_c04_bisect.py`, `repro_sparse_bfp4_trace_capture.py`.
