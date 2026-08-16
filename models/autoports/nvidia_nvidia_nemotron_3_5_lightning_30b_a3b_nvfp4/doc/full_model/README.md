# Full model — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 05 of the autoport pipeline: the stage-04 optimized multichip decoder
(`tt/multichip_decoder.py`, TP=4 on the 1x4 QuietBox2 Blackhole ring,
FABRIC_1D_RING) wrapped into the complete autoregressive model
(`tt/model.py`) + standard Metal readiness generator (`tt/generator.py`).

## Headline (warmed, batch 1, prompt 128 / generate 128, default policy)

| metric | value | workload shape |
|---|---|---|
| **Prefill TTFT** | **147.6 ms** | prompt 128, prefill + first sampled token readback |
| **Token-out decode (trace-verified)** | **15.39 ms/tok = 64.97 t/s/u** | 128-replay traced window: model trace + on-device split-sampling trace, on-device token feedback + position advance, final-token readback only |
| token-out decode w/ per-step token readback | 15.45 ms/tok = 64.73 t/s/u | same window, caller reads each sampled token |
| teacher-forcing decode | 15.82 ms/tok | same window + per-step forced-token host write (readiness TF mode) |

(`bench_final_default.log`; teacher-forcing and token-out differ only by the
semantically required forced-token write. The readiness-runner rows in
`teacher_forcing.log` — TTFT 792 ms, 56.0 t/s/u — additionally include the
166-token prompt's one-time prefill compile, one trace re-capture, and the
per-step teacher-forcing callback/write, so they are not the warmed
headline.)

Lower-bound accounting (corrected per stage review):

- decoder-stack **device-time** bound (stage-04 `perf_summary.json`
  `device_ms_per_step`: 6x92 + 23x182 + 23x343 µs) = **12.63 ms/tok**;
  + measured terminal-path device time **0.42 ms/tok** → 13.05 ms/tok of
  device work;
- decoder-stack **e2e** bound (stage-04 traced per-layer e2e, includes each
  layer's launch/dispatch gap: 6x106 + 23x298 + 23x348 µs) = 15.49 ms/tok;
- measured full-model token-out: **15.39 ms/tok** — at (marginally under)
  the e2e bound. The
  ~2.4 ms/tok between device-time and e2e is per-layer launch/dispatch
  latency dominated by the mamba layers (~116 µs/layer x 23 ≈ 2.7 ms,
  stage-04 known issue #4) — a decoder-stack property, not a full-model
  regression. The terminal path's 0.42 ms of device work is largely (not
  wholly) absorbed into those gaps: halving LM-head weight traffic
  (BFP8→BFP4, −73 µs device) moved e2e by ≤ 0.08 ms.

Terminal-path device time per step per device (traced, `tracy/
terminal_perf_report.txt`, `ops_terminal.csv`, BFP4 head): LM head matmul
179.2 µs, TopK 124.3 µs, sampling 24.6 µs, manual_seed 17.7 µs, fill-pad
13.6 µs, candidate all-gather 13.0 µs x2, remaining TM/norm/embedding ops
~30 µs → ~424 µs total; 507.9 µs/step e2e traced standalone. Sampler ops
total ~216 µs = **1.4%** of token-out decode — sampling does not dominate;
the largest single sampler op (TopK 124 µs) is recorded as a vLLM-stage
optimization candidate (max_top_k=16 measured slower — 265.5 vs 237.2
µs/step sampler e2e; max_top_k=8 hangs in ttnn.topk on this build).
Host-work counters over the 128-step greedy window: **0** token / position /
page-table / seed / sampling-param host writes, 0 logit readbacks, 0 syncs,
1 final token readback.

## Accuracy (fresh AIME24 chat-template reference, 166-token prompt, 100 tokens, top-k 100)

| gate | top-1 | top-5 (bar >=98%) | top-100 (bar 100%) |
|---|---|---|---|
| run_teacher_forcing (traced decode) | 95.0% | **100%** | **100%** |
| run_prefill_check (all-position logits) | 95.0% | **100%** | **100%** |

Reference: `readiness_aime24_chat.refpt` (sha256 b5517a22…, generated this
stage from the bf16 dequant export via the HF-tokenizer chat template;
`generate_reference.log`). Gates: `teacher_forcing.log`, `prefill_check.log`
(runner: `tests/run_readiness.py`, programmatic (1,4)-mesh wrapper around
the shared readiness harness).

## Qualitative / autoregressive verdict

- `run_autoregressive` (128 tokens): HF and TT completions are both
  coherent story continuations; TT shares the opening tokens then diverges
  in content only (greedy under quantized weights) — no repetition, echo,
  or language drift (`../..//readiness_autoregressive/`,
  `check_degenerate_output` exit 0, `degenerate_check.json`).
- Shared qualitative suite (6 chat prompts, chat-template rendered, HF
  bf16-dequant control vs TT greedy 128 tokens): TT matches the control's
  reasoning style on every prompt; verdict pass with 10-44-token exact
  shared prefixes (`qualitative/qualitative_verdict.json`, prompt-format
  metadata + rendered prompts + both outputs alongside).

## What the stage built

- `tt/model.py` — embeddings (replicated BF16 row-major table,
  `ttnn.embedding` on device), 52-layer stack built from `MultichipDecoder`
  with stage-04 `MultichipPolicy` defaults untouched (BFP4+LoFi weights,
  BFP8 KV cache + CCL payloads, static-nnz batch-1 MoE, persistent AG
  buffers, width-sharded L1 decode residual carried layer-to-layer), final
  RMSNorm (sharded for decode), vocab-sharded LM head (32768/device, BFP4 +
  LoFi 1D-mcast, ibw 2), `Sampling1D` split sampling, `ttnn.plus_one` on-device
  position advance inside the decode trace.
- `tt/generator.py` — readiness `Generator` contract + `build_generator`;
  low-level `prefill_forward`/`decode_forward` with explicit page-table /
  kv-cache / position / prompt-length / batch state (fixed slots, inactive
  rows); high-level `generate` with teacher forcing; canonical split-trace
  decode with `tt_out_tok` feedback; host-sampling compatibility mode
  (`host_sampling=True`) kept off the measured path; build-time warmup.

## Sampler selection (recorded comparison)

`Sampling1D` (models/common/modules/sampling) **selected**: 1D-mesh native,
per-call k/p/temp tensors (one trace serves greedy + sampled), `tt_out_tok`
support, per-device topk-32 + candidate gather matches the vocab-sharded
greedy contract. `models/common/sampling` (TTSampling) **rejected**:
mutable module state (trace invalidation on mode flips), Galaxy-oriented
`model_config` dependencies, penalties/logprobs are vLLM-stage scope.
Split greedy is semantically greedy (k=1, p=0, temp=1) through the same
sampler. Standalone benchmark (`sampler_bench.log`): split greedy
**237 µs/step and exact** (matches host argmax on sharp random logits);
force-argmax 830 µs/step = 3.5x slower (and one pre-reset run returned an
out-of-range index — see anomaly ledger) — rejected on speed and
reliability. In the full model the sampler ops are ~1.4% of token-out
decode (terminal-path tt-perf-report; reviewer-recomputed 223 µs = 1.44%).

## Trace / split-sampling evidence (`pytest_trace.log`, 11 passed)

Two-step replay consumes refreshed persistent inputs; sampled token N is
token input N+1 on device (`tt_out_tok` -> decode token input; free-run
greedy == host-sampling control on real text); positions advance on device
(plus_one; single request-boundary host write); page table: 0 copies in the
unchanged case over full generations, 1 refresh + identical tokens over
permuted physical blocks in the changed case; greedy -> sampled -> greedy
switching reuses the same traces (params are persistent tensor inputs) with
greedy unchanged; repeated greedy runs token-identical; non-aligned prompt
lengths 37/333/511 through the public path; no-host-fallback audits (traced
loop, device-only forward, bounded prefill staging).

## Batch contract (`pytest_batch.log`, 4 passed)

Equal-length batched prefill == sequential per-user prefill; mixed-length
prompts in fixed slots are slot-invariant (permuting slot assignment
permutes outputs exactly); batched decode deterministic; batch-32 prefill +
decode smoke with deterministic rerun. Mixed lengths run sequentially per
user by design: right-padding a batched call would integrate pad tokens
into the mamba recurrent state (rejected option, work_log step 2).

## Context contract (`../context_contract.json`, `pytest_long.log`, 3 passed)

Advertised 1,048,576 context preserved (capability_reduction: none): the
default build allocates the full 1M-token paged KV pool next to all 52
layers' weights — measured 6.96 GiB / 27.83 GiB per device
(7.47e9 / 29.9e9 bytes, `dram_usage_1m.json`; 20.9 GiB free); decode runs
at positions 1,048,570+; a 33,001-token non-aligned prompt (2x16384-chunk +
233 tail) runs deterministically through the public generate(). A
1,048,001-token non-aligned prompt (63x16384 + 15,809 tail) was attempted
through the same public path: **163,840 tokens (chunk 9/64) prefilled
cleanly in 3.9 h**, then the run was stopped — the eager MoE prefill's
per-chunk slice cost makes a single uninterrupted 1M prefill ~1 day of
wall time, recorded as an explicit measured throughput blocker with a
stage-06 optimization pointer (`prefill_1m_public_path.md`; a
prefill-speed limitation, not a context-capability reduction).
Internal prefill chunk is 16384 (32768
CB-clashes against the 52-layer resident L1 — work_log step 10; an internal
chunking choice, not a context reduction). Numerical 1M-decode accuracy is
stage-03/04 per-layer evidence (PCC 0.99985 at position 1048575, fully
populated cache).

## Performance evidence

- `bench_final_default.log` — headline numbers above (default: LM head
  **BFP4** + LoFi 1D-mcast, in0_block_w=2).
- LM-head dtype: **BFP4 selected** — teacher-forcing gate identical to BFP8
  (top1 95% / top5 100% / top100 100%, `tf_lmhead_bfp4.log` vs
  `tf_lmhead_bfp8_control.log`), e2e equal within window noise (15.40-15.48
  vs 15.48 ms/tok), and LM-head device time drops 253 → 179 µs/step (half
  the weight traffic; the checkpoint itself quantizes lm_head to NVFP4).
- LM-head geometry: 1D-mcast in0_block_w swept over the legal K-tile
  divisors 2/3/4/6/7/12/14 (`lmhead_ibw_sweep.log`) → 2 selected (spread
  20 µs/step). DRAM-sharded style measured after adaptation: attempt 1
  (interleaved output) fails the op contract (output must be sharded,
  `TT_FATAL` in `bench_lmhead_ds_ab.log` history); attempt 2 (sharded
  output on the 28-core resid grid) exceeds L1 (CBs 1.64 MB > 1.57 MB,
  exact throw recorded); attempt 3 (42-core K-divisor grid + input reshard
  + N-pad slice) **runs**. Matched-policy comparison under the selected
  BFP4 head: **DS 15.39 ms/tok vs 1D 15.39 ms/tok — dead equal**
  (`bench_lmhead_ds_bfp4.log` vs `bench_final_default.log`; the earlier
  BFP8-policy pair, DS 15.42 vs 1D 15.48 in `bench_lmhead_ds_ab.log`, is
  retained as history). 1D-mcast is kept: equal speed with fewer ops (no
  input reshard or N-pad slice), and the LM head is 1.2% of the step,
  bounding any residual upside well under measurement noise.
- `tracy/terminal_perf_report.txt` + `tracy/ops_terminal.csv` — traced
  terminal path (embedding, norm, LM head, sampler, plus_one; the ops this
  stage added); per-step per-device numbers quoted above. Per-kind
  decoder-layer reports are stage-04 artifacts
  (`../optimized_multichip_decoder/tracy/`); profiling even the 3-layer
  reduced stack in one session overflows the device profiler (~1000-op
  limit, stage-02 tooling note; overflow logs in
  `tracy/tracy_run_{prefill,decode}.log`).
- Watcher: terminal-path traced run clean (`watcher/watcher.log`) and a
  full 52-layer traced generate() clean (`watcher/full_gen_watcher.log`),
  both under `TT_METAL_WATCHER=120 TT_METAL_WATCHER_DISABLE_ETH=1`; the
  per-layer stack additionally has stage-04 watcher coverage.

## Known issues / limitations

1. Platform hazard (worked around in the generator, staged for OPERATOR
   upstream filing): reusing an eager program first compiled after trace
   capture wedges the device once any trace replay has run (kernel-binary
   `.text` corruption; minimal repro
   `tests/repro_trace_prefill_hang.py --skip-decodefwd --two-generates`,
   E1/E2 experiments in work_log step 9). The generator re-captures its
   decode/sampling traces after any prefill that compiled a new shape
   (~2 s once per novel prompt-length family; steady state unaffected).
2. First prefill at a never-seen prompt length compiles that length's
   prefill programs (seconds, once per length per process). A serving-style
   bucket warmup is vLLM-stage scope (right-padding is not free for this
   architecture: the mamba state integrates pad rows).
3. Long-prompt prefill throughput: the eager MoE prefill issues T/32
   sparse slice groups per layer per chunk (`moe_seq_chunk=32`, a stage-04
   policy selected at S=2048), which makes >100K-token prompts
   impractically slow (measured: 163,840 tokens in 3.9 h on the 1M
   attempt; `prefill_1m_public_path.md`). Optimized-full-model-stage
   candidate: retune moe_seq_chunk for large T and/or trace prefill
   chunks. Correctness is unaffected.
4. Sampled (non-greedy) requests refresh the RNG seed tensor once per step
   from host (canonical seed-manager behavior; greedy path has zero host
   writes).
5. `ttnn.sampling` requires the users dim == sampler batch rows; the
   generator pads single-user prefill logits to B rows for B>1 builds.
6. Inactive batch slots churn their own mamba/KV state (row-independent;
   proven by slot-invariance test) — the vLLM stage must keep slot
   assignment stable across a request's lifetime (stage-03 note).

## Artifacts

`work_log.md` (steps, autofix report, ledger), gate logs
(`teacher_forcing.log`, `prefill_check.log`), `bench_final_default.log` +
A/B logs, `sampler_bench.log`, pytest logs (trace/batch/long),
`readiness_autoregressive/`, `qualitative/`, `degenerate_check.json`,
`dram_usage_1m.json`, `tracy/`, `watcher/`, `triage/` (hang investigation),
`generate_reference.log`, `../context_contract.json`.
