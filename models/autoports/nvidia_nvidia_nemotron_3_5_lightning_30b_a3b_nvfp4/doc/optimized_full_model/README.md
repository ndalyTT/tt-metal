# Optimized full model — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 06: optimizes the stage-05 complete model/generator path (TP=4,
QuietBox2 Blackhole 1x4 ring, FABRIC_1D_RING). No vLLM work here.

## Headline (warmed, batch 1, prompt 128 / generate 128)

| metric | before (stage-05 delivered) | after (this stage) |
|---|---|---|
| **Prefill TTFT** | 147.9 ms | **108.6 ms (1.36x)** |
| **Token-out decode (trace-verified)** | 15.39 ms/tok = 64.96 t/s/u | **15.39 ms/tok = 64.96 t/s/u** (unchanged — already at the decoder-layer-stack e2e bound 15.49 ms) |
| token-out w/ per-step token readback | 15.42 ms/tok | 15.43 ms/tok |
| teacher-forcing decode (traced, forced-token writes) | 15.75 ms/tok | 15.75 ms/tok |
| MoE layer prefill (single layer, S=2048) | 89.5 ms | **48.4 ms (1.85x)** |
| 163,840-token layer-stack prefill | 3.9 h (stage-05 1M attempt; contaminated — see work_log step 6) / 13.5 s/16K-chunk measured TP | **90.2 s total (8.2-9.6 s/chunk)** |

Before: `bench_before.log` (byte-identical policy to stage-05
`bench_final_default.log`; TTFT there 147.6). After: `bench_after.log`.
Greedy token sequences are identical before/after. Steady-state decode
counters: 0 host writes/syncs, 1 final token readback
(`prefill_trace_replays` confirms the traced prefill path is the measured
TTFT path).

## What changed

1. **Expert-parallel (EP) prefill MoE weights** (`moe_ep_prefill=True`,
   tt/multichip_decoder.py): the 128 routed experts are sharded across
   the 4 devices for *prefill* (full 1920 padded intermediate per expert)
   instead of the TP intermediate shard. Same per-device FLOPs, but the
   up sparse matmul's 1D grid gets 60 N tiles instead of 15 (the stage-04
   "structural 1D-grid limit") and the down matmul's K goes 15 -> 60
   tiles. Local-expert selection via a sharded identity selector +
   sentinel (>=1 active local expert per group; zero combine weight ->
   exactly zero contribution); the local-expert partial sums complete
   through the existing per-layer all-reduce (no new collectives). Decode
   keeps the stage-04 TP static-nnz path bit-for-bit (decode rows 348-349
   us in every sweep cell). Single-layer MoE prefill S=2048: **89.5 ->
   48.4 ms (1.85x)**, PCC identical (0.9995) (`moe_sweep.log`).
   tt-perf-report rows for the EP path (`tracy/moe/prefill_perf_report
   .txt`): up 705 us/15 cores -> **357 us/60 cores**, down 575 us ->
   **342 us**, both `LoFi ... x BFP4` as selected — the policy is
   verified in the measured rows. Geometry swept policy-locked
   (`moe_ep_geo.log`): up in0_block_w 42/28/21 -> 48.4/58.4/59.2 ms;
   down 12/15/20/30/60 -> 48.4/49.2/49.3/49.8/58.7 ms; selected (0,42)/
   (0,12). The one larger legal up divisor (ibw=84) is a recorded
   reliability exclusion, not a measured rejection: stage-03 measured
   inf + cross-process board poisoning for ibw=84 on this dynamic-nnz
   prefill sparse path (doc/multichip_decoder/work_log.md step 8) — see
   work_log step 4. Cost: +4.04 GiB/device prefill weight copies (see
   contract).
2. **Traced single-chunk prefill** in the generator (tt/generator.py +
   `ttnn_prefill_forward` in tt/model.py): per-prompt-length prefill +
   first-token-sampling traces over persistent token/page-table-row
   inputs; the split sampler runs inside the same trace and writes
   `tt_out_tok`. Lengths <= 2048 (dispatch-bound regime); eager first
   visit / captured on a later visit — preserving the stage-05 platform
   invariant "every live capture postdates every first program compile"
   (repro_trace_prefill_hang.py); novel-shape compiles release all
   traces (decode + sampler + prefill); LRU cap 4 + per-length blacklist
   fallback. Arbitrary non-aligned lengths keep working through the
   public path (first visit runs the same math eagerly). Removes the
   eager dispatch storm (mamba alone: ~80 ms of pure enqueue at S=128,
   probe_ttft_before.log) from warmed TTFT: 147.9 -> 108.6 ms.
3. **moe_seq_chunk retune** (the stage-05 handoff item): measured,
   **rejected** — MoE prefill is device-bound, not chunk-loop-bound, at
   S=2048 (TP 89.5/93.4/92.5 ms at chunk 32/256/2048; EP 48.4/52.5/51.9)
   (`moe_sweep.log`). The G>1 dense combine slightly loses to the
   per-32-group combine-matmul loop, so chunk 32 stays.
4. **Long-prompt prefill re-measured** (`probe_depth_{tp_before,
   ep_after}.log`): per-chunk cost is flat with depth (attention grows
   linearly as expected). 163,840 tokens + tail through the 52-layer
   stack in **90.2 s** (EP); the stage-05 "3.9 h / ~1 day for 1M" did
   not reproduce on a clean host even pre-EP (13.5 s/chunk TP) and is
   recorded as contaminated (work_log step 6). Full-1M extrapolation:
   ~15 min.

## Optimization checklist evidence ($multichip / $optimize)

- Operation-topology audit: TTFT decomposition (probe_ttft_*.log) +
  stage-04 tracy per-kind decode/prefill reports; the measured defect was
  the 15-core up-matmul grid + eager dispatch storm -> EP sharding +
  prefill tracing (items 1-2 above). Decode topology (residual layout,
  collectives, persistent AG buffers, static-nnz MoE) inherited from
  stage-04 unchanged and re-verified by the trace-suite audits.
- Coherent-family measurement: EP-vs-TP measured as whole-layer prefill
  under the same dtype/fidelity/residual contract, sweeping the
  interacting knob (moe_seq_chunk) in the same grid (moe_sweep.log).
- Geometry x precision cross: EP up/down in0_block_w swept policy-locked
  at BFP4/LoFi (moe_ep_geo.log); dtype/fidelity verified in the measured
  perf-report rows (tracy/moe/).
- Sampler: split greedy re-benchmarked on this mesh (sampler_bench.log:
  split topk32 236.9 us/step, exact vs host argmax; topk16 265.4 slower;
  force-argmax 830.9 = 3.5x slower -> rejected). No ArgMax/full-vocab
  all-gather/generic-TopK dominance: sampler ops ~216 us =~ 1.4% of
  token-out decode (tracy/terminal_perf_report.txt; TopK 124 us largest,
  vLLM-stage candidate as before).
- LM head: vocab-sharded BFP4+LoFi 1D-mcast carried from stage-05 (dtype
  A/B, in0_block_w sweep 2/3/4/6/7/12/14 and DS-vs-1D matched-policy
  comparison recorded there; terminal row 179 us re-verified this stage).
- Batch capability: batch suite rerun (4 passed incl. B=32 smoke, mixed-
  length slot invariance); batch-1 remains the primary target.
- Runtime fallback audit: trace-suite no-host-fallback tests pass on the
  optimized path; steady-state counters zero (bench_after.log).
- Watcher: terminal traced run + full 52-layer traced generate (incl.
  traced prefill) clean under TT_METAL_WATCHER=120 with
  TT_METAL_WATCHER_DISABLE_ETH=1 (watcher/, ETH scope limitation is the
  stage-04 platform note).

## Known issues / limitations

1. Decode is at the stage-04 layer-stack e2e bound; the ~2.4 ms/tok
   device-vs-e2e gap is mamba's per-op launch latency inside the trace
   (~55 ops/step) — decoder-stack scope (stage-04 known issue #4).
2. MoE prefill floor: 32-token tile-granularity union sparsity computes
   ~86% of dense FLOPs; EP fixed the grid starvation, the residual floor
   is the sparse-op granularity + the out_block=(1,1) pin on the
   is_input_a_sparse down path (repro_sparse_matmul_out_block.py).
3. Traced prefill covers lengths <= 2048; longer single-chunk prompts
   stay eager (dispatch overlaps device work there). First visit of a
   novel length is eager (compile) — vLLM-stage bucketing will pin the
   serving lengths.
4. Sampled (non-greedy) requests keep the canonical once-per-step host
   seed refresh; greedy has zero steady-state host writes.
5. Batch-32 derived max uniform context shrinks ~460K -> ~378K tokens/
   user under the EP weight copies (advertised batch-1 1M unchanged;
   moe_ep_prefill=False restores it — contract batch_contract).

## Accuracy (AIME24 chat-template reference, gates rerun on the optimized path)

| gate | top-1 | top-5 (bar >=98%) | top-100 (bar 100%) |
|---|---|---|---|
| run_teacher_forcing (traced decode) | 94.0% | **100%** | **100%** |
| run_prefill_check (all-position logits) | 96.0% | **100%** | **100%** |

Reference: `../../readiness_aime24_chat.refpt` (sha256 b5517a22…, generated
in stage 05 from the bf16 dequant export via the HF chat template; metadata
verified — same model id, k=100, 166-token prompt). Stage-05 delivered-code
gates were top1 95/95; the +-1 top-1 movement (TF 95->94, prefill 95->96)
is single-token greedy flips from the EP prefill's different partial-sum
order (experts-across-devices instead of intermediate-across-devices);
top-5 and top-100 are perfect on both gates (`teacher_forcing.log`,
`prefill_check.log`).

## Qualitative / autoregressive (rerun on the optimized path)

- `run_autoregressive` (128 tokens): coherent story continuation that
  diverges from the HF control almost immediately (1-token shared greedy
  prefix, 4/128 positional agreement — stage-05's control was 5/128;
  free-running greedy divergence under NVFP4/BFP4 quantization compounds
  per token and both completions are coherent, on-prompt stories);
  `check_degenerate_output` exit 0, no findings (`degenerate_check.json`,
  adjacent_duplication 0.0).
- Shared qualitative suite (6 chat prompts, chat-template rendered, fresh
  HF bf16-dequant control regenerated this stage): all 6 TT outputs are
  coherent on-task reasoning matching the control's style, 10-38-token
  exact greedy prefixes (`qualitative/qualitative_verdict.json` + prompt
  format metadata, rendered prompts, both outputs).

## Decode accounting (perf_summary.json)

- DRAM roofline: ~1.02 ms/tok (stage-04 per-layer rooflines + BFP4 LM head).
- Device-time bound: 12.63 (stage-04 per-layer device times) + 0.42
  (measured terminal path) = 13.05 ms/tok.
- Layer-stack traced e2e lower bound: **15.49 ms/tok** (6x106 + 23x298 +
  23x348 us, stage-04 traced per-layer decode).
- Measured token-out: **15.39 ms/tok** — at the layer-stack bound (0.6%
  under it: the stacked model amortizes per-layer trace-boundary overhead
  the standalone per-layer benches pay). The 2.4 ms/tok between the
  device-time and e2e bounds is per-layer op-launch latency inside the
  trace, dominated by mamba's ~55 small ops/step (stage-04 known issue #4)
  — a decoder-stack property; closing it means mamba op-count reduction,
  which is decoder-stage scope, not generator orchestration. Terminal path
  (LM head + split sampling) is ~0.5 ms/step e2e standalone and largely
  absorbed into layer gaps in the stacked trace (stage-05 finding, LM-head
  dtype A/B moved e2e by <=0.08 ms).
- Steady-state loop: 0 token/position/page-table/seed/param host writes,
  0 logit readbacks, 0 syncs, 1 final token readback; nonblocking
  `execute_trace` replays; positions advance on device (`ttnn.plus_one`);
  page-table copies only on change (`bench_after.log` COUNTERS).

## Artifacts

- work_log.md (steps, sweeps, anomaly notes), perf_summary.json
- before/after: bench_before.log / bench_after.log,
  probe_ttft_before.log / probe_ttft_after.log,
  probe_depth_tp_before.log / probe_depth_ep_after.log
- sweeps: moe_sweep.log (TP/EP x chunk + PCC), moe_ep_geo.log (geometry)
- correctness: pytest_trace.log (12 passed), pytest_batch.log (4 passed),
  pytest_long.log (3 passed, EP 1M build), dram_usage_1m.json
- gates: teacher_forcing.log, prefill_check.log, autoregressive_run.log
  (+ ../../readiness_autoregressive/), degenerate_check.{log,json},
  qualitative/ (prompt format, rendered prompts, fresh HF control, TT
  outputs, verdict)
- sampler_bench.log; tracy/ (terminal path + EP MoE prefill, CSVs +
  provenance; per-kind decode reports are stage-04 artifacts — decode
  path unchanged); watcher/ (terminal + full-generate runs)
- ../context_contract.json (stage field, EP capacity, re-measured
  practical_limits)
