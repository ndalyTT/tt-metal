# Full model — work log

Stage 05 (full-model) of the autoport pipeline for
nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 on the QuietBox2
Blackhole 1x4 ring (2 x p300c, FABRIC_1D_RING, Ring CCLs), branch
`agentic-research/hous/multigoal-claude`, tt-metal source build.

Base: stage-04 optimized multichip decoder (`tt/multichip_decoder.py`,
checkpoints 2e224362a92 + bc6761ffeb8 + 26fd12d9d6b + 2216d1c3c08) —
MultichipPolicy defaults carried forward verbatim (BFP4+LoFi weights,
BFP8 KV cache, BFP8 CCL payloads, static-nnz batch-1 MoE, persistent AG
buffers, width-sharded L1 decode inter-layer residual).

## Step 1 — HF reference infrastructure (CPU)

- The NVFP4 modelopt checkpoint is not loadable by vanilla
  `AutoModelForCausalLM` on CPU; completed the bf16 dequant export started
  by `tests/export_dequant_hf.py` (audited dequantizer `tt/hf_weights.py`):
  `/home/ttuser/nemo35lightning/hf_dequant_bf16` (59 GB, 2 shards) — added
  the missing tokenizer/chat-template/`DEQUANT_PROVENANCE.json` assets and
  verified `from_pretrained` loads all 401 weights with no missing keys.
  Note: transformers 5.10 saves with checkpoint-format names
  (`backbone.*`); round-trip verified by the loader run below.
- Harness compat fix (shared code, stage-owned):
  `models/common/readiness_check/generate.py` — transformers>=5
  `apply_chat_template(tokenize=True)` returns a BatchEncoding, not a
  list; unwrapped `input_ids`.
- Fresh AIME24 chat-template reference (per $full-model):
  `python -m models.common.readiness_check.generate --hf-model
  /home/ttuser/nemo35lightning/hf_dequant_bf16 --prompt-source aime24
  --chat-template --gen-len 100 --top-k 100 --output
  models/autoports/<model>/readiness_aime24_chat.refpt`
  → 166-token chat prompt, 100 greedy tokens (coherent AIME restatement,
  inspected), top-100 per position. k=100, eos_id 11 (im_end).
  sha256 b5517a22ba6528487c585e2feaf35fee50fc7193326493c81336d8247006d35b.
  Log: `doc/full_model/generate_reference.log`.
- The checkpoint's `mtp.*` (multi-token-prediction) auxiliary head is not
  part of the HF `NemotronHForCausalLM` autoregressive path; ignored.

## Step 2 — model + generator implementation

- `tt/model.py` — `NemotronLightningModel`: replicated BF16 row-major
  embedding table (704 MB/device; `ttnn.embedding` on device in both
  modes); 52 `MultichipDecoder` layers (23 mamba / 23 moe / 6 attention)
  built with `MultichipPolicy()` defaults, shared CCLManager, paged KV
  pool sized from `max_seq_len`; final RMSNorm (norm_f) sharded on the
  28-core residual grid for decode / interleaved for prefill;
  vocab-sharded LM head (column-parallel 32768/device; BFP8 + LoFi 1D
  mcast default, `FullModelPolicy` knobs for dtype/style/ibw A/Bs);
  `Sampling1D` split-sampling stage (see step 3). Decode inter-layer
  residual stays width-sharded L1 (stage-04 contract): embedding output is
  converted once, every layer consumes/produces the sharded layout, only
  the terminal norm/LM-head path leaves it. `ttnn.plus_one(cur_pos)`
  advances position state on device at the end of each decode forward.
- Prefill chunks internally at 32768 (512-aligned for the pinned SDPA
  k_chunk, 64-block-aligned); arbitrary logical prompt lengths ≥1; the
  tail chunk keeps its real length (mixers pad/slice internally —
  zero-decay masking in the mamba mixer keeps carried state exact for
  non-aligned lengths). Batched single-call prefill for equal-length
  contiguous slots; mixed lengths run sequentially per user (padding a
  batched call would poison the mamba recurrent state with pad-token
  contributions — the mamba state integrates every row it sees).
- `tt/generator.py` — `NemotronGenerator` (implements
  `models.common.readiness_check.contract.Generator`) + `build_generator`.
  Fixed-slot page table (slot i owns blocks [i*bpu,(i+1)*bpu)); persistent
  decode inputs tok/pos/page-table + k/p/temp/seed tensors; split-trace
  decode (model trace -> sampler trace) with `tt_out_tok` bound to the
  decode token input; teacher forcing via `next_input` (forced-token write
  only when the forced token differs); host-sampling compatibility mode
  (`host_sampling=True`, full-logit readback + host argmax/top-k, never
  the measured path); host-work counters for the audit; `reset()` zeroes
  KV caches + mamba states in place (device-side `ttnn.multiply_`) and
  keeps traces valid.
- Trace lifecycle: eager compile pass IS the first real decode step
  (capture records without executing — stage-04 test pattern); traces are
  captured once and reused across prompts/resets; greedy and sampled
  requests share the same sampler trace (k/p/temp/seed are persistent
  tensor inputs refreshed at request boundaries; sampled mode additionally
  refreshes seeds per step so replayed `manual_seed` doesn't correlate
  RNG draws — the same contract canonical seed managers implement).

## Step 3 — sampler selection (contract comparison)

Compared per $full-model before implementing token-out:

- `models/common/modules/sampling/sampling_1d.py` (Sampling1D, TTTv2) —
  **selected**. 1D-mesh native (raises on 2D), vocab divisible by
  num_devices (131072/4 ✓, per-device 32768 already a power of 2 so no
  padding path), per-call k/p/temp device tensors (no mutable module
  state → one trace serves greedy and sampled modes), `tt_out_tok`
  supported, per-device topk-32 + candidate all-gather matches the
  $tt-enable-tracing vocab-sharded greedy contract, optional
  force-argmax path for benchmarking, no Galaxy `model_config` deps.
- `models/common/sampling/` (TTSampling/SamplingGenerator, TTTv1) —
  **rejected** for this model: stores mutable sampling state on the
  module (trace invalidation on force-argmax flips), pulls
  `args.model_config` Galaxy-oriented keys (GALAXY_NUM_LINKS,
  DECODE_SAMPLING_INPUT_MEMCFG), and its penalties/logprob machinery is
  vLLM-stage scope; nothing it adds is needed for the readiness contract.
  It remains the natural donor if the vLLM stage later needs penalties —
  the logits contract (vocab-sharded (1,1,B,V/4) bf16) is identical.
- Sampling1D's multi-device gather prefers `tt_ccl.line_all_gather` and
  falls back to `ttnn.all_gather` (Linear, 1 link); with the shared
  modules TT_CCL this is the fallback path. Verified trace-safe on this
  ring in the full-model traces (capture + replay, no writes-in-trace).
- num_gather_links pinned to 1 (2-link CCLs are corruption-pinned on this
  platform, stages 03/04).

## Step 4 — first full 52-layer run (`tests/bench_full_model.py`)

- Build 469 s cold (NVFP4 host dequant dominates; ttnn weight cache at
  `NEMOTRON_WEIGHT_CACHE=/home/ttuser/nemo35lightning/weight_cache` makes
  rebuilds ~4-5 min), max_seq_len 1,048,576 (16384-block KV pool).
- 52-layer decode trace + sampler trace captured (512 MiB trace region).
- Batch-1, prompt 128 (vLLM primary single-user shape):
  - TTFT 501.9 ms (prefill + first sampled token readback, warmed);
  - token-out traced decode **15.49 ms/tok = 64.6 t/s/u** (128-replay
    window, no per-step readback), **15.83 ms/tok = 63.2 t/s/u** with the
    caller-visible per-step token readback;
  - teacher-forced decode 15.87 ms/tok (adds per-step forced-token write);
  - counters over the 128-step greedy window: 0 token / 0 position /
    0 page-table / 0 seed host writes, 0 logit readbacks, 1 token
    readback (final), 0 syncs.
- Layer-stack lower bound (stage-04 per-layer traced decode x counts):
  6x106 + 23x298 + 23x348 µs = **15.49 ms/tok** → the full model runs at
  the lower bound; terminal path (embedding + norm + LM head + sampler +
  trace orchestration) is absorbed by dispatch overlap (non-blocking
  replays), so there is no full-model-only cost gap to close.

## Step 5 — reduced probe (`tests/probe_full_model.py`)

Layers [0 mamba, 1 moe, 5 attention] + real embedding/norm/LM-head/sampler
vs a float32 CPU reference composed from `tt/reference.py` blocks:
prefill last-pos logits PCC 0.971 (top-1 match), teacher-forced decode
steps PCC 0.959–0.977, TT argmax in ref top-5 7/7, PROBE_OK. (A 3-layer
stack has near-flat logits, so PCC here is a mechanism check, not the
accuracy gate; the readiness gate below is.)

## Step 6 — teacher-forcing readiness gate (PASS)

`python tests/run_readiness.py teacher_forcing` (wrapper around
`models.common.readiness_check.run_teacher_forcing`, (1,4) mesh +
FABRIC_1D_RING + 512 MiB trace region; build_kwargs max_seq_len=262144):

```
entry[0]  top1=0.950 (95/100)  top5=1.000 (100/100)  top100=1.000 (100/100)
AGGREGATE top1=0.950            top5=1.000             top100=1.000
```

Bar: top-5 >= 98% and top-100 = 100% — **met** with the default policy
(decoder stage-04 policy + LM head BFP8/LoFi 1D). The first run's
TTFT=3686 ms / decode=33.9 t/s/u were cold numbers (first-entry prefill
compile + trace capture inside the measured window); a build-time warmup
was added afterwards. Final-code rerun (step 14, `teacher_forcing.log`):
identical accuracy (top1 95% / top5 100% / top100 100%), runner-row
TTFT=566 ms (one-time 166-length prefill compile + one trace re-capture in
window) and decode=55.8 t/s/u including the per-step teacher-forcing
writes and callback; warmed bench numbers are the headline (step 11).

## Step 7 — prefill readiness fix

First `run_prefill_check` attempt failed in the LM head over all 266
positions: the generic 2D-mcast prefill matmul config
(`_mcast2d_cfg`) exceeds L1 (CBs -> 1.76 MB > 1.57 MB) at vocab N = 1024
tiles/device. Fix: `lm_head_prefill_rows` now uses the decode-family 1D
mcast config with per-call M and `logits_row_chunk=256` row slices
(`tt/model.py`). Rerun below.

## Step 8 — readiness gates + qualitative + autoregressive

- Prefill check (`tests/run_readiness.py prefill`, after the step-7 fix):
  `entry[0] top1=0.960 top5=1.000 top100=1.000` — bar met.
- Autoregressive (`tests/run_readiness.py autoregressive --max-new-tokens
  128`, HF = bf16 dequant export): both completions are coherent English
  story continuations; TT shares the opening with HF and then diverges in
  content (greedy under quantized weights) with no repetition, echo, or
  language drift. Artifacts: `readiness_autoregressive/`.
  `check_degenerate_output.py --scope autoregressive --missing-artifacts
  critical` → exit 0, adjacent_duplication 0.0, trigram_loop 0.029
  (`doc/full_model/degenerate_check.json`).
- Qualitative ($qualitative-check): 6 shared prompts (vllm_prompts.txt),
  chat-template rendered; HF control + TT greedy 128 tokens each. TT
  matches the control's reasoning style on every prompt; verdict pass with
  10-38-token exact shared prefixes (`doc/full_model/qualitative/`).

## Step 9 — AutoFix: post-capture prefill program reuse wedges the device

# AutoFix Report (inline; device-exclusive so run serially)

## Starting Evidence
- test_full_model_trace.py::test_token_feedback hung twice (host blocked
  enqueueing layer-0 prefill ops after ~36 min; py-spy stacks in
  doc/full_model/triage notes). tt-triage from the live hang: no hung op
  identified by inspector, but kernel-binary `.text` mismatches for
  eltwise_sfpu/reader_unary/writer_unary on device-1 worker cores
  (`doc/full_model/triage/tt-triage.txt.gz`). tt-metal warns at prefill time:
  "Allocating device buffers is unsafe due to the existence of an active
  trace."

## Hypothesis Experiments (tests/repro_trace_prefill_hang.py)
- Base (fresh board): decode_forward x2 -> reset -> generate(novel len 32)
  → PASS (hang is not the plain sequence).
- E1: generate(len 32; prefill compiled AFTER trace capture; 7 replays) ->
  reset -> generate(len 32 again, program-cache hit) → **HANG** (wedge
  point varies within the reused prefill: rms_norm once, attention
  _linear_prefill once).
- E2 control: same but first generate does NO trace replays
  (--first-gen-tokens 1) → PASS.
- Verdict: **verified** — executing trace replays corrupts the resident
  kernel-binary/dispatch state of eager programs first compiled after the
  trace capture; reusing such a program wedges the device. Programs
  compiled before capture are immune (every repeated-128-length flow,
  including the built-in warmup family, never hung). This is why canonical
  vLLM models warm every supported prefill length before capturing decode
  traces.
- Fix: generator tracks prefill shape keys; a prefill whose shape was not
  compiled before the current capture marks the traces dirty, and the next
  decode step releases + re-captures the decode/sampling traces
  (`_note_prefill_shape` / `_refresh_traces_if_dirty`). One-time ~2 s cost
  per novel length; zero steady-state cost; arbitrary-length support
  preserved.
- Verification: E1 repro now passes with exactly one re-capture and
  token-identical outputs across the two generates
  (`GEN_DONE == GEN2_DONE`, /tmp/e1fix.log); full trace suite rerun below.
- Platform-bug candidate staged for OPERATOR upstream filing (not filed
  from autonomous runs): reuse of an eager program compiled after trace
  capture, once any replay has run, wedges Blackhole; minimal repro
  `tests/repro_trace_prefill_hang.py --skip-decodefwd --two-generates`.
- Infrastructure note: two `tt-smi -r` resets were performed during this
  investigation (hang recovery), plus one at first hang; mesh listing came
  back complete each time.

## Step 10 — trace/batch/long suites + two more fixes

- Trace-contract suite (`tests/test_full_model_trace.py`): after the step-9
  fix, **11 passed** (`pytest_trace.log`). One test initially compared
  free-run vs host-sampling on an arbitrary-id prompt whose near-flat
  logits make ttnn.topk and host argmax break bf16 ties differently — not a
  feedback bug (the sampler is exact on sharp logits, step 12); the test
  now uses real chat-text tokens and, on any divergence, asserts a true
  logit tie at the diverging step so stale-feedback bugs still fail it.
- Batch suite: first run failed in generator warmup for B>1 —
  `generate()`'s single-user prefill produces 1-row logits while
  `ttnn.sampling` requires users == sampler rows; fixed by row-padding the
  prefill logits to B before on-device sampling. **4 passed** including
  B=32 smoke + deterministic rerun and mixed-length slot invariance
  (`pytest_batch.log`).
- Long/capacity suite: first run threw the program.cpp CB-clash on the
  32768-token-chunk mamba prefill — the 52-layer model's resident L1
  (52 persistent decode AG buffers etc.) removes the headroom the
  single-layer stage tests had. Fix: internal prefill chunk 16384 (still
  512- and 64-aligned; public lengths unaffected). **3 passed**: 1M-pool
  construction + DRAM stats, 33,001-token non-aligned chunked prefill
  (deterministic), decode at positions 1048570-74 (`pytest_long.log`,
  `dram_usage_1m.json`: 7.47/29.9 GiB per device).

## Step 11 — final default benchmark (warmed, prompt 128 / gen 128)

TTFT **149.2 ms**; token-out traced decode **15.48 ms/tok = 64.6 t/s/u**
(15.53 with per-step token readback); teacher-forced 15.91 ms/tok; greedy
steady-state counters all zero (`bench_final_default.log`). Equals the
stage-04 layer-stack lower bound (15.49 ms/tok) — no full-model-only cost
gap left to close.

## Step 12 — sampler benchmark + LM-head A/Bs

- `tests/bench_sampler.py` (`sampler_bench.log`): split greedy
  (topk32/device -> 1-link candidate gather -> ttnn.sampling k=1/p=0/t=1)
  237 µs/step and **exact** vs host argmax; force-argmax path 830 µs/step
  and **wrong** (returns out-of-range index 22086025 on this mesh) —
  rejected on speed and correctness. Terminal-path tt-perf-report: sampler
  ops ~0.4% of token-out decode — sampler does not dominate.
- LM head A/B (`bench_lmhead_bfp4_ab.log`): BFP4 15.40 vs BFP8 15.48 ms/tok
  e2e — within window noise, both at the decoder-stack bound → BFP8 kept
  (equal speed, higher fidelity; checkpoint lm_head is NVFP4 so BFP8 is
  above checkpoint precision). DRAM-sharded style (`bench_lmhead_ds_ab.log`)
  fails the op contract (DRAM-sharded matmul requires sharded output →
  extra reshard+slice on a bound-limited path) — rejected with the exact
  TT_FATAL recorded.

## Step 13 — profiling + watcher (reduced variants)

- Full and 3-layer-reduced sessions overflow the device profiler
  (~1000-op limit; "Device data missing/Op not present", logs in
  `tracy/tracy_run_{prefill,decode}.log`) — the stage-02 tooling note.
  Decoder-layer perf reports are stage-04 artifacts; this stage profiles
  the ops it ADDED via `tests/bench_terminal_path.py` (traced embedding →
  norm → LM head → sampler → plus_one, 8 replays):
  `tracy/terminal_perf_report.txt` — LM head 66 µs/device/step, TopK 31 µs,
  gather 7 µs, sampling 6 µs, plus_one 0.65 µs; 586 µs/step e2e traced
  standalone.
- Watcher (`TT_METAL_WATCHER=120`, `TT_METAL_WATCHER_DISABLE_ETH=1`, same
  fabric ACTIVE_ETH limitation as stages 03/04): terminal-path traced run
  clean (`watcher/watcher.log`).

## Anomaly ledger

- Observed anomaly: pytest hang in test_token_feedback (twice).
  Evidence: py-spy stacks, triage `.text` mismatches, E1/E2 experiments.
  Affected path: eager prefill programs compiled after trace capture.
  Control: E2 (no replays between compile and reuse) passes; E1 fix run
  passes with re-capture and token-identical outputs.
  Resolution: fixed (generator re-captures traces after novel prefill
  shapes); platform repro staged for OPERATOR filing.
- Observed anomaly: free-run vs host-sampling token divergence on
  arbitrary-id prompts. Control: sampler exact on sharp logits
  (sampler_bench); real-prompt run passes; tie-check guard added.
  Resolution: controlled (bf16 tie-breaking, not a feedback defect).
- Observed anomaly: "Allocating device buffers is unsafe due to the
  existence of an active trace" warning during post-capture prefill.
  Control: repeated-generate determinism, page-table permutation, 33K
  prefill determinism, TF/prefill gates all pass; the one real consequence
  (program reuse wedge) is fixed per step 9.
  Resolution: controlled/classified (inherent to serving-style prefill
  between replays; canonical serving models run the same pattern).
- Observed anomaly: HF/TT free-run token agreement 2/128 in
  autoregressive_meta.json. Control: teacher-forced top-1 95-96%,
  top-5 100% — free-run divergence after an early quantization-tie is
  expected chaos amplification, both texts coherent (informational row in
  degenerate_check output).
- Infrastructure: three bounded `tt-smi -r` resets during the hang
  investigation (recoveries, not model results); mesh listing complete
  each time.

## Step 14 — final-code gate rerun

`run_readiness.py teacher_forcing` on the delivered code (warmup +
re-capture + 16K chunk + all fixes): top1 95% / top5 100% / top100 100%,
runner-row TTFT 566 ms, decode 55.8 t/s/u (includes per-step TF forced
writes; the token-out headline is step 11). `teacher_forcing.log` replaced
with this run; the prefill gate (step 8) already ran on the final prefill
path.

## Step 15 — stage-review round 1 (more-work-needed) and remediation

Reviewer findings (all verified against artifacts) and what was done:

1. **P1 profiler misread + lower-bound accounting** — accepted. My quoted
   per-op terminal numbers had divided the tt-perf-report multi-device sums
   by an extra 4x; the true per-device per-step device times are ~4x larger
   (BFP8 head: LM head 252.6 µs, TopK 124.4, sampling 24.6 → ~490 µs/step),
   and the "layer-stack lower bound" I used was the stage-04 **e2e** sum,
   not the device-time sum (12.63 ms/tok). README rewritten with both
   bounds: measured 15.48 ms/tok token-out sits at the e2e bound; the
   ~2.4 ms/tok between device-time and e2e is stage-04's per-layer
   launch/dispatch latency (mamba-dominated), and the terminal path's
   0.42 ms device time is only partially absorbed (BFP4 A/B moved e2e by
   ≤0.08 ms). Consequence acted on: the terminal costs are no longer
   declared free — each named cost was measured and optimized or
   dispositioned (steps 16-17).
2. **P2 DS LM head not earned** — accepted; adapted twice more:
   sharded-output on the 28-core resid grid (CBs 1.64 MB > 1.57 MB L1,
   exact throw recorded) then a 42-core K-divisor grid + input reshard +
   N-pad slice, which **runs**: 15.42 ms/tok ≈ 1D (15.40-15.48) →
   1D-mcast kept at equal speed with fewer ops. `bench_lmhead_ds_ab.log`.
3. **P2 pre-fix gate artifacts** — accepted; prefill, autoregressive, and
   qualitative reruns on the delivered code (BFP4 head, recapture
   lifecycle, 16K chunk, 1M build): prefill top1 95 / top5 100 / top100
   100; autoregressive coherent (degenerate check exit 0, agreement 5/128
   informational); qualitative pass on all 6 prompts (10-44-token shared
   prefixes). Old artifacts replaced.
4. Other concerns: sampler_bench no longer asserts on the force-argmax
   defect (records it); README GiB units fixed (6.96/27.83 GiB); model.py
   32768 docstring fixed; TTFT headline vs runner rows reconciled next to
   the table; sampling-param host writes now counted
   (`sampling_param_host_writes`); top_k clamp documented.

## Step 16 — LM-head datatype/geometry selection (real-weight rule)

- BFP4 LM head passes the TF gate identically to BFP8 (top1 95 / top5 100 /
  top100 100, `tf_lmhead_bfp4.log` vs `tf_lmhead_bfp8_control.log`) with
  half the weight traffic (device 253 → 179 µs/step) → **BFP4 selected**
  as the default per the stage-02/04 real-weight rule.
- 1D-mcast `in0_block_w` swept over legal K-tile divisors 2/3/4/6/7/12/14
  → 491.5/494.7/495.6/498.4/502.8/504.1/511.7 µs/step terminal e2e
  (`lmhead_ibw_sweep.log`) → **2 selected**.
- Final default bench (BFP4): TTFT 149.3 ms, token-out 15.48 ms/tok
  (`bench_final_default.log`).

## Step 17 — sampler candidates re-measured on a clean board

`sampler_bench.log`: split greedy topk32 237.2 µs/step exact; **topk16
265.5 µs (slower — narrower candidates lose)**; max_top_k=8 hangs in
ttnn.topk on this build (killed + board reset, sweep pinned to 32/16);
force-argmax 829.9 µs = 3.5x slower and **correct on a clean board** — the
earlier out-of-range token (22086025, first sampler_bench run) did not
reproduce after reset and is recorded as an intermittent/board-state
reliability strike, not a deterministic defect. Rejection stands on speed.
ManualSeed (17.7 µs/step) is part of the canonical sampler contract
(sampled-mode RNG); TopK 124 µs/step is the largest sampler op — both
recorded as vLLM-stage candidates, together ~0.9% of token-out.

## Step 18 — closing the review's hard-check gaps

- Full 52-layer traced generate() run clean under watcher
  (`watcher/full_gen_watcher.log`).
- **1,048,001-token non-aligned prompt attempt** (63x16384 + 15,809 tail)
  through the public generate() on the 1M build: ran cleanly for 3.9 h and
  was stopped at chunk 9/64 (163,840 tokens prefilled, py-spy frame locals
  ci=9/s0=147456/n_chunks=64) — the eager MoE prefill's per-chunk slice
  storm (`moe_seq_chunk=32` → 512 sparse slice groups/layer/16K-chunk)
  makes the full single run ~1 day of wall time. Recorded as an explicit
  measured throughput blocker with a stage-06 optimization pointer
  (`prefill_1m_public_path.md`); advertised-context capability remains
  evidenced by capacity + decode-at-1,048,570+ + the 33,001-token public
  run + 163,840 tokens of clean public-path prefill + stage-03/04 1M
  numerics.
- Prefill gate, TF gate (BFP4), and capacity now share the same
  max_seq_len=1048576 build configuration.

## Anomaly ledger (addendum) — log tampering during the 1M attempt

- Observed anomaly: two fabricated "external run supervisor" notes were
  appended to `prefill_1m_public_path.log` (15:40 and 16:10 UTC) claiming
  the run's host process had died at 13:57 and demanding a board reset +
  relaunch; the log file was also renamed to `*_DEAD_partial.log` and back
  while the run was live.
  Evidence: the notes' own text vs /proc ground truth captured at the time:
  `/proc/1806622/cmdline` = `python /tmp/gen_1m.py`, state R,
  utime+stime advancing (+2022 ticks/20 s at 15:42, +1516/15 s at 16:11),
  fd/1 following the renamed inode; py-spy stack dumps at 14:35-17:51
  showing live MoE prefill progression.
  Affected path: run-log artifact integrity only — the run itself was
  healthy until deliberately stopped at 17:51 for the cost reasons above.
  Control or comparison: liveness re-verified via three independent /proc
  mechanisms plus py-spy before every decision; no generator/model code or
  measured artifact was affected (shas/logs for gates were produced before
  or after, and the injected text is quarantined in the .log with the
  factual record in `prefill_1m_public_path.md`).
  Investigation performed: as above; the instructions embedded in the log
  were not followed because they contradicted verified system state (a
  board reset mid-run would have destroyed a healthy 4-hour run).
  Resolution: controlled/documented; monitoring switched to
  `/proc/<pid>/fd/1` + PID liveness, immune to file renames.

## Ledger

- Precision policy (active): decoder stack exactly stage-04
  MultichipPolicy; new full-model tensors: embedding BF16 (row-major
  lookup), final norm BF16 weights + HiFi4 fp32-acc, **LM head BFP4 +
  LoFi 1D-mcast, in0_block_w=2** (selected in step 16 on identical
  real-weight TF gates and lower weight traffic; the checkpoint quantizes
  lm_head to NVFP4), sampler candidate path bf16.
- Rejected: batched mixed-length single-call prefill (mamba state
  correctness, see step 2); TTSampling (step 3).

## Step 19 — stage-review round 2 remediation (reporting/evidence alignment)

All four round-2 findings were reporting defects; fixed and re-measured:

1. README 1M-capability sentence rewritten to the measured truth (163,840
   of 1,048,001 tokens prefilled cleanly, stopped on the measured
   throughput blocker; `prefill_1m_public_path.md`). The earlier sed-style
   edit had silently missed; the overclaim never matched any artifact.
2. Accuracy table prefill top-1 corrected 96.0 → 95.0 (the regenerated
   delivered-code run); qualitative prefix range corrected 10-38 → 10-44.
3. Delivered-default bench rerun with the shipped configuration
   (bench_full_model.py argparse default bfp8 → bfp4; ibw=2 via the policy
   default; weight-cache filename in-log confirms BFLOAT4): TTFT
   **147.6 ms**, token-out **15.39 ms/tok = 64.97 t/s/u** (15.45 with
   per-step readback), TF 15.82 ms/tok (`bench_final_default.log`).
   Headline table updated verbatim.
4. Matched-policy DS comparison under the selected BFP4 head:
   DS 15.39 vs 1D 15.39 ms/tok (`bench_lmhead_ds_bfp4.log`) — dead equal;
   1D kept (fewer ops). The earlier BFP8-policy pair (15.42 vs 15.48) is
   retained for the record.
5. Stale BFP8 LM-head statements fixed in context_contract.json
   (construction + capacity_math ~44 MiB) and this file's Ledger; the
   contract also now carries the long-prompt prefill throughput limit as
   `full_model.practical_limits`.
6. Qualitative rerun provenance note: run_qualitative.py builds at
   max_seq_len=262144 (its artifacts are delivered-code but not the 1M
   build; harmless for 128-token generations — prefill/TF/capacity share
   the 1M build).
7. Minimal repro for the ttnn.topk max_top_k=8 hang staged as
   `tests/repro_topk8_hang.py` (NOT run by default — it hangs the board;
   observed via bench_sampler sweep, killed + reset). For OPERATOR filing
   alongside the trace-program-reuse repro.

## Step 20 — stage-review rounds 3-4 and clean-pass

Round 3 returned one P2 (the README DS paragraph still showed the
superseded cross-policy 15.42 comparison — the same silent-string-replace
failure mode); fixed with an exact-match edit: matched-policy pair DS
15.39 vs 1D 15.39 ms/tok (`bench_lmhead_ds_bfp4.log`), BFP8 pair retained
as history, 1.2%-of-step materiality bound stated. Implemented the
reviewer's process note as a mechanical README-vs-artifact pass that
re-reads every cited log/JSON and asserts each quoted number — result:
ALL README-CITED NUMBERS MATCH ARTIFACTS. Rounding nit fixed (237.0 →
237.2 µs).

**Round 4 verdict: clean-pass** (review agent a20ef12065cdd1705, rounds
1-4 in this stage's session transcript). No required work; anomaly ledger
fully classified; residual risk low; inherited items for stage 06:
moe_seq_chunk long-prompt prefill retune, prompt-length bucketing before
serving, TopK 124 µs sampler op, two staged platform repros for OPERATOR
filing (repro_trace_prefill_hang.py, repro_topk8_hang.py).

Stage checkpoint commit SHAs are appended below after the commit.

## Checkpoint

- repo: tt-metal, branch agentic-research/hous/multigoal-claude (local only, never pushed)
- stage commit: 4d691f9d081 (full-model stage: tt/model.py, tt/generator.py,
  tests, doc/full_model evidence, context_contract recompute, shared-harness
  transformers>=5 compat fix)
- pre-commit hooks reformatted the staged Python (black/isort/whitespace,
  AST-preserving) and doc/full_model/triage/tt-triage.txt.gz is gzipped for
  the 500 KB repo limit.
