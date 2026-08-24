# Stage Review

Verdict: more-work-needed

## Required Work

- P1: No runnable 43-layer full model exists on the target mesh.
  Evidence: `tt/model.py:392-401` intentionally raises
  `FullModelCapacityError` for every production construction before checkpoint
  loading or device allocation. The raw selected-layout audit in
  `../multichip_decoder/capacity_weights.csv` assigns
  38,956,695,552 bytes/device to routed-expert BFP4 weights alone, exceeding
  the 33,910,295,552-byte usable p300c budget before shared/dense weights,
  RoPE, cache, terminal tensors, activations, sampling, trace, or scratch.
  Independently recomposing the checked full-context rows gives
  53,167,682,048 decoder-weight bytes + 4,252,943,904 cache bytes +
  45,545,632 decode-constant bytes + 531,898,368 terminal bytes =
  57,998,069,952 bytes/device, 24,087,774,400 bytes over budget. At the
  implementation's minimum cache allocation the lower bound is still
  53,749,321,312 bytes/device, 19,839,025,760 bytes over.
  Why this matters: The goal requires `model.py` and `generator.py` to
  implement and execute the complete HF autoregressive path. A constructor
  whose only production result is a capacity exception is an honest failure
  mode, not a completed full-model implementation.
  Required next step: provide an allowed physical/residency route that can
  retain the exact checkpoint and selected decoder contract, then construct
  and validate all 43 layers. On the present four p300c devices, the inspected
  AutoDebug/AutoFix evidence correctly refutes context reduction, duplicate
  removal, complete RoPE removal, EP4 in place of TP4, REAP, MLX 2.4-bit,
  BFP2, and host/layer streaming as either insufficient or contract-changing.
  This is a genuine hard physical limit under the stated constraints, not an
  accounting bug. More devices or a user-approved, separately qualified
  residency/precision/model change is required.

- P1: All complete-model acceptance evidence is missing.
  Evidence: `README.md`, `work_log.md`, and
  `../context_contract.json::full_model_plan.validation_status` explicitly
  mark full-model prefill/decode top-k, qualitative output, trace performance,
  TTFT, and token-out throughput as not run. There is no complete-model
  `run_prefill_check`, `run_teacher_forcing`, or `run_autoregressive` artifact;
  no HF/TT completion text to inspect; no batch-1 prompt-128/generate-128 TTFT
  or traced teacher-forcing/token-out metric; no full-stack fallback/watcher
  result; no layer-stack lower-bound comparison; and no reduced full-model
  `tt-perf-report` containing embedding, terminal norm, LM head, and sampling.
  The only passed device artifact, `probe_layer0_seq5_retry10_20260823.json`,
  uses one layer, a five-token prompt, context 129, batch 1, and two decode
  replays. The 31 passing host tests were independently rerun, but many of the
  new full-model tests inspect source strings and cannot replace end-to-end
  execution.
  Why this matters: The required top-5 >=98% / top-100 =100% bars, free-running
  feedback correctness, text quality, determinism, mixed/non-aligned prompts,
  batch behavior, runtime fallback audit, trace safety, sampler dominance, and
  performance are properties of the complete stack. Representative layer-0
  evidence cannot establish them.
  Required next step: after resolving residency, run the exact full-model gates
  on real weights and the selected 4x1 multichip graph, including batch >1 and
  non-aligned/near-boundary prompts, and retain raw outputs and profiler data.
  Fix any top-k, qualitative, trace, cache, or sampling findings before review.

- P1: The required fresh 100-token AIME24 HF reference was not generated.
  Evidence: `aime24_reference_status.json` correctly records the official
  `encoding/encoding_dsv4.py::encode_messages` prompt format, revision,
  prompt hashes, and a 135-token rendered prompt, but `completion` is `null`
  and status is `blocked-no-supported-hf-runtime`. The official checkpoint's
  `inference/generate.py` hard-codes CUDA, and this host has no documented
  supported NVIDIA runtime, so the blocker is credible; it remains an unfilled
  goal requirement.
  Why this matters: There is no HF control for top-100 teacher forcing or for
  the requested coherence, repetition, wrong-language, and early-divergence
  comparison. Prompt metadata alone is not a reference completion.
  Required next step: generate the exact 100-token reference in a supported
  environment using the recorded official checkpoint revision/tokenizer and
  encoder, store token IDs plus top-100 rows and decoded output, then run and
  inspect the TT comparison on the same prompt.

- P2: The machine-readable context contract conflates inherited decoder
  capability with full-model support.
  Evidence: `../context_contract.json` declares `stage: "full-model"`, top-level
  `supported_context` of prefill 8,192/decode 1,048,576, and top-level
  `largest_tested` at those decoder limits, while
  `full_model_plan.status` is `blocked-hard-physical-limit` and every full-model
  gate is unrun. The prose README disclaims a runnable full model, but consumers
  of the top-level fields do not receive that distinction.
  Why this matters: A downstream repo-local pipeline can interpret these fields
  as a tested full-model capability even though the production constructor
  always rejects. This is a capability-contract contradiction.
  Required next step: preserve the inherited decoder values in an explicitly
  named decoder-evidence section while making the full-model runnable/tested
  status unambiguous in the canonical top-level schema. Do not silently lower
  the HF context; represent that no 43-layer context is runnable on this target
  until residency is resolved.

- P2: The reduced changed-page-table trace check changes only an unused mapping.
  Evidence: `tests/run_full_model_probe.py:143-149` names the version
  `unused-tail-swap` and swaps the last two entries of layer 0's five-page
  table. Retry10 decodes at positions 5 and 6, so the consumed logical page is
  page 0, not either swapped tail page. The artifact proves eight in-place
  metadata copies, stable buffer addresses, and no recapture, but it cannot
  prove that replayed model work observes a changed mapping. Tokens also change
  because token and position advance, so they are not a page-table control.
  Why this matters: A stale captured page-table binding could still pass this
  artifact. The split-sampling trace contract requires actual changed and
  unchanged page-table behavior, not only successful writes to unused entries.
  Required next step: in the smallest safe repro, change a page-table entry
  consumed by the next replay and verify the expected physical cache read/write
  or logits against an eager/oracle control, while retaining the stable-address
  and zero-copy unchanged case. Repeat on the complete model when residency is
  available.

## Other Concerns

- `Generator.generate_token_ids` exercises only one prompt/slot at a time.
  `prepare_prefill` has mixed-length/fixed-slot plumbing, but no real batch >1
  full-path artifact validates embedding, per-slot cache isolation, decode,
  sampling, inactive rows, or output formatting.
- The reduced probe establishes semantic greedy equality for one prefill token
  (both paths choose token 126264), separate model/sampler trace capture, stable
  token/position/page-table addresses, exact positions `[5,6,7]`, zero
  host-logit reads and feedback writes during replay, zero table copies for the
  unchanged replay, and eight copies for the changed replay. It does not measure
  sampler cost or prove the LM-head/sampler boundary is non-dominant.
- The full-model stage has no local checkpoint commit. This is correct while
  the verdict is not clean-pass, but the goal's commit/SHA requirement remains
  open if the stage later becomes complete. The live worktree also contains
  unrelated untracked paths, so a future checkpoint commit must isolate only
  stage-owned changes.

## Hard-Check Gaps

- No full 43-layer construction, prefill, repeated decode, or reset test.
- No prefill/decode top-1, top-5, and top-100 result on the complete model.
- No fresh AIME24 100-token HF completion/top-100 tensor and no TT completion.
- No shared qualitative suite or degenerate-output-check artifact.
- No complete-model deterministic greedy repeat or batch-position
  reproducibility result.
- No complete-model non-aligned long prompt near the supported boundary.
- No complete-model mixed prompt, inactive-row, or batch >1 result (up to 32).
- No complete split-sampling trace proof, changed-page semantic control,
  trace-loop counter audit, or sampler-mode alternation.
- No reduced-full-model `tt-perf-report`, complete-model TTFT, teacher-forcing
  decode latency, token-out latency/t/s/u, or sampler-dominance comparison.
- No complete-model fallback/watcher/runtime-integrity evidence.
- Hardware recovery prose does not preserve exact bounded `tt-smi` exit status
  or standalone post-reset mesh-smoke artifacts as requested by
  `$tt-device-usage`; the later successful retry does at least prove the 4x1
  mesh subsequently opened, executed, and closed.

## Anomaly Ledger

- Observed anomaly: the preserved-policy full stack cannot fit target DRAM.
  Evidence: routed-expert BFP4 weights alone are 38,956,695,552 bytes/device
  versus 33,910,295,552 usable; the complete lower bound is
  57,998,069,952 bytes/device and remains 53,749,321,312 at minimum cache.
  Affected path: every production `DeepSeekV4FlashModel.from_checkpoint` and
  `build_generator` call.
  Control or comparison: removing all current RoPE and every duplicate selected
  layout still leaves 44,843,243,712 decoder bytes/device before terminal and
  runtime; AutoFix independently rechecked aliases, terminal accounting,
  TP/EP alternatives, and local checkpoint variants.
  Likely subsystem: hard physical DRAM residency under four-rank BFP4 TP.
  Investigation performed: inspected source formulas, rectangular capacity
  CSV, context contract, checkpoint footprint, `AUTODEBUG.md`, and
  `AUTOFIX.md`; recomposed all reported byte totals.
  Resolution: more-work-needed; genuine hard physical limit under the current
  user contract.

- Observed anomaly: five reduced-probe launches failed during device-0 firmware
  initialization before model work.
  Evidence: the initial, retry2, retry4, retry7, and retry9 JSON artifacts all
  contain the firmware initializer failure; the work log records serialized
  list/reset/list recovery.
  Affected path: device lifecycle before TTNN model execution.
  Control or comparison: retry10 subsequently opened the same four-device mesh,
  built the real layer-0 wrapper, ran prefill/two traces, and closed cleanly.
  Likely subsystem: active-Ethernet firmware startup lifecycle, not model math.
  Investigation performed: bounded serialized reset/visibility recovery was
  reported between attempts; no concurrent reviewer hardware work was run.
  Resolution: controlled for the reduced probe; recovery artifact detail remains
  a hard-check gap and this does not address full-model residency.

- Observed anomaly: the reduced wrapper success required fixes for embedding
  gather rank, sampler output orientation, capture-state restore, omitted page
  version semantics, rank-local metadata copies, and row-LUT orientation.
  Evidence: failed probe artifacts through retry8 and the corresponding source
  changes; retry10 passes with the expected `[1,1,1,32]` token buffer and
  `[1,rows]` LUT.
  Affected path: reduced full-model wrapper and split-sampling trace plumbing.
  Control or comparison: retry10 plus the 31-test host suite.
  Likely subsystem: wrapper shape/state contracts outside the inherited
  decoder.
  Investigation performed: each observed failure was isolated and repaired;
  retry10 exercised both traces twice.
  Resolution: fixed for the narrow layer-0/batch-1/context-129 probe; complete
  model and changed-page semantic validation remain more-work-needed.

- Observed anomaly: top-level full-model context fields claim inherited
  decoder limits despite no runnable full model.
  Evidence: `stage`, `supported_context`, `largest_tested`, and
  `full_model_plan.status` in `../context_contract.json` contradict at the
  machine-readable top level; only prose explains the distinction.
  Affected path: downstream autoport stage/capability discovery.
  Control or comparison: full-model README correctly labels all complete-model
  metrics unavailable and avoids claiming readiness.
  Likely subsystem: context-contract schema/status ownership.
  Investigation performed: compared the previous multichip evidence section to
  the newly added full-model plan and production capacity gate.
  Resolution: more-work-needed.

## Scope Inspected

- Goal/skill paths: the supplied full-model goal contract;
  `.agents/skills/{stage-review,full-model,tt-device-usage,tt-enable-tracing,qualitative-check}/SKILL.md`.
- Artifact paths: autoport `README.md`; `doc/context_contract.json`;
  `doc/full_model/{README.md,work_log.md,AUTOFIX.md,aime24_reference_status.json,probe_layer0_seq5*.json}`;
  checkout-root `AUTODEBUG.md`; original selected decoder
  `doc/multichip_decoder/{README.md,work_log.md,STAGE_REVIEW.md,capacity_weights.csv}`
  plus context-linked selected-run evidence.
- Code paths: `tt/{model.py,generator.py,__init__.py,multichip_decoder.py}`;
  `tests/{test_full_model.py,run_full_model_probe.py,run_full_model_readiness.py,test_multichip_decoder.py}`;
  both common sampling implementations; common embedding and LM-head modules;
  official checkpoint `inference/model.py`, `inference/generate.py`, and README.
- Branch/snapshot: live worktree on
  `deepseek-v4-flash-0731-quietbox2`, starting/current reviewed HEAD
  `2b1c7715301c57a555bf6ec5d080a515dae18b9c`; stage files are not committed.
- Commands run: read-only `git status/diff/show`, `rg`, `sed`, `find`, `jq`,
  CSV/checkpoint-size arithmetic, and
  `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=build_Release ./python_env/bin/pytest -q -p no:cacheprovider .../test_full_model.py .../test_multichip_decoder.py`
  (31 passed in 5.69 s, followed by known nanobind process-exit leak warnings).
  No TT device was opened, reset, profiled, or otherwise touched by this review.

## Residual Risk

- Terminal embedding, exact FP32 hyper-head collapse, final norm, vocab-sharded
  LM head, all-layer sequencing, and full cache ownership are plausible from
  source comparison with the official implementation but have never executed
  together. Static source-string assertions do not establish numerical
  correctness.
- Retry10 covers only sliding-attention layer 0. It does not exercise the CSA
  and HCA layer kinds through the new full-model terminal/sampler trace path.
- The 23-layer value in the context contract is an arithmetic residency upper
  bound, not a measured runnable maximum; it excludes activation, sampler,
  trace, scratch, and allocator slack and must not be advertised as a supported
  reduced model.
- Until a viable residency route exists, no evidence can establish that the
  canonical sampler is non-dominant, that free-running text is coherent, or
  that the complete trace remains address- and state-stable across 43 layers.
