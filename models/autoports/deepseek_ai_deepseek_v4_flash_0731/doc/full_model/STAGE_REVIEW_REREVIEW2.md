# Stage Review Rereview 2

Verdict: more-work-needed

## Resolution Mapping

- Open: no runnable preserved-policy 43-layer full model exists on the target
  four-p300c mesh. The independently established residency figures remain
  internally consistent and are not reopened by this review.
- Open: all complete-TT correctness, qualitative, trace, batch/context,
  runtime-integrity, profiler, TTFT, and token-out performance gates remain
  unrun.
- Not closed: a structurally complete 100-token AIME24 CPU artifact now exists,
  but the CPU kernel translation is not faithful to the official inference
  kernel at two material numerical boundaries. It is therefore not yet an
  acceptable official HF/checkpoint control.
- Closed: schema-v3 `../context_contract.json` cleanly separates null
  full-model support/tested fields from inherited decoder-only
  8,192/1,048,576-token evidence.
- Closed: `probe_layer0_seq31_semantic_page_retry_20260823.json` proves a
  consumed page-table mapping changed the physical cache row observed by the
  captured reduced model.

## Required Work

- P1: The preserved-policy complete model still cannot be constructed on the
  target mesh.
  Evidence: production construction remains capacity-gated. The established
  lower bound is 57,998,069,952 bytes/device at the advertised decode context
  versus 33,910,295,552 usable bytes/device, and 53,749,321,312 bytes/device at
  minimum cache allocation. The minimum-cache deficit is 19,839,025,760
  bytes/device. The full routed-expert BFP4 residency alone exceeds usable
  per-rank DRAM. Schema-v3 correctly reports `full_model_runnable: false` and
  null full-model supported/tested context.
  Why this matters: `tt/model.py` and `tt/generator.py` express an intended
  path, but every production construction rejects before checkpoint/device
  work. No 43-layer HF-equivalent TT model can run under the current exact
  model, TP4 decoder, dtype, all-resident, and four-p300c contract.
  Required next step: provide sufficient hardware or obtain an explicit user
  authorization for a separately qualified residency/parallelism/precision
  contract change, then construct and validate all 43 layers. Context
  reduction is not a remedy and must not be advertised as one.

- P1: Complete-model TT acceptance evidence remains absent.
  Evidence: the full-model README and context contract still mark complete
  prefill/decode top-k, TT qualitative output, complete split-sampling trace,
  TTFT, teacher-forcing/token-out throughput, sampler cost, reduced-full-model
  profiler, batch/mixed-prompt behavior, and full-stack fallback/watcher checks
  as not run. The strongest real-device result remains a one-layer, batch-1,
  two-replay probe; the new CPU control cannot substitute for a TT execution.
  Why this matters: top-5 >=98% / top-100 =100%, free-running token feedback,
  all-layer cache state, determinism, batch isolation, trace safety, output
  quality, and terminal/sampler cost are complete-stack properties.
  Required next step: after residency is resolved, run the exact complete-model
  prefill, teacher-forcing, autoregressive, shared qualitative, non-aligned and
  mixed-prompt, batch >1, split-sampling trace, runtime-integrity, and
  performance gates on real weights. Retain the raw outputs and profiler data
  and repair any failure before another review.

- P1: The new CPU runner does not faithfully reproduce the official FP4-QAT
  and sparse-attention kernels, so its 100-token/top-100 artifact must be
  regenerated after repair.
  Evidence: official `inference/kernel.py:165-181` narrows normalized values
  with `T.Cast(FP4, ...)`, whose E2M1/OCP default is round-to-nearest-even.
  `tests/run_hf_reference_cpu.py:96-99` instead uses `torch.bucketize` with its
  default left-boundary behavior and therefore rounds every exact midpoint to
  the lower-magnitude level. With a scale-one block, the runner maps normalized
  `0.75 -> 0.5`, `1.75 -> 1.5`, and `3.5 -> 3.0`; RNE maps them to `1.0`,
  `2.0`, and `4.0`. A deterministic random-BF16 stress comparison found 663 of
  131,072 in-place outputs different from an RNE E2M1 reference, with maximum
  absolute difference 0.5. The installed PyTorch OCP E2M1 reference implements
  the tie-to-even mantissa correction in
  `python_env/lib/python3.12/site-packages/torch/testing/_internal/common_quantized.py:336-345`.

  The sparse-attention translation is also not literal. Official
  `inference/kernel.py:340-343` copies FP32 exponentials to a BF16
  `acc_s_cast` before the value GEMM; CPU
  `run_hf_reference_cpu.py:195` multiplies FP32 `exp_scores` by FP32-converted
  values. A fixed random probe differed in 174 of 640 BF16 output elements
  from the official-intermediate-precision expression, with max absolute
  difference 0.0078125. `run_self_test()` neither calls `fp4_act_quant` nor
  compares sparse-attention values; it checks sparse shape/finiteness only.
  The focused CPU-vs-TT comparisons use layer 0, whose compression ratio is
  zero, so they do not exercise the FP4 indexer path. A reduced four-layer CPU
  run exercises it but has no official CUDA/TileLang or other independent
  numerical oracle.

  Why this matters: ratio-4 layers use FP4 activation QAT in the indexer, and
  sparse attention is used throughout the accepted 43-layer run. The artifact
  is internally self-consistent with the runner, but its 100 top-100 rows were
  produced by a numerically different graph. Consequently
  `aime24_reference_status.json::status = "complete"` and the READMEs' claim
  that this is a literal, complete official control are unsupported.
  Required next step: implement E2M1 RNE including midpoint tests, reproduce
  the official BF16 attention-probability cast (or establish an official
  differential tolerance and classify the alternate precision explicitly),
  and add value-based differential tests for every translated kernel against
  the official CUDA/TileLang path in a supported environment. Then regenerate
  the 43-layer 100-token artifact, status SHA/metadata, documentation, and the
  reduced CPU-vs-TT linkage. Do not reuse the present top-100 rows unless the
  corrected run independently reproduces them.

## Other Concerns

- Prompt and artifact bookkeeping are sound at their stated scope. Independent
  reconstruction through official `encoding_dsv4.py::encode_messages` in
  thinking/low mode reproduced the exact 569-character, 135-token
  `doc.problem` prompt, text SHA256
  `52438b2f97e283d9268ceda6497821ca6eaa175a9ee7ac656cf63f1a866a2d32`,
  and little-endian-int64 token SHA256
  `e6d9282afa3edd84b399c3d83250bc95bb016628b71b2f6bac055ec33d76185d`.
  The artifact has exactly 100 completion tokens, 100 rows of 100 distinct
  token IDs, greedy token equal to row top-1 at every step, 100 distinct rows,
  and exact tokenizer decode. Its SHA256 matches the status file.
- Current checkpoint provenance can be independently recovered: all 74 local
  Hugging Face download metadata files name revision
  `7872f01b1d1fe23eabc4c98b48bffcef5a386062`, and the Git blob IDs of the
  official model, kernel, inference config, encoder, tokenizer, and weight
  index match their metadata. However, `_checkpoint_revision()` at runner
  lines 396-401 reads a hard-coded cache-ref path unrelated to its
  `--checkpoint` argument. The current default artifact happens to match, but
  the utility can mislabel a different local checkpoint. Bind revision/source
  hashes to the supplied checkpoint in a future repair.
- The completion is coherent English without mechanical repetition,
  wrong-language drift, or control-token leakage. Ending mid-restatement at
  `Find` without reaching answer 204 is a property of the fixed 100-token HF
  window, not TT evidence and not by itself an anomaly.
- The 32 passing host/static tests and passing CPU self-test are useful wiring
  checks. They do not validate the faulty kernel boundaries or any complete TT
  path. The nanobind process-exit leak diagnostics remain after pytest success.
- The stage-owned work remains uncommitted in a live dirty worktree. This is
  appropriate while the verdict is not clean-pass; a future checkpoint commit
  must isolate stage files from unrelated changes.

## Hard-Check Gaps

- No runnable 43-layer TT construction, prefill, repeated decode, or reset.
- No complete-model prefill/decode top-1, top-5, and top-100 result.
- No complete-model TT AIME24 completion, HF-vs-TT divergence review, shared
  qualitative suite, or autoregressive degeneracy check.
- No complete-model deterministic repeat, batch-position reproducibility,
  mixed/inactive-slot coverage, batch >1 coverage, or long non-aligned prompt.
- No complete split-sampling trace proof, sampler-mode alternation, or
  trace-loop host-work counter audit.
- No reduced-full-model `tt-perf-report`, complete TTFT, teacher-forcing
  latency, token-out latency/t/s/u, layer-stack lower-bound comparison, or
  sampler-dominance measurement.
- No complete-model fallback/watcher/runtime-integrity artifact.
- No official-kernel differential oracle covering the CPU FP4-QAT,
  sparse-attention, FP8/FP4 GEMM, Sinkhorn, and Hadamard translations. The
  current self-test is largely self-referential for FP4 unpack/GEMM and only
  invariant-based for several other kernels.

## Anomaly Ledger

- Observed anomaly: the preserved-policy full stack exceeds target DRAM.
  Evidence: established lower bounds of 57,998,069,952 bytes/device at full
  context and 53,749,321,312 at minimum cache versus 33,910,295,552 usable.
  Affected path: every production full-model construction and downstream TT
  acceptance gate.
  Control or comparison: prior independent accounting and AutoFix refutations
  cover aliasing, context reduction, duplicate removal, RoPE removal, TP4/EP4,
  and local alternate checkpoints/policies.
  Likely subsystem: hard physical all-resident per-rank DRAM capacity.
  Investigation performed: confirmed the production preflight, schema-v3
  status, and documentation still use the independently established figures;
  did not repeat or weaken the prior residency audit.
  Resolution: more-work-needed under the original contract.

- Observed anomaly: CPU FP4 activation QAT rounds exact E2M1 midpoints
  downward rather than to nearest even.
  Evidence: runner bucketization at lines 96-99; explicit scale-one midpoint
  probe; 663/131,072 mismatches against RNE on deterministic random BF16 data.
  Affected path: ratio-4 indexer query/compressor QAT in the 43-layer CPU
  control and any future artifact from this runner.
  Control or comparison: official `T.Cast(FP4, ...)`, the installed OCP E2M1
  reference, and exact midpoint expectations.
  Likely subsystem: CPU custom-kernel translation.
  Investigation performed: compared source formulas and ran focused host-only
  midpoint/random probes. The built-in self-test passes because it never calls
  `fp4_act_quant`.
  Resolution: more-work-needed; repair and regenerate the reference.

- Observed anomaly: CPU sparse attention omits the official BF16
  probability/value-GEMM boundary.
  Evidence: official `acc_s_cast` at kernel lines 340-343 versus FP32
  `exp_scores` at runner line 195; focused host probe differed in 174/640 BF16
  elements, max absolute 0.0078125.
  Affected path: all sparse-attention layers in the CPU control.
  Control or comparison: an otherwise identical expression with the explicit
  BF16 cast.
  Likely subsystem: CPU custom-kernel intermediate-precision translation.
  Investigation performed: static source comparison and focused host-only
  numerical probe.
  Resolution: more-work-needed as part of reference repair/parity validation.

- Observed anomaly: prior top-level full-model context fields conflated
  inherited decoder evidence with runnable full-model support.
  Evidence: schema-v3 now has null full-model supported/tested fields and an
  explicit decoder-only evidence section.
  Affected path: machine-readable capability discovery.
  Control or comparison: focused schema regression assertions passed.
  Likely subsystem: capability-schema ownership.
  Investigation performed: re-read the complete current contract and tests.
  Resolution: fixed.

- Observed anomaly: prior changed-page trace evidence modified an unused page.
  Evidence: the current 31-token probe remaps consumed logical page 1 from
  physical row 32 to 128; the old row remains unchanged and the new row
  changes during replay with stable addresses and no recapture.
  Affected path: reduced captured-model page-table visibility.
  Control or comparison: unchanged replay has zero metadata copies; changed
  replay has eight rank-local copies and a physically distinct write.
  Likely subsystem: persistent page-table/row-LUT trace input.
  Investigation performed: re-derived the runner calculations and raw JSON.
  Resolution: fixed at the reduced layer-0 scope.

## Scope Inspected

- Goal/skill paths: original full-model completion contract as represented by
  `.agents/skills/full-model/SKILL.md`; `.agents/skills/stage-review/SKILL.md`;
  `.agents/skills/qualitative-check/SKILL.md`.
- Artifact paths: autoport `README.md`; `doc/context_contract.json`;
  `doc/full_model/{README.md,work_log.md,AUTOFIX.md,STAGE_REVIEW.md,STAGE_REVIEW_REREVIEW.md,aime24_reference_status.json,aime24_hf_reference_100_cpu.json,probe_layer0_seq5_retry10_20260823.json,probe_layer0_seq31_semantic_page_retry_20260823.json}`;
  local HF download metadata and prompt source.
- Code paths: `tests/{run_hf_reference_cpu.py,test_full_model.py,run_full_model_probe.py,run_full_model_readiness.py}`;
  `tt/{model.py,generator.py}`; official checkpoint
  `inference/{model.py,kernel.py,convert.py,config.json}` and
  `encoding/encoding_dsv4.py`; installed PyTorch OCP E2M1 reference helper.
- Branch/snapshot: live worktree on
  `deepseek-v4-flash-0731-quietbox2`, HEAD
  `2b1c7715301c57a555bf6ec5d080a515dae18b9c`; stage files are uncommitted.
- Commands run: read-only `git status/rev-parse`, `rg`, `sed`, `nl`, `find`,
  `stat`, `readlink`, `jq`, `sha256sum`, `git hash-object`, prompt/token/hash and
  top-100 reconstruction, checkpoint-download-metadata comparison, focused
  FP4 midpoint/random and sparse-attention precision probes,
  `run_hf_reference_cpu.py --self-test` (passed), and host/static pytest for
  `test_full_model.py` plus `test_multichip_decoder.py` (32 passed in 5.91 s,
  followed by known nanobind exit-leak diagnostics). No TT device was opened,
  reset, queried, reserved, profiled, or otherwise touched.

## Residual Risk

- Correcting the CPU numerical graph can change any or all completion and
  top-100 rows; structural checks and coherent text do not predict whether the
  current artifact will reproduce.
- Even after a faithful HF control is regenerated, all complete-TT evidence
  remains unavailable until the physical residency contract changes.
- The reduced TT probe covers only sliding-attention layer 0. It does not
  validate ratio-4 FP4 indexer behavior, ratio-128 compression, learned
  routing, all-layer HC accumulation, terminal norm/LM head, or long
  autoregressive feedback in one stack.
- The complete model, terminal path, batch behavior, and token-out performance
  remain statically plausible but unexecuted.
