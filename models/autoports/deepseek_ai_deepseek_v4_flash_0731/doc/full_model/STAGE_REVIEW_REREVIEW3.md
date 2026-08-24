# Stage Review Rereview 3

Verdict: more-work-needed

REREVIEW2's CPU-reference P1 is **not closed**. Its two diagnosed numerical
bugs, artifact-freshness/provenance issue, corrected reduced CPU-vs-TT linkage,
documentation, and host/static regressions are now repaired and independently
verified. However, REREVIEW2 also explicitly required value-based comparisons
of every translated kernel against the official CUDA/TileLang implementation;
that evidence remains absent. Hard residency and all complete-model TT gates
also remain open under the original goal.

## Required Work

- P1: The official CUDA/TileLang all-kernel differential required by
  REREVIEW2 remains missing.
  Evidence: the strengthened host self-test now exercises E2M1 midpoints,
  signed zero, packed negative-zero unpacking, and sparse-attention output
  values. Independent host probes in this review found 0/131,072 E2M1
  mismatches against PyTorch's OCP E2M1 converter and 0/1,280 sparse outputs
  different from the literal BF16 probability-boundary expression; the old
  FP32-probability graph differed in 373/1,280 outputs. Exhaustive comparison
  over all 32,641 nonnegative finite BF16 amax values found zero scale
  differences from the official float32 multiply/bit-ceil formula for both
  FP4 and rounded FP8. These results validate the repaired boundaries, but no
  retained artifact executes the official CUDA/TileLang activation-QAT,
  sparse-attention, FP8 GEMM, FP4 GEMM, Sinkhorn, and Hadamard paths against
  the CPU translations. The FP8/FP4 GEMM self-tests derive their expectations
  from the same CPU dequantization helpers, while Sinkhorn and Hadamard are
  checked by invariants.
  Why this matters: REREVIEW2 explicitly made official-path value
  differentials part of accepting the CPU utility as the exact official
  checkpoint control. Repairing the two already-discovered mismatches does not
  prove that no other translation boundary differs, particularly where the
  status already disclaims bit-identical CPU/TileLang GEMM reduction order.
  Required next step: run and retain focused official CUDA/TileLang-versus-CPU
  differential artifacts in a supported environment for every translated
  kernel, using an evidence-backed tolerance where exact equality is not the
  official contract. Alternatively, narrow the artifact's classification so
  it is not claimed as the official numerical control.

- P1: The preserved-policy complete model remains physically nonresident on
  the target four-p300c mesh.
  Evidence: the independently established lower bound remains
  57,998,069,952 bytes/device at the advertised decode context and
  53,749,321,312 bytes/device at minimum cache allocation, versus
  33,910,295,552 usable bytes/device. The minimum-cache deficit is
  19,839,025,760 bytes/device. Schema v3 correctly leaves full-model
  supported/tested context null and does not promote inherited decoder-only
  8,192/1,048,576-token evidence to full-model support.
  Why this matters: no preserved-policy, all-resident 43-layer model can be
  constructed, so the full-model goal is not complete.
  Required next step: provide sufficient hardware or obtain explicit user
  authorization for a separately qualified residency/parallelism/precision
  change. Context reduction is not a remedy for the weight-only deficit.

- P1: Complete-model TT acceptance evidence remains absent.
  Evidence: complete-model prefill/decode top-k, TT qualitative generation,
  repeated/batched/cache correctness, split-sampling trace, runtime integrity,
  reduced-full-model profiler, TTFT, teacher-forcing, and token-out throughput
  are still marked not run. The strongest device result remains a reduced
  layer-0 probe and cannot substitute for a 43-layer execution.
  Why this matters: these are required complete-stack correctness and
  performance gates under the original full-model contract.
  Required next step: after residency is resolved, run and retain every
  complete-model correctness, qualitative, trace, batch/context, integrity,
  profiler, and performance gate before another stage pass review.

## Other Concerns

- The final frozen runner correctly implements E2M1 round-to-nearest-even,
  preserves signed zero in activation QAT and packed FP4 unpacking, and casts
  sparse probabilities through BF16 before the value GEMM. Its SHA256 is
  `a175dcdd6e5e255b729ebc426a4ddfd46bf5cc99660f9475b588f7026ad70047`.
- The final 43-layer artifact was regenerated after those changes. Its byte
  SHA256 is
  `60a4263fc280f654d31086d3bbecd4f65b04612c2c1fbaaa0329e66fc2506b3c`
  and matches status. It records the exact runner path/SHA, 43 layers,
  67,569/67,569 loaded parameters, 100 completion tokens, 100 distinct ordered
  top-100 rows of 100 distinct IDs, greedy token equal to row top-1 at every
  step, exact tokenizer decode, and exact prompt reconstruction/hashes. Its
  final timings are 56.908602 seconds prefill, 550.719402 seconds for the next
  99 tokens, and 0.179765 token/s.
- Checkpoint provenance is bound to the supplied `--checkpoint`:
  `_checkpoint_revision` scans metadata below the resolved checkpoint and
  `_source_hashes` reads six files below that same checkpoint. All 74 local
  metadata files name revision
  `7872f01b1d1fe23eabc4c98b48bffcef5a386062`; all six recorded source hashes
  match current bytes. Artifact, status, README, work log, and schema-v3
  validation status now agree.
- Stable reduced linkage artifacts bind the same final runner SHA. At prompt
  length 5, TT token 126264 is CPU rank 5; at length 31, TT token 13736 is CPU
  rank 1/top-1. These reproduce independently and remain correctly classified
  as reduced layer-0 evidence, not complete-model accuracy.
- The completion is coherent English without mechanical repetition,
  wrong-language drift, or control-token leakage. Ending at `Find` is the
  fixed 100-token HF window and is not complete-TT evidence.
- The final CPU self-test passed. The final SHA- and linkage-bound host/static
  suite passed 32/32 tests in 5.74 seconds. Known nanobind process-exit leak
  diagnostics followed pytest success.

## Hard-Check Gaps

- No retained official CUDA/TileLang differential for all translated custom
  kernels and the Hadamard path.
- No runnable 43-layer TT construction or any complete-model correctness,
  qualitative, trace, batch, integrity, profiler, TTFT, or token-out evidence.

## Anomaly Ledger

- Observed anomaly: E2M1 midpoint rounding and sparse-attention BF16 boundary
  differed in the prior CPU runner.
  Evidence: current `fp4_act_quant` applies alternating even-code ties and
  preserves the sign bit; current `sparse_attn` casts exponentials to BF16
  before the value GEMM. Independent probes gave 0/131,072 and 0/1,280
  mismatches respectively, while the old sparse expression differed in
  373/1,280 outputs.
  Affected path: ratio-4 indexer QAT and every sparse-attention layer in CPU
  reference generation.
  Control or comparison: PyTorch OCP E2M1 conversion and a literal host
  expression matching official `acc_s_cast`.
  Likely subsystem: CPU custom-kernel translation.
  Investigation performed: static source comparison, exact midpoint/signed-zero
  self-tests, deterministic stress oracle, exhaustive scale comparison, and
  sparse value comparison.
  Resolution: the known bugs are fixed and the artifact is regenerated and
  runner-bound; the broader official all-kernel differential remains
  more-work-needed.

- Observed anomaly: the accepted artifact briefly predated later signed-zero
  exactness fixes and did not bind its CPU runner.
  Evidence: signed-zero handling was added for activation quantization and
  packed FP4 code 8, then the artifact was regenerated with the final runner
  SHA. The SHA-bound regression passes.
  Affected path: CPU reference freshness and reproducibility.
  Control or comparison: artifact/status SHA, runner path/SHA, filesystem
  bytes, and final regression.
  Likely subsystem: reference provenance.
  Investigation performed: compared modification order, invalidated the stale
  status during regeneration, audited the final artifact, and reran tests.
  Resolution: fixed.

- Observed anomaly: the reduced length-5 CPU rank changed from 4 to 5 after the
  numerical repair.
  Evidence: stable final-runner artifacts and a separate review-owned rerun
  both rank TT token 126264 fifth; length-31 token 13736 remains CPU top-1.
  Affected path: reduced CPU-vs-TT linkage only.
  Control or comparison: retained layer-0 TT probe JSON files.
  Likely subsystem: CPU-reference numerical repair and evidence bookkeeping.
  Investigation performed: reran both one-layer CPU controls, recomputed ranks,
  and checked stable artifact SHA binding.
  Resolution: fixed and documented at reduced scope.

- Observed anomaly: the preserved-policy full stack exceeds target DRAM.
  Evidence: minimum-cache and full-context deficits above.
  Affected path: every production full-model and downstream TT acceptance gate.
  Control or comparison: schema-v3 capacity accounting and production
  preflight tests.
  Likely subsystem: hard all-resident device capacity.
  Investigation performed: confirmed the established accounting and that no
  decoder-only context claim was promoted to full-model support.
  Resolution: more-work-needed under the original contract.

## Scope Inspected

- Goal/skill paths: `.agents/skills/stage-review/SKILL.md`,
  `.agents/skills/full-model/SKILL.md`, and
  `.agents/skills/qualitative-check/SKILL.md`.
- Artifact paths: autoport `README.md`, `doc/context_contract.json`,
  `doc/full_model/{README.md,work_log.md,STAGE_REVIEW_REREVIEW2.md,aime24_reference_status.json,aime24_hf_reference_100_cpu.json,reference_linkage_layer1_seq5.json,reference_linkage_layer1_seq31.json,probe_layer0_seq5_retry10_20260823.json,probe_layer0_seq31_semantic_page_retry_20260823.json}`,
  checkpoint metadata and official source files.
- Code paths: `tests/run_hf_reference_cpu.py`, `tests/test_full_model.py`,
  official `inference/{model.py,kernel.py,config.json}` and
  `encoding/encoding_dsv4.py`.
- Branch/snapshot: live dirty worktree on
  `deepseek-v4-flash-0731-quietbox2`, HEAD
  `2b1c7715301c57a555bf6ec5d080a515dae18b9c`.
- Commands run: read-only `git`, `rg`, `sed`, `nl`, `find`, `stat`, `jq`,
  `sha256sum`; artifact/prompt/token/source/revision reconstruction; E2M1,
  scale, and sparse-attention host oracles; two one-layer CPU linkage runs;
  CPU self-test; and the final 32-test host/static pytest suite. The stage owner
  ran the final CPU-only 43-layer regeneration while the review was open. No TT
  device was opened, queried, reset, reserved, profiled, or otherwise touched.

## Residual Risk

- The bound artifact is self-consistent with the CPU translation, but not yet
  proven equivalent to every official CUDA/TileLang custom-kernel path.
- Even a fully officially differenced HF control cannot close any complete-TT
  gate while the hard residency constraint remains.
- Reduced layer-0 linkage does not validate ratio-4 indexer behavior, later
  compression ratios, learned routing, all-layer mHC accumulation, terminal
  norm/LM head, or long autoregressive feedback in one TT stack.
