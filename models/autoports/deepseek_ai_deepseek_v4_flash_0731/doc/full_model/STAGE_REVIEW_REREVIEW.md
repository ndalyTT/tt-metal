# Stage Review Rereview

Verdict: more-work-needed

## Resolution Mapping

- Closed: machine-readable context capability conflated decoder-only evidence
  with runnable full-model support.
  Evidence: schema-v3 `../context_contract.json:2-36` now declares
  `full_model_status: "blocked-hard-physical-limit"` and
  `full_model_runnable: false`; its top-level full-model `supported_context`
  and `largest_tested` values are explicitly null with reasons. The inherited
  8,192-token prefill and 1,048,576-token decode evidence is retained only in
  `inherited_multichip_decoder_context`, marked `evidence_scope:
  "decoder-only"` and `advertised_as_full_model: false`. The corresponding
  regression assertions in `tests/test_full_model.py:48-55` pass.
  Resolution: fixed. The schema no longer advertises decoder-only limits as a
  tested full-model capability and does not silently reduce the HF contract.

- Closed: changed-page-table trace evidence previously changed only an unused
  mapping.
  Evidence: `tests/run_full_model_probe.py:141-193` now gates the update on an
  exact page boundary, computes the logical page consumed by the next replay,
  swaps that entry with another physical page, snapshots both physical cache
  rows, and compares both after replay. In
  `probe_layer0_seq31_semantic_page_retry_20260823.json`, prefill length 31
  makes the second replay consume logical position/page 32/1. The page-table
  update remaps that write from physical row 32 to row 128; the old row remains
  bitwise unchanged and the new row changes. Token, position, and page-table
  addresses remain stable. Positions advance exactly `[31,32,33]`; the first
  unchanged replay performs zero metadata copies; the changed replay performs
  exactly eight rank-local table/LUT copies; model and sampler replay counts
  are both two; host-logit reads and host token-feedback writes are zero.
  Resolution: fixed for the reduced real-weight layer-0 trace probe. This now
  proves the captured model consumes the in-place mapping update, not merely
  that unused metadata can be copied.

- Open: no runnable preserved-policy 43-layer full model on the four-p300c
  target.
  Prior finding: P1, unchanged.
  Evidence: the production constructor still correctly rejects the
  57,998,069,952-byte/device full-context lower bound against
  33,910,295,552 usable bytes/device. Routed-expert BFP4 weights alone remain
  larger than usable per-rank DRAM, and the independently audited minimum-cache
  lower bound remains 19,839,025,760 bytes/device over budget.
  Resolution: open; genuine hard physical limit under the required exact model,
  selected TP4 decoder, and dtype/residency policy.

- Open: complete-model correctness, qualitative, trace, and performance gates
  are unrun.
  Prior finding: P1, unchanged.
  Evidence: schema-v3 correctly leaves full-model context/tested values null,
  and `full_model_plan.validation_status` still marks top-k, qualitative, and
  trace performance as not run. The new artifact is deliberately one layer,
  context 129, batch 1, and two replays; it cannot substitute for full-model
  prefill/decode top-k, autoregressive output, batch/mixed-prompt behavior,
  TTFT, teacher-forcing/token-out latency, sampler cost, profiler, fallback,
  watcher, or reset evidence.
  Resolution: open until an allowed residency route permits complete-model
  execution and every gate passes.

- Open: required fresh AIME24 100-token HF completion/top-100 reference is
  absent.
  Prior finding: P1, unchanged.
  Evidence: `aime24_reference_status.json` still has `completion: null` and
  status `blocked-no-supported-hf-runtime`; prompt/revision/tokenizer metadata
  is not a generated reference.
  Resolution: open until the exact reference is generated in a supported
  runtime and used for the HF/TT comparison.

## Required Work

- P1: Resolve full-model physical residency without violating the selected
  model/decoder/dtype contract, or obtain a user-authorized target/contract
  change, then construct and validate all 43 layers.
  Evidence: production construction remains capacity-gated and no context is
  runnable for the preserved-policy full model on the available mesh.
  Why this matters: reduced-probe correctness cannot establish a full-model
  state or Metal readiness.
  Required next step: use sufficient hardware or a separately qualified and
  explicitly authorized residency policy, then rerun all complete-model gates.

- P1: Produce the missing complete-model top-k, autoregressive qualitative,
  canonical split-sampling trace, batch/context, fallback/runtime-integrity,
  profiler, TTFT, and teacher-forcing/token-out performance artifacts.
  Evidence: every corresponding full-model status remains not run.
  Why this matters: these are explicit completion gates and cannot be inferred
  from a one-layer probe.
  Required next step: run the canonical gates on the complete real-weight
  model after residency is resolved, inspect output text, and remediate any
  failure before another review.

- P1: Generate and retain the exact 100-token AIME24 HF control.
  Evidence: the reference artifact still contains no completion or top-100
  rows.
  Why this matters: top-k scoring and qualitative divergence review lack their
  required HF control.
  Required next step: use the recorded official revision/tokenizer/encoder in a
  supported HF runtime and then compare TT output on the identical prompt.

## Other Concerns

- No new locally actionable defect was found in the two focused P2 repairs.
- The semantic page-table result is appropriately scoped to reduced layer 0;
  complete-model trace evidence remains part of the open P1 gate.
- No local stage commit is expected while the verdict is not clean-pass.

## Hard-Check Gaps

- All complete-model gates listed in the initial `STAGE_REVIEW.md` remain open.
- The 100-token HF reference remains missing.
- This focused rereview did not open TT hardware or rerun the passed semantic
  page probe; it re-derived the artifact from the updated runner and raw JSON.

## Anomaly Ledger

- Observed anomaly: top-level context fields formerly represented inherited
  decoder evidence as full-model support.
  Evidence: schema-v3 full-model fields are now null and decoder-only values are
  isolated under `inherited_multichip_decoder_context`.
  Affected path: machine-readable autoport capability discovery.
  Control or comparison: regression assertions and focused `jq` checks pass.
  Likely subsystem: context-contract schema/status ownership.
  Investigation performed: inspected the full top-level schema and compared it
  with `full_model_plan.validation_status` and tests.
  Resolution: fixed.

- Observed anomaly: prior changed-page trace evidence modified an unused tail
  entry.
  Evidence: the new position-32 replay remaps consumed logical page 1 from row
  32 to 128; old row unchanged/new row changed, with stable addresses and
  expected counters.
  Affected path: captured model page-table visibility.
  Control or comparison: unchanged replay has zero copies; changed replay has
  eight copies without recapture; physical cache-row before/after comparison
  distinguishes the selected mapping.
  Likely subsystem: persistent page-table/row-LUT trace inputs.
  Investigation performed: inspected runner calculations and asserted every
  relevant raw JSON field with `jq`.
  Resolution: fixed for the reduced probe.

- Observed anomaly: full-model production residency still exceeds physical
  DRAM.
  Evidence: unchanged audited lower bounds and production capacity gate.
  Affected path: all 43-layer construction and every downstream full-model
  validation path.
  Control or comparison: AutoDebug/AutoFix refutations remain applicable.
  Likely subsystem: hard per-rank device DRAM capacity.
  Investigation performed: checked that neither focused repair changes model
  residency or claims to close the P1 gate.
  Resolution: more-work-needed.

## Scope Inspected

- Goal/skill paths: focused rereview request and the previously loaded
  `.agents/skills/stage-review/SKILL.md` contract.
- Artifact paths: `doc/context_contract.json`, initial
  `doc/full_model/STAGE_REVIEW.md`, `doc/full_model/README.md`,
  `doc/full_model/work_log.md`, `doc/full_model/aime24_reference_status.json`,
  and `doc/full_model/probe_layer0_seq31_semantic_page_retry_20260823.json`.
- Code paths: `tests/run_full_model_probe.py` and
  `tests/test_full_model.py`.
- Commands run: `git status`, `rg`, `sed`, `jq` focused field assertions, and
  `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=build_Release ./python_env/bin/pytest -q -p no:cacheprovider .../test_full_model.py`.
  Result: 11 passed in 1.74 seconds, followed by the known nanobind exit-leak
  diagnostic. No TT device was touched.

## Residual Risk

- The two P2 findings are closed only at their proper scope: schema accuracy
  and reduced trace plumbing. They do not reduce the full-stack evidence bar.
- The complete terminal path, all three attention families in one stack,
  multi-slot generation, 100-token token feedback, and measured terminal/
  sampler cost remain unverified because the full model cannot be resident.
