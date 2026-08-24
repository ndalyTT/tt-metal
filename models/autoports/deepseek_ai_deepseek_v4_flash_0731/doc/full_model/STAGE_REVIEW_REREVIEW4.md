# Stage Review Rereview 4

Verdict: more-work-needed

The two locally repairable findings left by the interrupted fourth review are
closed at the reduced-probe scope: common-sampler request/RNG/reset state is
now initialized and advanced in the canonical order, explicitly seeded
sampling intentionally stays eager while model decode and token feedback stay
traced/device-resident, and the full-model boundary fails closed on every
`DSV4_*` selector while CCL dtype is immutable during execution. The stock
43-layer model is still honestly nonresident, every complete-TT acceptance
gate remains unavailable, and the required official CUDA/TileLang reference
qualification is still external to this host. A new hard-check defect was also
found: the repository's Stage 6 checker cannot execute against this checkout or
the schema-v3 blocked-capacity contract.

## Resolution Mapping

- Closed at reduced-probe scope: common-sampler admission, RNG, reset, and
  explicit-seed lifecycle. `tt/generator.py:164-184` broadcasts/formats the
  selected fixed-slot parameters, places the unpadded prompt at the physical
  slot with `-1` inactive rows, and calls the common sampler's
  `apply_prefill_state`; the common implementation resets params, seed, prompt,
  and output state in order at `models/common/sampling/generator.py:188-209`.
  The first sample follows admission at `tt/generator.py:235-260`. Every later
  sample advances `SeedManager` before sampling at `tt/generator.py:349-364`
  and `:464-472`. Explicit request seeds bypass only the sampler trace at
  `tt/generator.py:292-304`; the model trace is still captured and replayed,
  and `tt_out_tok` remains the persistent device token input.

  The real stochastic artifact records three eight-token requests with seeds
  `[1234,1234,5678]`, identical same-seed sequences, a divergent third
  sequence, 21 model-trace replays, zero sampler-trace replays, 24 intentional
  eager sampler steps, three state initializations, 21 RNG advances, zero host
  logit reads, zero host feedback writes, two cache resets, and final seed
  counter eight
  (`probe_layer0_stochastic_sampler_state_20260823.json:9-80`). The real greedy
  artifact independently records one admission, two RNG advances, two model
  and sampler trace replays, stable token/position/page-table addresses, and no
  host logits or feedback (`probe_layer0_seq5_sampler_policy_20260823.json:39-89`).
  The independently rerun focused host suite passed 36/36 tests. This is enough
  to close the diagnosed lifecycle bug without treating the one-layer probes
  as complete-model evidence.

- Closed at the full-model construction boundary: deployment-policy locking
  and CCL provenance. `tt/model.py:63-77` rejects every current environment
  variable whose name starts with `DSV4_`; `from_checkpoint` invokes that gate
  before capacity, checkpoint, or device work at `tt/model.py:430-454`, and the
  direct constructor repeats it and validates stored layer provenance at
  `tt/model.py:304-323`. The provenance comparison covers optimized profile,
  BF16 CCL, selected topology, separate QR, replicated residual, post-matmul
  all-reduce, packed MoE, and any captured experiment override
  (`tt/model.py:80-110`). `MultichipDecoder` records all construction-time
  `DSV4_*` variables and captures CCL dtype at `tt/multichip_decoder.py:757-804`.
  Both attention and MoE pass that stored value to `_all_reduce_partial`
  (`tt/multichip_decoder.py:1214-1232,1699-1704`), whose runtime body contains
  no environment read (`:371-393`). Focused tests reject both a known and a
  future selector before the capacity gate and reject stale/direct-constructor
  provenance (`tests/test_full_model.py:73-103`).

- Controlled only for the reduced probes: active-trace allocation warning.
  The allocator warning is genuine: its source says allocations made while a
  trace is active may be corrupted on replay and directs callers to the trace
  allocation tracker (`tt_metal/impl/allocator/allocator.cpp:118-132`). Both
  resumed probe runs emitted it (`AUTOFIX.md:216-222`). Controls are stronger
  than acknowledgement alone: the greedy path reproduced the previously
  accepted exact token sequence and all recorded persistent addresses stayed
  stable; the seeded path repeated an eight-token stream exactly after
  trace/cache reset and survived 21 model replays; common sampler trace outputs
  are marked through `ttnn.mark_corruptible` at
  `models/common/sampling/generator.py:26-36,411-416`; and eager seeded sampling
  leaves no sampler trace live. Resolution: controlled for these bounded
  one-layer runs, not cleared for a complete model or longer production run.

- Open: stock full-model residency. The production preflight rejects the exact
  all-resident 43-layer graph before loading weights at
  `tt/model.py:423-452`. Schema v3 correctly reports no runnable/tested
  full-model context and isolates inherited decoder-only evidence
  (`../context_contract.json:1-36`). The capacity lower bound is
  57,998,069,952 bytes/device at 1,048,576 tokens versus 33,910,295,552 usable,
  and 53,749,321,312 bytes/device at minimum cache, a minimum deficit of
  19,839,025,760 bytes/device (`../context_contract.json:798-819`). The lower
  bound excludes activations, sampler state, traces, scratch, and allocator
  slack. Routed-expert BFP4 weights alone are 38,956,695,552 bytes/device in
  `../multichip_decoder/capacity_weights.csv`, already above usable DRAM before
  shared/dense weights and terminal/runtime state. Context reduction cannot
  repair a weight-only deficit.

- Open: all complete-TT correctness, qualitative, trace, batch/context,
  integrity, profiler, and performance gates. The machine-readable contract
  still marks full-model top-k, qualitative generation, and trace performance
  not run (`../context_contract.json:875-883`). The strongest TT evidence is a
  one-layer, context-129, batch-1 probe. It cannot establish the 43-layer
  terminal path, all three attention families in one stack, top-5/top-100
  accuracy, long free-running quality, mixed/inactive slots, batch greater than
  one, complete split-sampling traces, TTFT, teacher-forcing/token-out latency,
  sampler dominance, or reduced-full-model profiler requirements.

- Open/external: official CUDA/TileLang reference qualification. The current
  100-token artifact is consistently and honestly classified as an official
  model-source run with CPU-translated kernels, not a bit-identical or
  tolerance-qualified official CUDA control (`README.md:130-176` and
  `aime24_reference_status.json`). Local verification found PyTorch
  `2.11.0+cpu`, no CUDA runtime/devices, no TileLang, and no
  `fast_hadamard_transform`; the checkpoint launcher hard-selects CUDA and its
  kernel imports TileLang. The post-review AutoFix repaired one proven
  online-64 sparse-attention translation bug and regenerated the artifact, but
  no official-path output exists for the all-kernel differential. Narrowing the
  classification prevents a false claim; it does not turn the translated
  artifact into the required official numerical control.

## Required Work

- P1: Keep stock Stage 6 incomplete and resolve physical residency through a
  separately qualified, user-authorized deployment policy.
  Evidence: the exact minimum-cache lower bound is 19,839,025,760 bytes/device
  over usable p300c DRAM before runtime allocations, and the production
  constructor correctly rejects it.
  Why this matters: no stock 43-layer model can execute on this four-p300c
  QuietBox2, so a reduced probe cannot satisfy the full-model goal.
  Required next step: do not weaken or bypass the stock capacity gate. Proceed
  through the separately authorized quantization workstream, prove its own
  residency and quality contract, and keep that result distinct from a stock
  Stage 6 pass.

- P1: Produce every complete-model TT acceptance artifact on the final
  runnable deployment.
  Evidence: complete-model top-k, TT qualitative output, multi-request/reset,
  full split-sampling trace, non-aligned/long context, runtime-integrity,
  profiler, TTFT, teacher-forcing, and token-out metrics remain absent.
  Why this matters: these are properties of the complete graph and cannot be
  inferred from layer 0.
  Required next step: after a qualified model fits, run the original Stage 6
  gates with real weights, retain raw outputs and warnings, and remediate any
  correctness, quality, trace, or performance failure before rereview.

- P1: Obtain the official CUDA/TileLang reference/differential evidence, or
  retain the current CPU translation only as supplemental evidence and produce
  a separate official 100-token control.
  Evidence: the host has no NVIDIA runtime and the current artifact explicitly
  disclaims official numerical qualification.
  Why this matters: prior review found real translation mismatches; source
  similarity and host emulation cannot qualify every official custom kernel.
  Required next step: run the retained all-kernel matrix plus the 100-token
  reference on a supported NVIDIA/TileLang environment and bind versions,
  inputs, outputs, hashes, and tolerances to the artifact.

- P2: Repair the repository-side Stage 6 verification gate before relying on
  it.
  Evidence: running `06-full-model.check.sh` with the exact model directory
  exited 2 before artifact inspection because line 14 references nonexistent
  `models/common/readiness_check/check_degenerate_output.py`. Independently
  running the context half also exited 2: schema v3 stores an explicit
  non-runnable `{prefill:null,decode:null}` object, while
  `.agents/scripts/check_context_contract.py:225-235` accepts only a top-level
  scalar supported-context value and reports that support is missing.
  Why this matters: a broken or schema-incompatible guardrail cannot prove
  stage correctness and currently conflates checker failure with a model
  critical failure.
  Required next step: restore or correctly route the scoped degeneracy checker,
  teach the context checker to validate the explicit hard-capacity/non-runnable
  schema without inventing a supported context, calibrate checker-error exit
  codes, and rerun the Stage 6 check. It should still fail for missing complete
  autoregressive TT output until the runnable model exists, but for the intended
  reason.

## Other Concerns

- `../context_contract.json:875-883` is stale relative to current evidence: it
  records 32 static tests and the older semantic-page probe, while the README,
  work log, and AutoFix report record 36 focused model tests, 17 common-sampler
  tests, and two newer sampler-policy artifacts. This does not change the
  honest capacity status, but machine-readable validation provenance should be
  synchronized before handoff.
- The allocator warning itself is preserved only in agent-written prose, not
  as a console-log or JSON field. The replay controls are credible at the
  reduced scope, but the final runnable deployment should retain raw warning
  output and trace-allocation-tracker disposition rather than rely on prose.
- The uncommitted live worktree is appropriate for a `more-work-needed` stage.
  Do not create the stage checkpoint commit until an independent clean pass;
  any later commit must isolate stage-owned files from unrelated dirty paths.

## Hard-Check Gaps

- The Stage 6 checker is not runnable in this checkout, and its context half is
  incompatible with the honest non-runnable schema-v3 state.
- No stock or quantized 43-layer TT construction, complete prefill, repeated
  decode, reset, or free-running generation artifact exists yet.
- No complete-model prefill/decode top-1/top-5/top-100 result, HF-vs-TT
  divergence review, shared qualitative suite, or degeneracy-check result.
- No complete-model deterministic repeat, non-aligned long prompt,
  mixed/inactive-slot, batch-position, or batch-greater-than-one result.
- No complete unseeded non-greedy sampler trace/mode-alternation proof; the new
  stochastic probe correctly validates the explicit-seed eager exception.
- No complete-model fallback/watcher/runtime-integrity result, reduced
  full-model `tt-perf-report`, TTFT, teacher-forcing latency, token-out
  latency/t/s/u, layer-stack lower-bound comparison, or sampler-dominance row.
- No retained official CUDA/TileLang differential for all translated custom
  kernels and Hadamard.

## Anomaly Ledger

- Observed anomaly: common sampler state was previously used without request
  admission or per-token RNG lifecycle.
  Evidence: current generator now calls the common admission state helper and
  advances RNG before every later sample; focused host tests and both real TT
  artifacts pass with exact counters.
  Affected path: penalties, stochastic sampling, request reset/isolation, and
  explicit request seeds.
  Control or comparison: repeated seed 1234 reproduces exactly after reset;
  seed 5678 diverges; greedy tokens reproduce the earlier accepted artifact.
  Likely subsystem: generator/common-sampler lifecycle integration.
  Investigation performed: compared generator ordering with common
  `apply_prefill_state`, `SeedManager`, traced/eager selection, and real probe
  counters.
  Resolution: fixed at the reduced-probe scope.

- Observed anomaly: deployment policy could previously change through live
  `DSV4_*` variables, including CCL dtype read during collective execution.
  Evidence: full-model preflight now rejects all current/future prefix matches,
  layer construction stores provenance, direct model construction validates
  the selected fields, and collective helpers consume stored CCL dtype only.
  Affected path: reproducibility and correctness of the advertised optimized
  multichip graph.
  Control or comparison: known/future-variable and stale-policy regressions
  pass; helper source contains no runtime environment read.
  Likely subsystem: deployment-policy boundary and multichip collective
  configuration.
  Investigation performed: enumerated all multichip `DSV4_*` reads, traced
  their construction/runtime use, and reran the focused host suite.
  Resolution: fixed for the full-model boundary.

- Observed anomaly: allocator warns that buffers created with an active model
  trace may be corrupted on replay.
  Evidence: warning source at allocator lines 118-132; occurrence recorded at
  `AUTOFIX.md:216-222`; stable addresses and replay counters in both new JSON
  artifacts.
  Affected path: separately captured unseeded sampler and eager explicitly
  seeded sampling behind a retained model trace.
  Control or comparison: exact greedy reproduction; same-seed reset
  reproducibility; 21 successful model replays; common sampler trace output
  corruption marking; no host logits/feedback.
  Likely subsystem: dynamic device allocation while a trace allocation is
  retained.
  Investigation performed: inspected allocator warning semantics, sampler
  precompile/capture/tracker source, generator ordering, and both raw artifacts.
  Resolution: controlled for the bounded one-layer probes; more-work-needed
  for complete/long deployment evidence.

- Observed anomaly: stock full-model residency exceeds physical DRAM.
  Evidence: 57,998,069,952 bytes/device at advertised context and
  53,749,321,312 at minimum cache versus 33,910,295,552 usable.
  Affected path: every production stock full-model construction and all
  downstream Stage 6 gates.
  Control or comparison: context reduction, duplicate removal, complete RoPE
  removal, alternate TP/EP accounting, terminal deletion, and local checkpoint
  alternatives were independently audited; none preserves the contract and
  fits.
  Likely subsystem: hard per-rank all-resident DRAM capacity.
  Investigation performed: re-derived source constants, context arithmetic,
  capacity CSV rows, production preflight ordering, schema-v3 status, and prior
  AutoDebug/AutoFix refutations.
  Resolution: more-work-needed under stock policy; pursue a separately
  qualified quantized deployment.

- Observed anomaly: the runner-side verification guardrail fails before it can
  evaluate Stage 6 output.
  Evidence: missing degeneracy-check script and schema-v3 scalar/dict mismatch;
  both direct commands exited 2.
  Affected path: autonomous Stage 6 pass/fail verification and context
  enforcement.
  Control or comparison: direct inspection confirms the referenced file does
  not exist and the context checker rejects the otherwise honest null support
  fields.
  Likely subsystem: `.agents` workflow/checker version alignment.
  Investigation performed: ran both checker halves separately and inspected
  their source and paths.
  Resolution: more-work-needed.

## Scope Inspected

- Goal/skill paths: `.agents/README.md`, Stage 6 prompt/checker,
  `.agents/skills/{stage-review,full-model,tt-device-usage,tt-enable-tracing,qualitative-check,autodebug,autofix}/SKILL.md`.
- Artifact paths: all four prior Stage 6 review reports; checkout-root and
  stage-local AutoDebug; Stage 6 AutoFix, README, work log, schema-v3 context
  contract, CPU reference/status/linkage artifacts, semantic page-table probe,
  and both new sampler probe JSON files.
- Code paths: `tt/{model.py,generator.py,multichip_decoder.py}`;
  `tests/{test_full_model.py,test_multichip_decoder.py,run_full_model_probe.py,run_sampler_state_probe.py,run_hf_reference_cpu.py}`;
  common sampling generator/penalty implementation; allocator warning source;
  official checkpoint launcher, kernel, and requirements.
- Branch/snapshot: live dirty worktree on
  `deepseek-v4-flash-0731-quietbox2`, HEAD
  `2b1c7715301c57a555bf6ec5d080a515dae18b9c`; Stage 6 remains uncommitted.
- Commands run: read-only `git`, `rg`, `find`, `sed`, `nl`, `jq`, CSV
  arithmetic, artifact/hash/runtime inspection; CPU/CUDA capability checks;
  focused host/static pytest (36 passed in 7.32 s, followed by known nanobind
  exit-leak diagnostics); full Stage 6 checker (exit 2 at missing degeneracy
  script); standalone context checker (exit 2 at schema-v3 null support).
  No TT device was listed, opened, reset, reserved, profiled, or otherwise
  touched by this review.

## Residual Risk

- The sampler and policy repairs are proven only on static/fake boundaries and
  one real layer with short prompts. Complete-model state, multi-slot request
  isolation, long stochastic generation, and allocator safety remain unproved.
- The CPU-translated control is self-consistent and runner/hash bound, but it is
  not a qualified official CUDA numerical oracle.
- The complete embedding, 43-layer stack, exact hyper-head collapse, terminal
  norm/LM head, all-layer cache ownership, and token-out performance have never
  executed together on TT hardware.
- A future quantized deployment is a new precision/residency contract and must
  earn its own capacity, accuracy, trace, quality, vLLM, and benchmark evidence;
  it must not retroactively relabel the stock Stage 6 result as passed.
