# Stage Review

Verdict: clean-pass

## Required Work

- None. The current source and retained raw artifacts satisfy the functional-decoder stage contract as reviewed here. The prior blocking findings around empty full-context evidence, missing composed page permutations, absent exact 32/128 boundary artifacts, unchanged trace inputs, and layer-4-only profiling are remediated by current artifacts and source.

## Other Concerns

- Batch coverage is sufficient for this stage, but not exhaustive per layer kind. Raw artifacts prove the max private-lane count with `artifacts/real_layer0_batch32_seq1.json` (batch 32, layer 0, PCC pass) and a compressed learned layer with `artifacts/real_layer4_batch2_seq5.json` (batch 2, layer 4, PCC pass). Code inspection shows the lane mechanism is layer-generic: `FunctionalDecoder.__init__` creates shallow lane views with shared immutable weights and private caches/constants for lanes 1..N-1, while `prepare_prefill`, `prefill_forward`, and `decode_forward` slice/dispatch each lane independently. There is no raw batch-32 artifact for layers 2/3/4, so later optimization/serving stages should not reinterpret this as a per-kind batch-32 performance or memory claim.

- The full-context oracle is deliberately a cache/addressing and gathered-attention oracle, not a million-token HF full-layer reference. It seeds deterministic physical caches at the advertised final decode position, checks exact seeded samples, captures the first synchronized eager gathered-attention call, compares that call to Torch attention math, and verifies traced replay determinism. This is acceptable stage evidence because full advertised prefill is hard capacity-impossible on one device, while short contiguous real-weight gates cover full layer math against HF. It should not be cited later as end-to-end full-model or full-sequence HF equivalence.

- The HCA compressed-bank workaround is evidence-backed but should remain protected. Current production uses `HCA_CACHE_GATHER_CHUNK_ROWS = 1024`; `artifacts/full_context_oracle_layer3.json` records `chunked_then_concat.exact=true` and `monolithic.mismatched_row_count=1550`. The source comment now correctly identifies the wide row-major `ttnn.gather` multi-core path as the problem, but there is no explicit assert tying the chunk size to the 1920-row gather threshold described in `AUTODEBUG.md`. This is a maintainability concern, not a current stage blocker.

- Profiler runs use `--skip-reference`; correctness is established by separate real-weight PCC artifacts. This is acceptable because the profiler artifacts are performance/provenance evidence, not correctness gates. The provenance also records an 800 MHz AICLK qualification; treat the numbers as warmed functional-stage measurements, not optimized or frequency-normalized baselines.

## Hard-Check Gaps

- Final pytest console logs for the claimed `24 passed` host suite and `3 passed` device primitive suite are not retained as standalone logs under the stage directory. The source tests were inspected, and the XML retained under `tools/generated/test_reports/most_recent_tests.xml` is for `tools/test_capacity_analysis.py`, not those two final commands. This does not block the stage because the decisive device evidence is in the real-layer JSONs, full/long-context oracle JSONs, watcher artifact, fallback artifact, and per-kind profiler CSVs.

- Artifact provenance records the mutable absolute checkpoint path `/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731`, but no checkpoint shard hashes. The real-checkpoint loader and manifest tests validate shapes and strict mapping, so this is reproducibility risk rather than a current correctness blocker.

- Watcher-clean evidence is retained for layer 4 learned CSA (`artifacts/watcher_layer4.json` plus lossless archive `watcher/layer4/generated/watcher/watcher.log.xz`, verified byte-identical to the reviewed `watcher.log` when decompressed). It does not run the HCA layer-3 full-context chunked path under watcher. Given the HCA path has direct oracle and profiler evidence and the watcher requirement is singular in the functional-decoder skill, this is accepted as stage-complete, but a later HCA-specific watcher run would be a useful regression guard if the gather workaround changes.

## Anomaly Ledger

- Observed anomaly: The old full-context artifacts (`artifacts/full_context_layer{0,2,3,4}.json`) still exist and say `status: passed`, but they are construction/last-position replay diagnostics, not correctness oracles.
  Evidence: Current `README.md` labels the older files as diagnostics; the new `artifacts/full_context_oracle_layer{0,2,3,4}.json` files have `oracle: independent Torch gathered-attention math plus exact physical cache samples`, non-identity reverse local page tables, `decode_position=1048575`, `traced_decode_deterministic=true`, and gathered-attention PCCs 0.999998246 / 0.999996381 / 0.999996977 / 0.999996342.
  Affected path: Full advertised-context paged decode evidence.
  Control or comparison: Short contiguous HF-vs-TTNN gates pass for all four representative kinds; the new oracle files seed nonzero physical cache ranges and compare the gathered attention math.
  Likely subsystem: Evidence harness and context-capability documentation.
  Investigation performed: Inspected JSON commands/keys/metrics for old and new full-context artifacts and read `tools/run_full_context_cache_oracle.py`.
  Resolution: fixed.

- Observed anomaly: The previous review found no composed full-decoder page-permutation gate.
  Evidence: `tools/run_real_layer_gate.py` now has `--permute-pages` and records page-table metadata. `artifacts/real_layer4_permuted_advancing_seq33.json` uses reverse local and compressed tables (`non_identity=true`) with prefill PCC 0.998804161, traced decode PCC 0.999872019, and advancing positions 34-37 all passing PCC >= 0.996831629. `artifacts/real_layer0_seq32.json` and `artifacts/real_layer0_seq128.json` also use reverse local page tables and pass PCC.
  Affected path: Complete decoder paged prefill/decode with non-identity physical page tables.
  Control or comparison: Primitive page-table/update test exists, but the current blocker is resolved by complete real-layer gates rather than the primitive alone.
  Likely subsystem: Gate wiring and page-table evidence.
  Investigation performed: Read runner source, searched artifacts for batch/permutation coverage, and inspected page-table records in the relevant JSONs.
  Resolution: fixed.

- Observed anomaly: The previous review found trace replay determinism only at unchanged inputs/current positions.
  Evidence: `tools/run_real_layer_gate.py` now implements `--advancing-decode-steps` using `ttnn.copy_host_to_device_tensor` into the already captured device input/current-position buffers. `artifacts/real_layer4_permuted_advancing_seq33.json` records four additional replay steps at positions 34, 35, 36, and 37, all PCC-passing, with `distinct_physical_cache_slots=true` and logical-to-physical rows `33:193`, `34:194`, `35:195`, `36:196`, `37:197` under the reverse page table.
  Affected path: Trace-safe decode input lifecycle and tensor current-position handling.
  Control or comparison: Initial traced decode at position 33 passes against HF; each later replay also compares against the advancing HF reference cache.
  Likely subsystem: Trace input/update lifecycle.
  Investigation performed: Read capture/replay source and inspected the advancing JSON block.
  Resolution: fixed.

- Observed anomaly: Exact boundary coverage had been claimed without raw 32/128 artifacts.
  Evidence: `artifacts/real_layer0_seq32.json` passes prefill PCC 0.999551007 and decode PCC 0.999932126; `artifacts/real_layer0_seq33.json` passes prefill PCC 0.999551 and decode PCC 0.999908; `artifacts/real_layer0_seq128.json` passes prefill PCC 0.999681125 and decode PCC 0.999833049; `artifacts/real_layer3_seq129.json` passes prefill PCC 0.999139057 and decode PCC 0.999326366.
  Affected path: Non-aligned prompt handling around page/tile and sliding-window boundaries.
  Control or comparison: Artifacts use real checkpoint weights and traced decode replay output.
  Likely subsystem: Padding/masking, page fill/update, sliding/HCA boundary logic.
  Investigation performed: Inspected raw JSON commands/metrics and source gate behavior.
  Resolution: fixed.

- Observed anomaly: Long-prefill diagnostics at 4,097-6,592 tokens use zero device input and skip reference, but the stage now also contains a nonzero long-context oracle.
  Evidence: `artifacts/long_context_oracle_layer4_seq6561.json` uses deterministic nonzero BF16 input, full `max_context=1048576`, reverse local/compressed page tables, last-chunk attention PCC 0.999997223, finite/nonconstant last output, and exact local/compressed/indexer cache samples. The capacity boundary is separately recorded by `artifacts/long_prefill_layer4_seq6592.json` passing and `artifacts/long_prefill_layer4_seq6593.json` failing with DRAM OOM at the second mHC reduction.
  Affected path: Long non-divisible prefill/context evidence and honest hard cap.
  Control or comparison: Exact 6,592/6,593 capacity pair plus nonzero 6,561 oracle.
  Likely subsystem: Capacity evidence, cache fill correctness, long-sequence attention.
  Investigation performed: Read `tools/run_long_context_oracle.py` and all long-prefill/oracle JSONs.
  Resolution: fixed.

- Observed anomaly: HCA full-context initially failed due a row-major gather corruption and a wide-softmax accuracy issue.
  Evidence: `AUTODEBUG.md` identifies two defects. Persisted artifacts show `artifacts/autofix_hca_gather_probe.json` monolithic gather `mismatched_row_count=1550`, chunked gather exact; `artifacts/hca_softmax_probe_width8321.json` default stable softmax PCC 0.9987269 with row sums 0.920-1.090, decoder-config softmax PCC 0.9999972 with row sums 0.998-1.001. Current source uses chunked HCA cache gather and passes `compute_kernel_config=self.compute_kernel_config, numeric_stable=True` to `_gathered_attention` softmax. `artifacts/full_context_oracle_layer3.json` is green with PCC 0.999996977 and finite bank/output.
  Affected path: Layer 3 HCA full-context decode and gathered-attention bank construction.
  Control or comparison: The final layer-3 full-context oracle includes both production chunked strategy and an intentionally failing monolithic canary.
  Likely subsystem: TTNN row-major gather program selection and softmax accumulation precision.
  Investigation performed: Read `AUTODEBUG.md`, current `tt/functional_decoder.py`, `tools/run_full_context_cache_oracle.py`, and the HCA diagnostic/final JSONs.
  Resolution: fixed/controlled.

- Observed anomaly: Profiler collection previously hung when reading profiler data through the 2x2 parent mesh rather than the active 1x1 submesh.
  Evidence: `AUTOTRIAGE.md` diagnoses parent-mesh profiler reads and missing parent quiesce as harness defects. Current `tools/run_real_layer_gate.py` drains profiler data through the active submesh, releases traces, calls `parent.quiesce_devices()`, and closes the parent. `tracy/layer{0,2,3,4}/provenance.json` all record `exit_status=0`, active 1x1 profiler scope, and retained lossless `ops.csv.xz` archives (each verified byte-identical to the reviewed `ops.csv` when decompressed) plus filtered reports.
  Affected path: Performance evidence/provenance, not decoder kernel correctness.
  Control or comparison: Re-derived filtered CSV sums match README: layer 0 prefill/decode 136,931.157/12,125.745 us; layer 2 141,878.690/14,728.368 us; layer 3 137,492.113/13,074.533 us; layer 4 142,033.802/14,806.960 us.
  Likely subsystem: Harness/profiler teardown.
  Investigation performed: Read `AUTOTRIAGE.md`, runner source, per-kind provenance, runner metrics, `tt-perf-report` CSVs and report text.
  Resolution: fixed/controlled.

- Observed anomaly: Watcher-only run contains normal periodic stack summaries and active dispatch/profiler kernels in snapshots.
  Evidence: Lossless archive `watcher/layer4/generated/watcher/watcher.log.xz` was verified byte-identical to the reviewed `watcher.log` when decompressed; the reviewed log has 3,296 lines, clean detach lines for devices 0-3, and no matches for fatal/assert/sanitizer/stack-overflow/L1/NoC/CB/stuck/timeout/failure patterns beyond explanatory headers and normal stack summaries. `artifacts/watcher_layer4.json` records `status=passed`, `TTNN_CONFIG.throw_exception_on_fallback=false`, layer 4, prefill plus two trace replays.
  Affected path: Watcher-clean evidence.
  Control or comparison: Separate fallback audit is `artifacts/fallback_audit_layer4.json` with `throw_exception_on_fallback=true`.
  Likely subsystem: Normal watcher observation, not a device fault.
  Investigation performed: Scanned watcher log patterns, checked line count and final detach block, and inspected watcher/fallback artifact configs.
  Resolution: controlled.

## Scope Inspected

- Goal/skill paths: `.agents/skills/stage-review/SKILL.md` and `.agents/skills/functional-decoder/SKILL.md`.

- Artifact/document paths: `models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/functional_decoder/README.md`, `work_log.md`, prior `stage_review.md`, `AUTODEBUG.md`, `AUTOTRIAGE.md`, `doc/context_contract.json`, every JSON under `doc/functional_decoder/artifacts/`, `doc/functional_decoder/tracy/layer{0,2,3,4}/{ops.csv.xz,prefill_perf_report.csv,decode_perf_report.csv,prefill_perf_report.txt,decode_perf_report.txt,provenance.json,runner_metrics.json}`, `watcher/layer4/generated/watcher/watcher.log.xz`, and `tools/generated/test_reports/most_recent_tests.xml`. The `ops.csv.xz` and `watcher.log.xz` files are lossless archives verified against the reviewed local originals with `xz -dc ... | cmp`.

- Code paths: `config.py`, `checkpoint.py`, `reference.py` by spot inspection through tests, `tt/functional_decoder.py`, `tt/sparse_moe.py`, `tools/run_real_layer_gate.py`, `tools/run_full_context_cache_oracle.py`, `tools/run_long_context_oracle.py`, `tests/test_config_and_checkpoint.py`, and `tests/test_device_primitives.py`.

- Commands run: read-only `git status --short`, `git rev-parse --abbrev-ref HEAD`, `git rev-parse HEAD`, `find`, `rg`, `sed`, `jq`, `wc`, `tail`, and standard-library Python scripts to parse/summarize JSON and CSV artifacts. No hardware command, pytest, service, TTNN execution, reset, implementation edit, evidence edit, or commit was run. Only this report file was overwritten.

## Residual Risk

- Current stage evidence is static and artifact-based. I did not authenticate the physical prior device executions beyond their persisted JSON/CSV/log contents and source consistency.

- The implementation is correctness-first and serializes batch lanes. The profiler reports expose many `SLOW` rows and advice; optimization, multi-chip behavior, full-model integration, and serving readiness remain later stages.

- The stage tree is untracked at repository HEAD `faed88c379101717ce16b9f0ca3acbcf1597b285` on branch `deepseek-v4-flash-0731-quietbox2`, so reproducibility depends on preserving this workspace or making a later checkpoint commit.
