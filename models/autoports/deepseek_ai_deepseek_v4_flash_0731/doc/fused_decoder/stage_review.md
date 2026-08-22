# Stage Review

Verdict: clean-pass

## Required Work

- None.

## Key Evidence

- Goal contract: `/home/ttuser/deepseekv4flash/artifacts/session_logs/multigoal-decoder/02-02-fused-decoder.prompt.txt` requires a genuine fused decoder, preserved functional semantics/cache contract/non-aligned lengths, before/after PCC and performance, tt-perf-report CSVs, watcher-clean evidence, exhaustive graph-fusing assessment, and clean stage review.
- Fused path is real rather than a functional fallback: `tests/run_fused_decoder_gate.py`, `tests/run_fused_full_context_oracle.py`, and `tests/run_fused_long_context_oracle.py` replace the runner decoder with `FusedDecoder` and assert identity; `tests/test_fused_decoder.py` checks the fused overrides for cache rows, attention, RoPE, mHC, compressor histories, packed projections, CSA index paths, and MoE. Static validation rerun in this review passed: `12 passed in 1.92s`.
- Final PCC/perf artifacts pass the 0.995 bar with `throw_exception_on_fallback=true`: layer 0 S33 prefill/decode PCC 0.999326/0.999767 at 56.474 ms / 6.109 ms; layer 2 S5 0.999261/0.997466 at 17.447 ms / 7.275 ms; layer 3 S129 0.998911/0.999160 at 202.382 ms / 6.504 ms; layer 4 S33 0.998589/0.999726 at 60.267 ms / 7.330 ms. Batch coverage passes for layer 4 B2 S5 and layer 0 B32 S1, and layer 4 advances one captured trace through positions 34-37.
- Full-context decode is preserved: `full_context_oracle_layer{0,2,3,4}.json` all pass at decode position 1,048,575 with independent gathered-attention PCC 0.999992427 / 0.999962785 / 0.999858640 / 0.999758054 and deterministic trace replay.
- The context contract is machine-readable and consistent: `doc/context_contract.json` records fused-stage prefill 6,616 and decode 1,048,576. The final exact graph has a 6,616 zero-input capacity fit/run and an adjacent 6,617 DRAM allocation failure in the exact mHC reduction. Nonzero long-context correctness is separately established at 6,561 with attention PCC 0.999940919.
- The prior uniform-HiFi4 documentation finding is remediated. README/work log now state the measured mixed compute policy and distinguish topology optimization from a uniform datatype/fidelity policy. Per-layer `provenance.json` files include `compute_policy_audit`; direct CSV parsing confirms HiFi2 BF16xBF16 dense rows alongside HiFi4 BF16xBF16, BF16xBFP8 dense/sparse, and FP32xFP32 families. The CSV-derived HiFi2 BF16xBF16 dense counts/times match the README table: prefill/decode 5/5 for layer 0, 7/6 for layer 2, 4/4 for layer 3, 7/6 for layer 4.
- tt-perf-report artifacts are present for all representative layer kinds. Direct CSV parsing matches provenance filtered results: layer 0 1,208 / 457 ops and 53,738.479 / 6,046.900 us; layer 2 1,394 / 605 and 56,108.139 / 7,154.836 us; layer 3 1,225 / 531 and 53,790.991 / 6,440.294 us; layer 4 1,399 / 608 and 56,209.586 / 7,215.445 us.
- Layout/host fallback claims are supported by the profiler reports and static walk. CSV scan found zero `from_torch`, `to_torch`, host fallback, or generic `Reshard` rows. The remaining `InterleavedToShardedDeviceOperation` rows are recorded as required paged-update-cache input contracts; remaining tilize/untilize rows are attributed to TTNN op internals. The static reachable-call test found no runtime `torch.*`, `ttnn.from_torch`, `ttnn.to_torch`, or `ttnn.as_tensor` under fused prefill/decode paths.
- Rejected optimization evidence is current and controlled. The faster mHC stream-collapse matmul candidate passed layer 0 but failed layer 2 S5 decode PCC at 0.988779955, so the final source restores exact FP32 `ttnn.mul` plus `ttnn.sum`; refreshed final layer 2 S5 passes. README/work log also classify near-8K capacity artifacts from the invalid-collapse period as diagnostics rather than contract evidence.
- Watcher evidence is clean and separate from profiling. `xz -t` passes for `watcher/layer4/generated/watcher/watcher.log.xz`; review scan found 6,639 lines, no fatal/assert/sanitizer/stack/L1/NoC/CB/kernel-panic/stuck signatures, and clean detach lines for devices 0-3. `artifacts/watcher_layer4.json` passes with two deterministic trace replays.
- Artifact integrity checks pass: all fused-stage JSON artifacts/provenance/runner metrics parse; `ops.csv.xz` archives tested where inspected; `git diff --check` and `py_compile` over fused source/runners/tests pass.

## Other Concerns

- The worktree contains unrelated untracked files outside the fused-decoder stage scope (`.agents/` and several `tools/*capacity/quantization*` files). They do not overlap the fused decoder evidence reviewed here, so this is not a stage-blocking finding; the eventual checkpoint commit should include only stage-owned changes.
- The static pytest run exits zero but prints known nanobind shutdown leak diagnostics after completion, matching the work log. Because the tests passed and no device was opened, this is not stage-critical.
- Profiler runner metrics are `--skip-reference` captures and do not themselves carry PCC; final non-profiler correctness artifacts with references and `throw_exception_on_fallback=true` provide the acceptance evidence.

## Hard-Check Gaps

- None requiring more work. Per review instructions, I did not open TT devices, rerun hardware gates, run Tracy, reset devices, launch vLLM, or start servers.

## Anomaly Ledger

- Observed anomaly:
  Earlier documentation described the measured matmul policy as uniformly HiFi4.
  Evidence:
  Current README/work log now describe a mixed policy; all four `tracy/layer*/provenance.json` files include `compute_policy_audit`; direct CSV parsing confirms the documented HiFi2 BF16xBF16 dense row counts/times plus HiFi4 families.
  Affected path:
  Final profiler evidence and downstream precision/performance interpretation.
  Control or comparison:
  CSV rows and provenance agree with the remediated README/work-log tables.
  Likely subsystem:
  Documentation/evidence reconciliation.
  Investigation performed:
  Parsed all four prefill/decode perf CSVs by math fidelity and inspected the remediated docs/provenance.
  Resolution:
  fixed

- Observed anomaly:
  6,616-token evidence is capacity evidence, while 6,561-token evidence is nonzero PCC correctness.
  Evidence:
  `final_capacity_probe_layer4_seq6616.json` uses `--skip-reference --device-zero-input` and passes as a capacity fit/run; `final_capacity_layer4_seq6617.json` fails adjacent DRAM allocation; `long_context_oracle_layer4_seq6561.json` uses deterministic nonzero BF16 input and passes attention PCC 0.999940919.
  Affected path:
  Context contract and long-context claims.
  Control or comparison:
  README/work log/context contract now explicitly distinguish 6,616 capacity from 6,561 correctness.
  Likely subsystem:
  Capacity documentation.
  Investigation performed:
  Parsed `context_contract.json`, final capacity artifacts, and long-context oracle.
  Resolution:
  controlled

- Observed anomaly:
  mHC stream-collapse matmul looked faster on layer 0 but was not numerically equivalent across layer kinds.
  Evidence:
  `candidate_hc_collapse_matmul_layer0_seq33.json` passed at 6.198 ms decode; `rejected_hc_collapse_layer2_seq5.json` records decode PCC 0.988779955 below the 0.995 bar. Final `_hc_pre` retains FP32 multiply plus sum, and `final_layer2_permuted_seq5.json` passes.
  Affected path:
  mHC reduction fusion candidate.
  Control or comparison:
  Restored exact reduction passes all final layer-kind gates.
  Likely subsystem:
  mHC numerical equivalence.
  Investigation performed:
  Inspected rejection artifact, final source, and refreshed final PCC artifacts.
  Resolution:
  controlled

- Observed anomaly:
  Near-8K capacity successes are stale relative to the final exact graph.
  Evidence:
  README/work log classify `capacity_probe_*` and `capacity_boundary_*` as invalid-collapse-period diagnostics; final exact boundary is `final_capacity_probe_layer4_seq6616.json` pass / `final_capacity_layer4_seq6617.json` fail.
  Affected path:
  Capacity claims.
  Control or comparison:
  `doc/context_contract.json` records the refreshed final 6,616 boundary and 1,048,576 decode.
  Likely subsystem:
  Stale artifact classification.
  Investigation performed:
  Parsed capacity artifacts and checked refreshed documentation.
  Resolution:
  controlled

- Observed anomaly:
  Fused full-context oracle skips reseeding repeated aliases of shared packed cache tensors.
  Evidence:
  `tests/run_fused_full_context_oracle.py` avoids reseeding duplicate tensor IDs; layer 2/4 artifacts record `shared_fused_cache` aliases.
  Affected path:
  Full-context oracle adaptation for packed compressor histories.
  Control or comparison:
  First alias seeds the packed cache width; full-context artifacts verify exact physical samples, finite updates/output, deterministic replay, and attention PCC for layers 0/2/3/4.
  Likely subsystem:
  Oracle adaptation for intentionally aliased fused caches.
  Investigation performed:
  Read the wrapper and inspected full-context artifacts.
  Resolution:
  controlled

## Scope Inspected

- Goal/skill paths:
  - `/home/ttuser/deepseekv4flash/artifacts/session_logs/multigoal-decoder/02-02-fused-decoder.prompt.txt`
  - `.agents/skills/stage-review/SKILL.md`
  - `.agents/skills/graph-fusing/SKILL.md`
  - `.agents/skills/tt-device-usage/SKILL.md`
- Code paths:
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/tt/fused_decoder.py`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_fused_decoder.py`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_decoder_gate.py`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_full_context_oracle.py`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_long_context_oracle.py`
- Artifact/doc paths:
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/context_contract.json`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/README.md`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/work_log.md`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/artifacts/*.json`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/tracy/layer{0,2,3,4}/{prefill_perf_report.csv,decode_perf_report.csv,provenance.json,runner_metrics.json,ops.csv.xz}`
  - `models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/watcher/layer4/generated/watcher/watcher.log.xz`
- Commands run:
  - `git status --short --branch`
  - `git diff --stat`, `git diff --cached --stat`, `git diff --name-status`, `git diff --cached --name-status`, `git diff --check`
  - `sed`/`rg` inspections over the goal, skills, docs, tests, source, and artifacts
  - Python JSON/CSV artifact parsers over final, candidate, capacity, full-context, watcher, provenance, runner, and profiler CSV files
  - `xz -t models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/watcher/layer4/generated/watcher/watcher.log.xz`
  - `PYTHONPATH=build_Release python_env/bin/python -m pytest -q models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_fused_decoder.py`
  - `python_env/bin/python -m py_compile ...`
  - `python_env/bin/python -m json.tool ...`

## Residual Risk

- Single-chip exact prefill above 6,616 remains a real DRAM-capacity limit for the current exact mHC representation; later optimized or multichip stages may revisit it, but the fused-stage contract records the largest feasible single-chip value and does not reduce the prior functional contract.
- Remaining TTNN-internal layout/tilize/untilize kernels are not proven removable by this stage; candidate head/layout rewrites were measured slower and the docs classify remaining rows as op-contract internals.
