# Stage Review

Verdict: clean-pass

Review date: 2026-08-23 UTC

Stage: multichip decoder

Target: `deepseek-ai/DeepSeek-V4-Flash-0731` on the complete four-p300c
QuietBox2 `MeshShape(4, 1)` target

## Required Work

None.  No required in-scope work remains before the stage-owned local
checkpoint commit.

## Contract Findings

- The implementation is a real `OptimizedDecoder` subclass and locks the
  optimized single-chip precision/profile baseline.  It rejects every mesh
  except the qualified 4x1/TP4 target.  See `tt/multichip_decoder.py:37-58` and
  `tt/multichip_decoder.py:559-605`.
- The tensor plan is internally consistent with source.  Q-B owns 16 of 64
  query heads/rank, grouped O-A owns two of eight groups/rank, O-B owns a
  2,048-wide input slice, and routed/shared expert intermediates own 512 of
  2,048 columns/rank.  The selected decode-only O-A and shared-expert
  DRAM-shard specifications are recorded in `topology_candidates.md:37-101`
  and implemented in `tt/multichip_decoder.py:706-859` and
  `tt/multichip_decoder.py:1288-1327`.
- The boundary contract is replicated BF16 `[B,S,4,4096]` on every rank.
  Attention and combined routed-plus-shared MoE each produce one full-width
  partial and perform exactly one Ring all-reduce on mesh axis 0.  The
  per-rank decode movement is 393,216 bytes/boundary and 786,432 bytes/layer.
  The source sites are `tt/multichip_decoder.py:230-239`,
  `tt/multichip_decoder.py:942-949`, and
  `tt/multichip_decoder.py:1288-1327`; the calculated contract is
  `topology_candidates.md:103-126`.
- Replicated mHC/norm/router/KV/compressor state and TP query/O/expert state
  form a stack-compatible boundary without a per-layer entry/exit conversion.
  Final real-mesh artifacts record rank-equal, finite prefill and decode
  outputs with the exact public `[1,S,4,4096]` / `[1,1,4,4096]` shapes.
- MoE remains gate-selected top-6 execution.  `ttnn.sparse_matmul` consumes
  the selected IDs for gate/up and down; there is no dense 256-expert loop.
  Routed and shared partials are combined before the single MoE all-reduce.
  See `tt/multichip_decoder.py:242-556` and the active-expert algebra/static
  gates in `tests/test_multichip_decoder.py`.
- Cache ownership is correct for the single KV head: local, compressed,
  raw-history, indexer, page-table, row-LUT, and current-position state are
  replicated.  Bounded local/raw rings use device-side
  `cache_position_modulo`, while full compressed/indexer banks retain logical
  one-to-one placement.  CSA explicitly sets `seq_shard_axes=[1]`, preventing
  TP axis 0 from becoming a false sequence axis.  See
  `tt/multichip_decoder.py:111-188`, `tt/multichip_decoder.py:861-971`, and
  `tt/multichip_decoder.py:1123-1179`.
- Identity and reverse periodic page mappings, logical/physical page tables,
  advancing positions, distinct cache slots, wrap overwrite, adjacent writes,
  all-rank cache equality, CSA index selection, and HCA chunked gather are
  exercised on the target mesh.  The populated current-position 1,048,575
  artifacts are
  `final_selected_full_context_layer0_1m_20260823.json`,
  `final_selected_full_context_layer4_1m_20260823.json`, and
  `final_selected_full_context_layer3_1m_20260823.json`; their independent
  gathered-attention PCCs are 0.999695079, 0.999785988, and 0.999924936.
- Non-aligned logical lengths are not exposed as an aligned-only API.
  S=5, S=33, and S=129 cover small/tile/page/window tails; advancing positions
  8,193, 8,194, and 1,048,575 cover long non-aligned cache positions.  Internal
  padding is sliced at the public boundary.
- The final selected topology is `grouped_o_a_split_shared_dram`.  Decode uses
  two exact B=1 O-A DRAM-sharded projections plus DRAM-sharded shared gate/up
  and down; prefill preserves the optimized interleaved graph.  The corrected
  decode-only family wins the coherent real-hardware layer-4 A/B and is the
  source default.  `topology_candidates.md:128-170` records the A/B; the
  residual, reduce-scatter, MMRS, and AGMM alternatives have exact consumer,
  movement, and program-contract rejections in
  `topology_candidates.md:192-272`.
- Final real-fabric HF gates cover every meaningful layer kind: layer 0
  sliding/hash, layer 2 CSA/hash, layer 3 HCA/learned, and layer 4 CSA/learned.
  Every run uses reverse tables, two advancing positions, strict fallback
  throwing, 100 deterministic warmed trace replays, and all-rank equality.
  Prefill/decode PCC pairs are 0.995942434/0.996004679,
  0.999171039/0.998348498, 0.997736818/0.998691779, and
  0.998510129/0.999299612 in
  `final_selected_layer{0,2,3,4}_*_20260823.json`.
- Direct TTNN-to-TTNN comparisons against the single-chip
  `OptimizedDecoder` cover prefill, decode, repeated decode, and two advancing
  steps.  All 20 tensor comparisons have matching shapes, no missing/extra
  output, and pass 0.995 PCC.  The minimum layer PCCs are 0.999681553,
  0.998478721, 0.998013313, and 0.998190519 under
  `direct_baseline/final_selected_20260823/`.
- The S=8,192/max-context=1,048,576 selected run passes HF PCC
  0.997754938/0.998861961 and direct optimized PCC
  0.999557576/0.999400797 for prefill/decode, with deterministic trace replay,
  advancing cache positions, and equal finite ranks.  Its artifacts are
  `final_selected_layer4_seq8192_1m_20260823.{json,log}` and
  `direct_baseline/final_layer4_seq8192_1m_compare_20260823.json`.
- Warmed latency comparisons are like-for-like on layer, sequence length,
  input seed, page tables, max context, batch, trace replay count, strict
  fallback mode, and selected precision.  `performance_summary.csv` reports
  all four representative rows.  Decode speedups are 1.2313x, 1.1953x,
  1.2274x, and 1.1920x; the S=8,192 cache case reports a separately classified
  4.3904x decode speedup.  Layer-2 small-S and S=8,192 prefill regressions are
  disclosed rather than hidden.
- Final-source Tracy evidence under
  `tracy/20260823/final_selected_layer4_seq33/` contains compressed raw ops,
  merged/per-device human-readable and CSV reports, signposts, runner metrics,
  console, and hash-complete provenance.  Independent parsing found 1,278
  rows/rank for prefill and 504 rows/rank for decode, no null device times or
  duplicate `(device, global-call-count)` keys, and the expected four CCL
  rows/rank (two all-reduces lowered to reduce-scatter plus all-gather).
  Selected decode device time is 3,142.602 us; CCL is 44.756 us / 1.42%, while
  data/layout/cache is the largest category.  Profiler rows show the claimed
  LoFi BF16 x BFP4 matmuls.
- The exact selected watcher run is separate from profiler collection.
  `watcher/20260823/final_selected_layer4_seq33/runner_metrics.json` records a
  completed strict-fallback graph and deterministic trace; `watcher.log.xz`
  has no assert, trip, NoC-stall, error, fatal, hang, deadlock, or timeout
  signature, and the console records a clean close.
- `doc/context_contract.json` retains 1,048,576-token logical decode support
  and recalculates cache and TT-resident weight memory for TP4.  The exact
  full-stack batch-one cache is 4,252,943,904 bytes/rank.  The current
  all-resident decoder total is 57,466,171,584 bytes/rank, which exceeds the
  33,910,295,552-byte production allocator by 23,555,876,032 bytes.  Routed
  BFP4 experts plus the accepted cache alone already exceed it by
  9,299,343,904 bytes.  The largest decoder-only prefix with all 43 caches
  resident is 23 layers (`0..22`), 32,728,492,224 bytes before non-decoder
  tensors and runtime slack.  This is sufficient evidence that all-resident
  43-layer execution is physically impossible on this mesh; the later full
  model must stream weights/layers or qualify another residency strategy,
  without reducing logical context.
- Scope is clean: implementation changes are model-local to
  `tt/multichip_decoder.py`, its adapters/tests, the optimized-gate direct
  capture adapter, `doc/context_contract.json`, and multichip-decoder evidence.
  No full-model or vLLM implementation was started.  The final staged set has
  exactly 280 paths / 46,771,776 bytes, all in that allowlist; no `capture/`,
  `.agents/`, model-local `tools/`, full-model, or vLLM path is staged.  The
  raw Tracy capture directories, `.agents/`, and model-local `tools/` files
  remain untracked and outside the stage-owned commit.
- Evidence packaging is byte-preserving and narrowly scoped.  The directory-
  local `doc/multichip_decoder/.gitattributes` unsets Git's whitespace check
  only for fixed-width `*.log` evidence and Tracy-generated `*.csv` / `*.txt`
  reports.  All 122 staged logs and all 45 staged Tracy CSV/text reports
  resolve that attribute; source, Markdown, and compact CSVs do not.  Every
  staged index blob matches the unfiltered worktree byte hash, and
  `git diff --cached --check` passes.

## Other Concerns

- The original dual-ERISC fabric launch still fails before mesh open at the
  local router notification barrier.  This does not affect the qualified
  target: the production adapter selects the supported single-ERISC mode
  before TTNN import, retains all Ring links, uses the measured 8 KiB payload,
  and passes exact four-rank collective, model, trace, profiler, and watcher
  controls.  It remains a firmware lifecycle limitation, not a hidden model
  fallback.
- The accepted watcher disables active-Ethernet watcher inspection while the
  real Ethernet fabric remains enabled.  The active-ETH watcher control
  completed model/trace work and failed only during teardown.  This limitation
  is explicit and does not invalidate the clean selected-source model/watcher
  run.
- The final decode perf report has one 268,080.865-us host op-to-op gap.  This
  invalidates its `Total %` timeline attribution, not device-op durations.
  The stage correctly uses complete per-device counts and summed device time
  for attribution and the warmed runner JSONs for latency.
- Batch-one is the current multichip hardware qualification.  The inherited
  independent-lane code supports larger configured batches, but batch capacity
  multiplies the documented 1M cache bytes and remains a later full-model
  sizing concern.  No larger-batch claim is made by this stage.

## Hard-Check Gaps

- No active-Ethernet-watcher clean teardown exists, and no dual-ERISC fabric
  repair exists.  Both are explicitly outside the selected single-ERISC/8 KiB
  production runtime and have evidence-backed controls rather than unexplained
  failures.
- A full 43-layer runtime is intentionally absent because the stage is decoder
  only and the exact resident audit proves it cannot be all-resident on this
  mesh.  The replicated layer-boundary contract and full weight/cache sizing
  are the required handoff to the later full-model streaming design.

Neither gap hides a missing requirement for the selected decoder target.

## Anomaly Ledger

- Observed anomaly: dual-ERISC Ring and Torus fabric launches time out before
  mesh open.
  Evidence: `AUTOTRIAGE.md`,
  `triage/canonical_quietbox_fabric_smoke_20260822.md`,
  `triage/torus_xy_quietbox_fabric_smoke_20260822.md`, and
  `triage/live_sync_capture_words_20260823.log`.
  Affected path: rejected dual-ERISC firmware launch only.
  Control or comparison: exact single-ERISC four-rank CCL smoke and all final
  selected layer artifacts.
  Likely subsystem: dual-ERISC local NoC router-notification lifecycle.
  Investigation performed: AutoTriage plus AutoFix refuted configuration,
  topology, routing-plane, and stale-runtime hypotheses and captured the zero
  sync word with remote handshake complete.
  Resolution: controlled; production selects single ERISC and 8 KiB payload.
- Observed anomaly: active-ETH watcher times out during teardown.
  Evidence: `watcher/20260823/layer4_seq33/failed_active_eth_watcher.log.xz`.
  Affected path: watcher inspection of active Ethernet cores during close.
  Control or comparison: selected-source watcher run with only ETH inspection
  disabled; real CCL/fabric remains active and the graph closes cleanly.
  Likely subsystem: Ethernet firmware/watcher teardown lifecycle.
  Investigation performed: scoped watcher rerun, string audit, post-run device
  inventory, and separate production/profiler controls.
  Resolution: controlled and explicitly limited.
- Observed anomaly: the first final-source profiler capture dropped 60 markers
  with the 48,000-byte/RISC default buffer.
  Evidence:
  `tracy/20260823/failed_48k_final_selected_layer4_seq33/tracy_console.log`.
  Affected path: profiler evidence collection, after model completion.
  Control or comparison: 240,000-byte/RISC (`--op-support-count=5000`) rerun.
  Likely subsystem: device profiler buffer capacity.
  Investigation performed: AutoFix isolated buffer size; accepted capture has
  complete equal per-rank rows and no dropped-marker warnings.
  Resolution: fixed.
- Observed anomaly: one final decode report host timeline gap is 268,080.865
  us.
  Evidence:
  `tracy/20260823/final_selected_layer4_seq33/decode_perf_report_per_device.csv`.
  Affected path: report `Total %` only.
  Control or comparison: complete per-device row counts/durations and warmed
  runner latency.
  Likely subsystem: profiler host timestamp/signpost capture.
  Investigation performed: null, duplicate-key, row-count, and device-duration
  audits.
  Resolution: controlled; corrupt timeline attribution is not used.
- Observed anomaly: HCA's monolithic 8,320-row cache gather is non-finite and
  incorrect.
  Evidence: `final_selected_full_context_layer3_1m_20260823.json`.
  Affected path: rejected monolithic gather.
  Control or comparison: production 1,024-row chunked gather is exact and
  finite and the independent attention oracle passes PCC 0.999924936.
  Likely subsystem: large TTNN embedding/gather geometry.
  Investigation performed: exact full compressed-bank seed plus monolithic
  versus chunked gather comparison.
  Resolution: fixed by the inherited production chunked gather.
- Observed anomaly: all-resident 43-layer decoder weights plus 1M cache exceed
  p300c DRAM.
  Evidence: `capacity_weights.csv`, `cache_capacity.csv`, production allocator
  totals, and `doc/context_contract.json:622-710`.
  Affected path: future all-resident full-model assembly, not the delivered
  decoder math/cache contract.
  Control or comparison: tile-exact TT residency, duplicate-removal and
  no-RoPE counterfactuals, and prefix enumeration.
  Likely subsystem: hard DRAM capacity after MXFP4 checkpoint weights are
  repacked to TT BFP4_B tiles.
  Investigation performed: exact per-group/per-layer/per-stack accounting.
  Resolution: controlled; retain 1M logical context and require streaming,
  more hardware, or a separately qualified residency scheme later.
- Observed anomaly: `capacity_weights.csv` initially parsed as 7-10 columns
  because 11 comma-containing shape/formula fields were unquoted.
  Evidence: reviewer Python `csv.reader` audit.
  Affected path: machine-readable capacity evidence only.
  Control or comparison: repaired file parses as exactly 52 rows x 7 columns;
  all 23 compact CSV artifacts are rectangular.
  Likely subsystem: evidence serialization.
  Investigation performed: strict CSV parse before and after quoting fields.
  Resolution: fixed during review; no numeric value changed.
- Observed anomaly: fixed-width captured logs and tt-perf-report CRLF CSV/text
  output initially triggered staged whitespace warnings.
  Evidence: `doc/multichip_decoder/.gitattributes` and the staged diff audit.
  Affected path: repository packaging checks only.
  Control or comparison: all 280 index blobs match their unfiltered worktree
  byte hashes; normal whitespace checks remain active for implementation,
  Markdown, JSON, and compact CSV paths.
  Likely subsystem: Git's generic trailing-space/CRLF checker applied to exact
  generated evidence formats.
  Investigation performed: `git check-attr` over every affected staged path,
  index/worktree object comparison, allowlist audit, and
  `git diff --cached --check`.
  Resolution: fixed with a directory-local attribute; no evidence byte was
  rewritten.
- Observed anomaly: host/static pytest exits zero but nanobind reports shutdown
  reference-leak diagnostics.
  Evidence: reviewer host-only pytest output, 22 passed.
  Affected path: Python binding interpreter teardown, with no device open.
  Control or comparison: all assertions pass and the process exits zero.
  Likely subsystem: existing nanobind binding lifetime diagnostics.
  Investigation performed: classified against test exit and device scope.
  Resolution: controlled; unrelated to decoder correctness or device state.

## Scope Inspected

- Goal/skill paths: original user multichip-decoder contract;
  `.agents/skills/stage-review/SKILL.md`;
  `.agents/skills/multichip/SKILL.md`;
  `.agents/skills/tt-device-usage/SKILL.md`; and
  `tech_reports/LLMs/llms.md` section 3.3.
- Artifact paths: `doc/context_contract.json`;
  `doc/multichip_decoder/{README.md,work_log.md,topology_candidates.md,capacity_weights.csv,cache_capacity.csv,performance_summary.csv}`;
  final selected short/long/full-context JSON/logs; final direct-baseline JSONs;
  final Tracy/provenance reports; final watcher artifacts; and fabric
  AutoTriage/AutoFix evidence.
- Code paths: `tt/multichip_decoder.py`, `tt/optimized_decoder.py`,
  `tt/functional_decoder.py`, `tests/run_multichip_decoder_gate.py`,
  `tests/run_multichip_full_context_oracle.py`,
  `tests/direct_output_capture.py`, `tests/run_optimized_decoder_gate.py`,
  `tests/test_multichip_decoder.py`, and
  `tests/test_direct_output_capture.py`.
- Commands run: source/doc inspection with `rg`, `sed`, and `nl`; all compact
  JSON parse audit with `jq`; source/artifact SHA-256 verification; profiler
  CSV row/device/CCL/dtype audit; watcher compressed-log signature audit;
  strict rectangular parse of all 23 compact CSVs; `git diff --check`;
  staged path allowlist/count/size and raw-blob identity audits;
  `git check-attr` over all 122 logs and 45 Tracy CSV/text reports;
  `git diff --cached --check`; Python compilation of
  `tt/multichip_decoder.py`; and the two stage-owned host/static pytest files
  (22 passed).  No hardware was opened or reset by this review.

## Residual Risk

- The selected runtime depends on the single-ERISC fabric override until the
  dual-ERISC firmware lifecycle is repaired.
- The future full-model stage must implement and measure explicit weight/layer
  streaming (or another qualified placement); this review does not treat the
  mathematically impossible all-resident plan as delivered.
- Small-S layer-2 prefill and the S=8,192 prefill case are slower than the
  single-chip baseline.  These measured regressions are preserved in the final
  tables.  Decode, the target autoregressive path, improves for all four layer
  kinds, and the selected exact projection family reproduces its A/B gain.
- Current target-mesh evidence qualifies batch one.  Larger inherited
  independent-lane batches remain a full-model memory/performance concern.

These risks are explicit, controlled, and do not leave an unmet requirement in
the multichip decoder stage.
