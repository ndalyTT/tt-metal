# Optimized multichip decoder stage review

Date: 2026-08-23
Reviewer: fresh-context xhigh `$stage-review` subagent
Verdict: **clean-pass**

## Required work

None.

## Scope inspected

The reviewer audited stage documentation, source diffs, raw JSON/CSV/log
artifacts, and compact profiler output for:

- real four-device `4x1` Ring fabric and collective execution;
- final layer gates, paired old/final controls, PCC, deterministic trace,
  advancing decode, strict fallback, non-aligned lengths, long prefill, and
  full-context decode;
- operation-topology audit and material families: packed/separate projections,
  residual layout, collective placement, fused MMRS, CCL dtype, persistent
  buffers, activation sharding, DRAM matmul geometry, and precision;
- replicated residual/no inter-layer collective contract and gate-selected
  active-expert MoE execution;
- watcher logs, Tracy/`tt-perf-report` tables, row/device completeness,
  provenance hashes, and AutoFix/AutoTriage lifecycle evidence;
- only the stage-owned diffs in `tt/multichip_decoder.py`,
  `tt/optimized_decoder.py`, `tests/run_multichip_decoder_gate.py`, and
  `tests/test_multichip_decoder.py`.

No hard-check gap or undocumented deferral was found.  Hardware commands were
not rerun during the read-only review; artifact claims were independently
spot-checked against raw JSON, CSV, logs, and source.

## Accepted limitations

- ETH watcher coverage is disabled in the final watcher run.  This is accepted
  because `AUTOTRIAGE.md` and the exact reset/open A/B isolate the anomaly to
  active-ETH application-firmware relaunch before the decoder and fabric-router
  code run.  The scoped watcher still opens all four devices, initializes Ring
  fabric, checks all devices, passes PCC/advancing trace, and closes cleanly.
- The decode win is modest and is reported without hiding prefill variance:
  paired traced decode improves 3.227866 to 3.221315 ms, while per-rank summed
  profiler decode device time improves 3.142602 to 3.111184 ms.

## Residual risk

The remaining risk is operational, not decoder-stage correctness: full ETH
watcher coverage and active-ETH lifecycle repair remain outside this optimized
multichip decoder stage.  The optimized decoder stage satisfies its contract
and is ready for a local stage-owned commit.
