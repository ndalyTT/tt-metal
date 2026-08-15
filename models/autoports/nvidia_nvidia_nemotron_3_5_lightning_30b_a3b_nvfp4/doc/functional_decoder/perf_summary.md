# Functional decoder performance (warmed, single layer, 1×1 Blackhole p300c, batch 1)

Measured windows (Tracy signposts): one warmed prefill at S=2048 (compile run excluded) and
32 warmed traced-decode replays. Collection: `tests/run_perf_collection.sh <kind>` →
`python -m tracy -r -p -v -m pytest tests/test_perf.py -k <kind>`; per-kind artifacts under
`tracy/<kind>/`: raw `ops.csv`, filtered `{prefill,decode}_perf_report.csv`, human-readable
`{prefill,decode}_perf_report.txt`, `tracy_run.log`, `provenance.txt` (source CSV path,
UTC timestamp, git SHA).

Units: filtered tt-perf-report CSV `Device Time` column is in **microseconds** (verified:
prefill device sums match wall-clock within ~2%).

| kind | prefill S=2048 wall | prefill device sum | decode wall/step | decode device/step (32 replays) |
|---|---|---|---|---|
| mamba | 51.0 ms (40.1K tok/s/layer) | 50.10 ms (121 ops) | 885 µs | 420 µs (1198 ops total) |
| attention | 5.1 ms (401K tok/s/layer) | 4.20 ms (9 ops) | 287 µs | 268 µs (384 ops total) |
| moe | 924.6 ms (2.2K tok/s/layer) | 923.1 ms (240 ops) | 2664 µs | 1616 µs (1058 ops total) |

Notes for the optimization stage:

- MoE prefill dominates (924 ms @ 2048 tokens): the sparse_matmul path computes near-dense
  expert work in prefill (group-union sparsity over 32-token groups with top-6 of 128).
- Mamba decode is many small ops (37 ops/step) — fusion/L1 residency is the obvious lever.
- Attention decode 268 µs/step at a 2048-token cache; k_chunk pinned to 512 max (accuracy,
  see work_log step 12).
- All matmuls run HiFi4 + fp32 accumulation (functional-stage default; no dtype/fidelity
  tuning yet), activations/weights bf16, DRAM interleaved.
