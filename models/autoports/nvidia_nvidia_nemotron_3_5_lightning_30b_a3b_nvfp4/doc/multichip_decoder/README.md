# Multichip decoder — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 03 of the autoport pipeline: the stage-02 optimized decoder
(`tt/optimized_decoder.py`) parallelized across the QuietBox2 Blackhole mesh —
2 x p300c boards = 4 chips in a physical Ethernet ring, opened as
`MeshShape(1, 4)` with `FABRIC_1D_RING` and Ring-topology collectives.

- Implementation: `tt/multichip_decoder.py` (same public prefill/decode/
  paged-KV contract as the optimized decoder; replicated mesh activations)
- Plan + measured CCL characterization + rejected alternatives:
  `mesh_plan.md` (written before the final path was coded)
- Tests: `tests/test_multichip_decoder.py` (functional matrix + vs-single-chip
  PCC + stacked-kind chain), `tests/test_multichip_no_host_fallback.py`,
  `tests/test_multichip_long.py` (1M context on the mesh)
- Bench: `tests/bench_multichip.py`; perf artifacts:
  `tests/run_perf_collection_multichip.sh`
- Work log (steps, hangs, bug isolations, hardware notes): `work_log.md`

## Strategy (summary; full table in mesh_plan.md)

1D tensor parallelism (TP=4) with a replicated residual and **one collective
per layer** (measured CCL floor ~8 us/op, decode all-reduce ~35 us — CCL count
dominates at decode):

- decode all-reduce = `all_gather_async(dim=0)` + `fast_reduce_nc` (L1);
  prefill all-reduce = `reduce_scatter_minimal_async(dim=3)` +
  `all_gather_async` at 1 link (the 2-link composite intermittently corrupts —
  see Known issues).
- attention: 8 Q heads + 1 local KV head per device (each of the 2 GQA KV
  heads duplicated on a device pair); per-device paged KV cache bytes halve.
- mamba2: group-parallel (2 of 8 groups per device); packed in_proj/conv
  repacked host-side to per-device `[gate|x|B|C|dt]`; gated group-RMSNorm is
  per-group -> device-local; per-device SSM state (B, 2, 512, 128) fp32.
- MoE: active-expert TP — the router runs replicated (bitwise-identical on
  all devices), every device runs all 6 gate-selected experts on a 1/4-wide
  intermediate slice (stage-02 padding 1856->1920 divides exactly: 480/device).
  The exact static nnz=6 batch-1 sparse contract is preserved per device.
  Gate-selected active-expert execution is unchanged (no dense-all-expert
  fallback).

The layer contract is replicated DRAM-interleaved activations, identical for
all three kinds, in and out — stacked layers compose with no boundary
conversion (validated by the on-device mamba->moe->attention chain test and a
per-layer all-devices-identical replication assert in every test readback).

## Headline results (warmed, single layer, batch 1, ctx 2048, traced decode)

| kind | prefill S=2048 | | traced decode /step | | decode / prefill speedup |
|---|---|---|---|---|---|
| | single-chip | multichip | single-chip | multichip | |
| attention | 2.0 ms | **1.1 ms** | 138 µs | **118 µs** | 1.17× / 1.8× |
| mamba | 24.2 ms | **8.7 ms** | 373 µs | **309 µs** | 1.21× / 2.8× |
| moe | 168.4 ms | **92.5 ms** | 530 µs | **413 µs** | 1.28× / 1.82× |

Full 52-layer stack estimate: decode 21.6 → **17.3 ms/token** (1.25×, 31%
efficiency on 4 chips); prefill S=2048 ≈4.45 → **2.33 s** (1.9×, 48%).
Decode is launch-latency-bound (hidden 2688, M=1-tile matmuls, ~50-op layers,
replicated router chain, ~35 µs/layer all-reduce floor) — see mesh_plan.md
for the quantified breakdown and tracy/<kind>/ for the op tables. Wall-clock
runs: `bench_multichip_{kind}.log` (32 traced replays, final default policy)
vs `bench_singlechip_{kind}.log` (same harness, 1x1 mesh, same day).

## Correctness

- **Multichip vs single-chip TTNN baseline** (identical synthetic weights,
  inputs, permuted page tables, positions; baseline generated in a separate
  1x1 process): S=333 non-aligned prefill + 3 decode steps —
  attention 0.999999 / 0.9999997, moe 0.99999 / 0.99999,
  mamba 0.99996 / 0.99995 (`pytest_main.log`).
- **Functional matrix vs fp32 CPU reference** (`pytest_main.log`, 42 passed,
  1 intentional skip): prefill+decode at S ∈ {32,128,129,333,1000}, B=2
  single-call prefill, 4-user staggered decode, batch-32 decode, traced
  decode (8 steps + bitwise replay determinism), 96-replay traced stress,
  bitwise run-to-run determinism (collectives included), chunked prefill,
  stacked mamba→moe→attention on-device chain, and **real checkpoint
  weights**: mamba 0.9997/≥0.9983, attention 0.99997/≥0.99989,
  moe 0.9993/≥0.9992 (bar 0.995). Every readback asserts all 4 devices hold
  bitwise-identical replicated outputs.
- Long context on the mesh (`pytest_long.log`, 3 passed): decode at position
  1,048,575 over a fully populated per-device 1M bfp8 paged cache PCC
  0.99986; non-aligned 511-token continuation chunk at chunk_start 1,048,064
  PCC 0.99841; one-shot 32K prefill PCC 0.99999; mamba 4×32K chunked state
  carry PCC 0.9897 flat (synthetic diagnostic bar) — all at stage-02
  single-chip levels, with per-device KV bytes halved.
- Fallback audit: `pytest_no_host_fallback.log` (3 passed). Watcher:
  `pytest_watcher.log` + `watcher/generated_watcher/watcher.log` — clean;
  run with `TT_METAL_WATCHER_DISABLE_ETH=1` because watcher instrumentation
  does not fit the fabric ACTIVE_ETH kernel-config buffer
  (`Program size (27920) too large for kernel config buffer (25600)`), so
  eth-core coverage is structurally unavailable with fabric enabled — all
  worker/dispatch cores (all model kernels) are fully watched.

## tt-perf-report conclusions (tracy/<kind>/{prefill,decode}_perf_report.txt)

- **Communication**: one CCL pair per layer as designed. Decode:
  `AllGatherAsyncDeviceOperation` ~20-27 µs + fully-overlapped
  `fast_reduce_nc` (AR-reduce variants measured identical e2e — work_log
  step 8). Prefill: `ReduceScatterMinimalAsync` + `AllGatherAsync` at 1 link
  (127 µs + gather at the S=512 MoE window). No unplanned collectives, no
  resharding between layers (stacked chain test).
- **DRAM/compute**: dominant dtype/fidelity rows unchanged from stage 02
  (`LoFi BF16 x BFP4` projections, `LoFi BFP8 x BFP4 => BFP8` experts with
  `active=6/128`, `BF16, BFP8` SDPA). Decode DRAM-sharded/1D-mcast matmuls
  read ¼ weight bytes per device. `SLOW` markers: the M=1-tile decode
  matmuls (shape-inherent), the 4-core fp32 router gate, and the 15-core
  MoE up sparse (structural — see named limitations).
- **Data movement**: mamba remains small-op/launch-bound (reshape/slice/
  typecast chains inherited from stage 02, now on ¼-size tensors); the
  MoE dense-over-E combine (multiply + expert-sum on (1,E,32,2816)) is the
  largest non-shrinking data-movement block (~50 µs device time, partially
  overlapped).

## Known issues found during this stage (staged for upstream filing)

1. **Submesh ops interleaved with mesh CCLs deadlock**
   (`tests/repro_submesh_ccl_hang.py`): running any op on a 1x1 submesh of the
   1x4 mesh, then a `reduce_scatter_minimal_async` on the parent mesh, hangs
   the CCL (writer in `noc_semaphore_wait_min`; triage in
   `triage/hang1_rs_prefill_callstacks.txt`). Workaround: the single-chip
   baseline comparison runs in a separate process
   (`tests/gen_singlechip_baseline.py`).
2. **2-link rs->ag composite corruption**
   (`tests/repro_rs_ag_links2_corruption.py`): at `num_links=2` the composite
   corrupts devices 1/3 (maxerr ~6 or NaN) on every other invocation; both
   ops are individually stable at both link counts. Pinned to 1 link.
3. **Under-covered batched-matmul configs silently compute garbage**
   (`tests/repro_bmm_undercovered_grid.py`):
   `MatmulMultiCoreReuseProgramConfig` with grid_cores x per_core_M <
   total M tiles produces garbage with no validation error (hit via the
   stage-02 `_bmm_cfg` heuristic at TP-local batch counts; fixed locally with
   `_bmm_cfg_exact`).
