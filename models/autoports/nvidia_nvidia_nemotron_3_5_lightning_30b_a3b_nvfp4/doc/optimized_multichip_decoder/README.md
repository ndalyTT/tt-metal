# Optimized multichip decoder — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 04 of the autoport pipeline: the stage-03 multichip decoder
(`tt/multichip_decoder.py`, TP=4 on the 1x4 QuietBox2 Blackhole ring,
FABRIC_1D_RING, Ring CCLs) optimized **in place**. Same public
prefill/decode/paged-KV contract; the decode inter-layer residual contract
changes (see below). All selected knobs are `MultichipPolicy` defaults with
the measured evidence cited inline; `work_log.md` has the step-by-step
record including the candidate table, CCL row table, probes, rejections,
and two hardware incidents.

## Headline (warmed, single layer, batch 1, ctx 2048, traced decode, final default path)

| kind | prefill S=2048 before → after | traced decode /step before → after | decode Δ |
|---|---|---|---|
| attention | 1.2 ms → **1.0 ms** | 118 µs → **106 µs** | −10 % |
| mamba | 8.3 ms → **8.3 ms** | 309 µs → **298 µs** | −4 % |
| moe | 92.6 ms → **89.6 ms** | 413 µs → **348 µs** | −16 % |

Before = stage-03 defaults reproduced this session (`baseline_<kind>.log`);
after = final default policy (`final_default_bench.log`, correctness PCC
printed in the same runs). 52-layer stack estimate: decode 17.3 →
**~15.5 ms/token** (single-chip 21.6 → cumulative 1.39×); prefill S=2048
2.33 → **~2.26 s**. MoE warmed-prefill single-shot readings vary ±2 ms
run-to-run; decode numbers are 32-replay traced means.

## What changed (all policy-gated; defaults = winners)

1. **MoE routed combine as one matmul** (`moe_combine_matmul`, in
   `_MoEMixer._experts`): `routed = A @ view(down, (1,1,E*32,hidden_pad))`
   with `A = (w @ R) * IdMask` built from two constant tensors. Replaces
   the dense-over-E broadcast multiply (45 µs) + expert-sum (15 µs) +
   weight permute (7 µs) with two small ops + one pass over the down
   tensor (~22 µs). Decode 413 → 367 µs; prefill −3 ms. Inactive-expert
   garbage is annihilated exactly by zero weights (BFP8 has no NaN/Inf).
   Geometry swept under the final dtypes: `moe_combine_ibw` 8/16/32 →
   368/360/387 (16 kept); LoFi vs HiFi2 → equal speed, HiFi2 kept.
2. **BFP8 all-reduce payloads** (`ccl_bfp8_decode/prefill` — the deferred
   stage-03 candidate): decode payload written directly by the output
   projections (`_ar_payload_dtype`; no added typecast op), prefill
   typecast once before rs+ag. Decode AG row 26.5 → ~18 µs; attention
   prefill 1.2 → 1.0 ms.
3. **Persistent decode AG output** (`ar_persistent`,
   `persistent_output_tensor`, preallocated at init): −2..3 µs/step.
4. **Sharded residual inter-layer contract** (`resid_sharded_io`):
   decode layer I/O is replicated **width-sharded L1** on the
   `resid_cores=28` grid; entry accepts either layout. Removes both
   boundary conversions per stacked layer. **Full-model bringup must keep
   handing the width-sharded residual from layer to layer** (prefill I/O
   stays replicated DRAM-interleaved).
5. **Router**: BF16 gate weights (`router_bf16`; fp32 logits, HiFi4) —
   top-k selections bit-identical on synthetic and real weights (router
   fp32 control run has identical PCC to 16 digits), −7 µs. Router chain
   anchored in L1 for decode-size routes (`router_l1`), −8 µs; at prefill
   T it measured +1.9 ms, so it is gated to `T == TILE`.

Combined MoE decode: 413 → 348 µs with unchanged active-expert semantics
(gate-selected top-6 of 128, exact static `nnz=6` batch-1 sparse contract,
`ttnn.sparse_matmul` path untouched).

## Correctness (final default path)

- Functional matrix vs fp32 CPU reference: **42 passed, 1 intentional
  skip** (`pytest_main.log`) — S ∈ {32,128,129,333,1000} prefill+decode,
  B=2 single-call prefill, 4-user staggered decode, batch-32 decode,
  traced decode + 96-replay stress, bitwise run-to-run determinism
  (collectives included), chunked prefill, stacked mamba→moe→attention
  on-device chain, real checkpoint weights. Every readback asserts all 4
  devices hold identical replicated outputs.
- Real weights (bar 0.995, `realweight_final_policy.log` +
  `pytest_main.log`): attention 0.99997 pf / 0.99999 dec; mamba 0.99972 /
  0.99951-0.99986; moe 0.99914 / 0.99900-0.99944. The small MoE delta vs
  stage-03 (0.9993/0.9992) is fully attributed to the BFP8 payload/combine
  dtype — a router-fp32 control produced bit-identical PCCs.
- Long context (`pytest_long.log`, 3 passed): 1M decode 0.99985,
  non-aligned 511-token continuation at 1,048,064 → 0.99835, one-shot 32K
  0.99999, mamba 4×32K chunked state carry 0.9896 flat — all at stage-03
  levels.
- Non-aligned logical lengths preserved: S=333 in every bench run, S=129/
  333/1000 in the matrix, 511-token continuation at 1M — padding/masking
  stay inside the model path.
- Fallback audit: 3 passed (`pytest_no_host_fallback.log`). Watcher:
  12 passed, `watcher/generated_watcher/watcher.log` clean
  (`TT_METAL_WATCHER_DISABLE_ETH=1`, same fabric ACTIVE_ETH kernel-config
  limitation as stage 03; all worker/dispatch cores watched).

## Inter-layer residual layout contract (for full-model bringup)

- **Decode**: layer input/output = replicated, width-sharded L1
  `(1,1,B,2688)` over the 28-core `resid_cores` grid. No gather, reshard,
  or all-reduce between layers; the single per-layer collective (decode
  all-reduce) sits inside the layer, between the row-parallel output
  projection and the residual add. `decode_forward` accepts DRAM-
  interleaved input too (converts once), so traces fed from host input
  still work.
- **Prefill**: layer I/O = replicated DRAM-interleaved `(1,B,S,2688)`;
  one rs+ag all-reduce inside each layer at 1 link (both link counts are
  corruption-pinned — see Known issues).

## Performance accounting (decode, per device, from the same final runs)

| kind | roofline (weights+state+KV @512 GB/s) | device time (tracy sum/8) | e2e traced | gap |
|---|---|---|---|---|
| attention | 4.04 MB → 7.9 µs | ~92 µs | 106 µs | ~14 µs dispatch |
| mamba | 7.03 MB → 13.7 µs | ~182 µs | 298 µs | ~116 µs dispatch (launch-bound, ~55 ops/step) |
| moe | 12.51 MB → 24.4 µs | ~343 µs | 348 µs | ~0 (device-bound) |

The roofline-to-device gap is explained (not hidden) by named structural
terms: M=1-tile decode matmuls (DRAM-sharded floor = 12 bank cores; 1D
grids capped by N tiles), the dense-E expert tensors (sparse_matmul's
dense output contract: relu² 33 µs + combine pass 22 µs over 21×
overcomputed data), the replicated router chain (~80 µs incl. the probed
25 µs single-core TopK floor), the ~18 µs 1-link AG latency floor, and
per-op dispatch (mamba). See `perf_summary.json`.

## tt-perf-report (tracy/<kind>/{prefill,decode}_perf_report.txt, advice on)

- One CCL pair per layer as designed; AG rows now BFP8 with persistent
  output (17.7-19.8 µs). No unplanned collectives or inter-layer reshards.
- MoE: combine multiply/expert-sum/permute rows are gone; gate matmul row
  9.5 µs (BF16×BF16→FP32, was 14-15 µs FP32×FP32; the nearby ~4.1 µs
  `32x128x4096` row is the combine weight-replication matmul, not the
  gate); TopK 24.6 µs single-core (padding probe: wider inputs are slower
  — 29.5/49.9/89.4 µs at 128/256/512).
- Remaining advice all addressed or evidence-rejected: "HiFi2/HiFi4 with
  BF16 activations" contradicts the real-weight-selected BFP4+LoFi policy
  (stages 02-04 evidence); "subblock 1x1 small" rows are M=1-tile decode
  matmuls and the out_block=(1,1) sparse-matmul corruption pin;
  "in0_block_w=1 small" rows are K=1-tile outer products (ibw=1 is the
  whole K); "place in0 in L1" was adopted for the decode router chain and
  measured-rejected for the mamba persistent state (32K-chunk OOM) and
  prefill-size router tensors.

## Rejected/blocked candidates (full detail in work_log.md)

- `prefill_ag_links=2`: isolated probe stable 32/32, but the real path
  corrupts the replicated contract (maxdiff 0.03/2.9/inf) — extends the
  stage-03 2-link corruption family; pinned to 1 link.
- Fused `matmul_reduce_scatter_async` (prefill row-parallel projections):
  adapted three times (persistent buffers + 3 semaphores + program config,
  then grid rebalance); best 369 µs vs 362-366 separate — the matmul loses
  more grid rows than the RS overlap returns.
- `mamba_state_l1`: −1 µs decode but OOMs the 32K-chunk prefill L1 budget
  (exact allocator failure recorded); DRAM state kept — context contract
  preserved over a decode micro-win.
- `moe_act_dtype=bf16`, `moe_combine_lofi`, `moe_combine_ibw` 8/32, TopK
  padding: measured slower or no gain.
- `router_hifi2` (gate matmul HiFi2 per row advice): no e2e gain
  (347-348 vs 348 µs) and a small real-weight PCC cost (prefill 0.99897 vs
  0.99914) — HiFi4 + fp32 acc kept (`router_hifi2_ab.log`).
- RS-carried (fractured) residual family: decode stays 1-collective —
  column-parallel first projections need full hidden, so the fractured
  contract costs ≥2 CCLs/layer at the measured ~8 µs/op CCL floor plus a
  distributed norm; the family comparison is CCL-count-measured
  (ag+local-reduce 34.6 µs vs rs+ag 48.1 µs for the pair alone,
  stage-03 microbench re-cited), not an immediate-restore strawman.

## Known issues / limitations (named)

1. Decode all-reduce floor ~18 µs/layer (BFP8, 1 link): 2-link composites
   corrupt on this platform (stage-03 repro + this stage's probes).
2. Per-device MoE up sparse_matmul capped at 15 cores (N=480/dev = 15
   tiles, structural 1D-grid limit) — unchanged from stage 03.
3. Replicated router chain ~80 µs incl. single-core TopK 25 µs (probed:
   no faster wide/multi-core path on this build).
4. Mamba decode remains launch-bound (~55 ops/step, ~116 µs dispatch gap).
5. sparse_matmul dense-E output contract forces ~21× overcomputed relu²
   and combine traffic; the combine is now one pass (was two + permute).
6. Watcher cannot instrument fabric ACTIVE_ETH kernels (kernel-config
   buffer size); worker/dispatch coverage complete.

## Context contract

Unchanged from stage 03 (`doc/context_contract.json`): advertised context
1,048,576 with per-device KV halved (1 local KV head/device), verified at
1M decode + 32K one-shot + 128K mamba chunked carry on this stage's final
path. New persistent allocations (combine constants ~1.3 MB DRAM
replicated, decode AG output ≤0.7 MB L1) do not reduce max context; the
one candidate that did (`mamba_state_l1`) was rejected for exactly that
reason.

## Artifacts

- `work_log.md` — steps, candidate table, CCL row table, anomaly ledger,
  incidents/recoveries.
- `baseline_<kind>.log`, `final_default_bench.log`,
  `realweight_final_policy.log` — before/after + real-weight gates.
- `pytest_main.log`, `pytest_no_host_fallback.log`, `pytest_watcher.log`
  (+ `watcher/generated_watcher/`), `pytest_long.log`.
- `tracy/<kind>/` — ops CSVs, advice-on perf reports, provenance.
- `perf_summary.json` — machine-readable summary.
- `tests/probe_stage04_ops.py` — TopK/fused-mm-RS/mixed-links/bfp8 probes.
