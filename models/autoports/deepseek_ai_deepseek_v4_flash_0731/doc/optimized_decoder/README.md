# DeepSeek-V4-Flash-0731 optimized decoder

## Status and scope

`tt/optimized_decoder.py` is the single-device optimized decoder derived from
fused-decoder commit `c2a825d4e3`. The delivered `OptimizedDecoder` is a
distinct runtime class and the default `optimized` policy never selects a
functional fallback. All device gates set
`TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}'`.

This stage is restricted to the optimized decoder, its tests,
`doc/context_contract.json`, and this evidence directory. It does not contain
multichip-decoder, full-model, LM-head, sampling, vLLM, or serving work.

Final profiler and watcher evidence bind source SHA-256
`ed9583f6ebaaa72cc19e9c00820014f6a09cbef75f4fd3d1364241b4738c171c`.

## Delivered policy

| Tensor or operation | Final policy |
|---|---|
| Activations, residuals, outputs | BF16 |
| Dense attention/expert weights | BFP4_B, LoFi, real-weight PCC validated |
| Router and mHC numerically sensitive math | FP32, HiFi4 |
| Sinkhorn | BF16 state; 11 iterations for active batch 1 and 12 for active batch >1 |
| KV/compressed/indexer/history caches | BFP8_B; exact-dtype prefill fill and BF16 decode update |
| Decode norms | explicit L1 width-sharded RMSNorm programs |
| Large decode projections | L1-width activation plus DRAM-width-sharded weight and explicit program |
| Grouped O-A | eight-batch L1-height input plus DRAM-height weight, block 16 batched program |
| Routed experts | exact active top-6 indexed sparse matmul, BFP4/LoFi, 8x4 grid, block 16/subblock 1x4 |
| Shared expert | packed gate/up, DRAM-width-sharded BFP4 weights, L1 activation |
| Prefill MoE | each <=32-row chunk enters L1 once and stays there through routed/shared expert work |
| Attention | dedicated RoPE/paged-cache ops and TTNN `SDPAOperation`; CSA/HCA selection remains device-side |

Layer 0's two same-input Q-A/KV projections are packed. Layers with compressor
and indexer projections retain the larger packed ingress/QR topology. Layer 3's
2,560-wide ingress is now DRAM sharded instead of falling below the former
4,096-wide threshold.

## Measured-path topology audit and dispositions

The pass started from Tracy captures of layers 0, 2, 3, and 4, covering
sliding/hash, CSA/hash, HCA/learned, and CSA/learned respectively.

| Opportunity found in measured path | Candidate or replacement | Decision and evidence |
|---|---|---|
| Repeated same-input attention projections | Packed Q-A/KV and existing compressor/indexer packs versus legal split controls | Layer-0 pack-two improves 2.754120 to 2.704225 ms. Layer-2 packed control improves 4.549 to 4.234 ms. Keep packed. |
| Grouped O-A was the largest decode row at about 460 us | Batched DRAM-sharded program, L1 height shard, BFP4/LoFi, K-block 16/32 | Block 16 improves whole layer 3.137870 to 2.756459 ms and the row to 62.923 us. Block 32 requires 2,077,696 B/core versus 1,572,864 B L1; larger blocks only increase this allocation. |
| Dense BFP4 geometry had inherited a BFP8 choice | Precision-locked BFP4/LoFi c32, c16, and legal c8 block16/8/1 | 3.181857, about 3.141, 3.137870, 3.142296, and 3.291814 ms respectively. c8/block16 is the legal winner where shapes fit. CSA uses c16/block8 after c8/block16 hit real circular-buffer clashes. |
| Layer-3 packed ingress was interleaved because N=2,560 missed a threshold | Lower DRAM-sharding threshold and compare matched layer-3 control | 3.152116 to 3.094560 ms, PCC passes; retain. Fresh row is 22.156 us versus 82.811 us before. |
| Shared expert used plain auto matmuls | Packed DRAM-width-sharded gate/up and down with L1 input | 2.702068 to 2.649028 ms. Row total falls from about 110.3 to 52.829 us; retain. |
| Prefill sparse path repeatedly crossed DRAM for 32 indexed calls | Carry each chunk through an L1 routed/shared expert composite | Warm prefill 23.390548 to 22.099245 ms with unchanged decode; retain. |
| Large-prefill dense and gathered-attention rows used default programs | Adapted explicit 2D programs; first Q-B block16 form exceeded L1, block2 retry completed | Legal retry is 23.688786 versus matched 23.390548 ms; reject. Shape-selected TTNN programs remain faster. |
| Decode norm outputs immediately returned to DRAM | Phase-local Q carry; broad residual/mHC/FFN carries | Local/HCA Q carry gives 2.704225 to 2.702068 ms and remains. Broad carry is 3.257172, mHC-norm L1 is 3.151800, and FFN/router L1 is 2.696395 versus final 2.647417; reject. CSA Q carry is invalid after adapted retries because its full-grid Hadamard/indexer circular buffers overlap the retained shard. |
| Routed MoE dominated prefill/decode | BFP8/HiFi4 then real-weight BFP4/LoFi, 64/32/16 cores, block/subblock sweep, L1 intermediates | BFP4/LoFi 32-core block16/sub1x4 wins. Fresh rows are active=6/256 at 205.404/103.704 us on layer 0. |
| Router and mHC report generic lower-fidelity/L1 advice | Preserve discrete top-k/hash and Sinkhorn semantics; try L1 norm input | Router/mHC remain FP32/HiFi4. Sinkhorn 10 fails PCC; 11 is the batch-1 floor. The measured L1 candidates above lose. |
| CSA Hadamard and gathered histories | Explicit configs and stock composite search | TTNN exposes no FWHT op in this checkout. The retained HiFi2 batched 128x128 form is about 104 us. Stock SDPA is already used after model-specific gathered-bank selection. |
| Runtime host/layout movement | Audit raw ops and try compatible phase-local shard carries | Raw captures contain only `tt_dnn_device` plus four signposts, zero host/fallback/CCL/`ReshardDeviceOperation`. Remaining layout changes are contracts of sharded matmul/norm or TTNN pad/embedding/indexer/top-k/gather composites; slower broad carries were rejected above. |

The indexed sparse path deliberately omits `nnz`: an exact-length UINT16
top-6 stick is passed as `indices`. TTNN rejects simultaneous `indices` and
`nnz` in `sparse_matmul_device_operation.cpp:263-268`; the indexed factory at
`sparse_matmul_multicore_reuse_mcast_1d_optimized.cpp:292` loops
`num_active`, which is exactly six here. A static invariant test covers this.

## Candidate ledger

Every row below uses real checkpoint weights, strict fallback, representative
model shapes, and traced warmed decode. The acceptance floor is PCC 0.995.

| Candidate | Prefill/decode PCC | Warm prefill | Traced decode | Result |
|---|---:|---:|---:|---|
| Fused completed stage | 0.999326 / 0.999767 | 56.474 ms | 6.109 ms | strongest correct fused baseline |
| Pre-remediation BFP4 default | 0.995819 / 0.995991 | 23.297 ms | 3.139188 ms | correct prior best |
| BFP4 c32 | 0.995819 / 0.995995 | 23.432 ms | 3.181857 ms | slower |
| BFP4 c8/block16 | 0.995819 / 0.996000 | 23.622 ms | 3.137870 ms | geometry winner |
| BFP4 c8/block8 | 0.995819 / 0.995995 | 23.490 ms | 3.142296 ms | slower |
| BFP4 c8/block1 | 0.995819 / 0.995990 | 23.525 ms | 3.291814 ms | slower legal retry |
| + grouped DRAM block16 | 0.995819 / 0.996002 | 23.545 ms | 2.756459 ms | retain |
| + layer-0 pack-two | 0.995823 / 0.996003 | 23.992 ms | 2.704225 ms | retain |
| + phase-local Q carry | 0.995823 / 0.996003 | 23.391 ms | 2.702068 ms | retain |
| + L1 prefill MoE | 0.995823 / 0.996003 | 22.099 ms | 2.700050 ms | retain |
| + shared DRAM sharding | 0.995822 / 0.996002 | 21.997 ms | 2.649028 ms | retain |
| Final, warmup 3/replay 100 | 0.995822 / 0.996002 | **21.690 ms** | **2.647417 ms** | delivered winner |

The final decoder is 15.7% faster than the prior optimized profiler kernel sum
on layer 0 and 56.7% faster than fused traced decode. It also beats every
correct retained/candidate traced-decode result; topology simplification alone
was never used as the acceptance criterion. The material PCC delta from fused
is due to the real-weight BFP4/LoFi policy and 11-iteration Sinkhorn, remains
above the same 0.995 functional bar, and is recorded rather than hidden.

## Final correctness and non-profiled latency

All representative final gates use reverse page tables, three warmed prefills,
100 trace replays, strict fallback, real nonzero inputs, and bit-deterministic
validation. Layer 4 adds three advancing decode steps.

| Representative | Fused PCC pre/decode | Final PCC pre/decode | Fused warm prefill -> final | Fused traced decode -> final |
|---|---:|---:|---:|---:|
| L0 sliding/hash, S=33 | 0.999326 / 0.999767 | 0.995822 / 0.996002 | 56.474 -> 21.690 ms | 6.109 -> **2.647417 ms** |
| L2 CSA/hash, S=5 | 0.999261 / 0.997466 | 0.998591 / 0.998248 | 17.447 -> 9.384 ms | 7.275 -> **3.793984 ms** |
| L3 HCA/learned, S=129 | 0.998911 / 0.999160 | 0.997093 / 0.998525 | 202.382 -> 74.029 ms | 6.504 -> **3.038155 ms** |
| L4 CSA/learned, S=33 | 0.998589 / 0.999726 | 0.997808 / 0.999096 | 60.267 -> 25.314 ms | 7.330 -> **3.844774 ms** |
| L0 batch 32, S=1 | 0.998777 / 0.998463 | 0.996640 / 0.996127 | 225.679 -> 189.612 ms | 195.328 -> **86.811063 ms** |

An active-batch-1/capacity-32 construction separately passes at
0.995822/0.996002 and 2.647718 ms, proving the 11-iteration policy follows the
active batch rather than unused configured capacity.

## Context and public sequence contract

Optimization preserves the fused context contract: prefill 8,192 and decode
cache capacity 1,048,576. It does not expose a chunk, tile, or page divisibility
restriction.

| Gate | Final result |
|---|---|
| Full-context L0 at position 1,048,575 | 0.999992414 attention PCC, exact BFP8 samples, deterministic traced replay |
| Full-context L2 | 0.999993481, exact local/compressed/indexer samples |
| Full-context L3 | 0.999878953 over 8,320 HCA rows with 1,024-row device gather chunks |
| Full-context L4 | 0.999777110, learned routing and CSA |
| Non-aligned prefill S=8,161 | 17.378 s, last-chunk PCC 0.999930083, reverse pages, all physical samples exact |
| Aligned capacity prefill S=8,192 | 17.109 s, complete final-source device execution, 24.35 GiB free after build |

Small lengths 1, 5, 32, 33, 128, and 129 are also covered. Layer 4's advancing
gate writes positions 33-36 to four distinct reverse-mapped physical cache
rows. The bounded 16,384 probe remained in host graph preparation for 900 s
while triage showed healthy idle devices; it is neither advertised nor
misreported as a physical limit. `../context_contract.json` contains exact
artifact references.

## Final profiler accounting

Profiler and watcher were separate. Each profiler capture uses final source,
S=33, one warm prefill, one traced decode, and `PERF_PREFILL`/
`PERF_DECODE` signposts. Human-readable tables and separate CSVs were generated
with tt-perf-report 1.2.8 and advice enabled. "Kernel" is the sum of device-op
durations; "gap" is device op-to-op time; "window" is their sum; "residual" is
profiler runner end-to-end minus that window. This avoids mixing profiled and
non-profiled runs.

| Layer | Prefill ops; kernel + gap = window; e2e; residual | Decode ops; kernel + gap = window; e2e; residual |
|---|---:|---:|
| L0 | 1090; 19.293 + 3.495 = 22.788; 23.134; 0.347 ms | 341; 2.593 + 0.311 = 2.904; 2.965; 0.061 ms |
| L2 | 1278; 21.688 + 6.056 = 27.745; 28.150; 0.406 ms | 492; 3.671 + 0.462 = 4.132; 4.181; 0.048 ms |
| L3 | 1107; 19.391 + 3.764 = 23.155; 23.481; 0.325 ms | 416; 2.963 + 0.382 = 3.345; 3.404; 0.059 ms |
| L4 | 1283; 21.818 + 5.851 = 27.669; 28.021; 0.353 ms | 495; 3.724 + 0.462 = 4.186; 4.242; 0.056 ms |

Versus the immediately preceding correct profiler captures, prefill kernel sum
improves 7.23%, 6.47%, 7.27%, and 6.21%; decode improves 15.68%, 10.67%,
14.72%, and 10.38% for layers 0/2/3/4.

Fresh material decode rows prove the policy reached runtime:

- Grouped O-A is 62.923/62.625/62.556/64.732 us across L0/L2/L3/L4,
  down from about 460 us, with block 16 and L1-height input.
- Shared gate/up plus down is 52.829/52.854/52.645/52.940 us, down from about
  110.3 us, with DRAM-sharded weights and L1-width input.
- L0 packed Q-A/KV is 66.316 us versus the former split total about 115.1 us.
- L3 N=2,560 ingress is 22.156 us versus 82.811 us.
- Routed gate/up and down stay active 6/256, BFP4/LoFi, L1, block16/sub1x4.
- Every layer contains `SDPAOperation`; no generic host attention fallback is
  present.

All tt-perf advice has a disposition. Sparse block/subblock/L1 and dense
DRAM-sharding advice was accepted. Higher fidelity on BFP4 rows was rejected by
passing real-weight PCC plus faster measured LoFi results. Specialized
DRAM-sharded configs do not expose the generic output-subblock field, so the
report's “No output subblock size found” message is schema-nonapplicable.
FP32 mHC/router fidelity is retained for semantic reasons; mHC L1 was measured
and slower. Large-prefill 2D programs were retried after the first L1 error and
were slower. No material advice was rejected on a first API error.

### Layout and movement audit

Fresh decode I2S/S2I counts and summed costs are L0 12/11 at 40.676/38.764 us,
L2 17/13 at 47.673/42.010 us, L3 15/12 at 45.059/39.813 us, and L4 17/13 at
47.666/42.605 us. Each transition enters or leaves an explicit sharded
norm/matmul whose whole-layer candidate won; broader persistent carry lost.

Tilize/untilize operations are internal to TTNN pad, embedding, indexer,
top-k, gather, and SDPA input contracts rather than Python layout churn. CSA's
extra conversions total about 336 us/decode. Dedicated `indexer_score_dsa`,
`topk_large_indices`, embedding, and SDPA composite ops are already used, and
this TTNN checkout exposes no lower-movement decoder-layer replacement. There
is no explicit runtime Torch/from-Torch/to-Torch, generic reshard, or host
fallback in the measured phases.

## Stress, watcher, and device hygiene

- Every representative final gate completed three warmed prefills and 100
  traced replays; batch 32 completed 10. Outputs are deterministic.
- The fixed BFP8 prefill fill path separately passed one-warm/50-replay and
  three-warm/10-replay reproductions at PCC 0.996129/0.996126.
- A separate final-source `TT_METAL_WATCHER=10` L4 run passed. Its 6,592-line
  compressed log has zero assert/error/warning/NoC-stall/hang/deadlock/
  sanitizer signatures. The mesh closed cleanly and the final bounded
  `tt-smi -ls --local` listed all four p300c devices.
- Recoverable reset/list recovery was used for isolated pre-model firmware-init
  faults. Profiler, watcher, and correctness jobs were never overlapped.
- Optimized-path tests pass 8/8; the complete model-local suite with the real
  checkpoint passes 44 with three inherited hardware-opt-in primitive skips.
  `compileall`, JSON parsing, and `git diff --check` pass. Ruff is unavailable
  and is not reported as a pass.

## Optimize checklist

- [x] Distinct optimized runtime and tests exercise it; no functional fallback.
- [x] Prefill/decode PCC, determinism, paged cache, reverse mapping, advancing writes, and all meaningful layer kinds pass.
- [x] Topology audit covers repeated same-input matmuls, packed projections, composites, layout movement, and lower-movement candidates.
- [x] Canonical BF16/BFP4/BFP8/FP32 fidelity policy is real-weight validated.
- [x] Precision-locked BFP4 dense and expert core/block/subblock geometries were swept.
- [x] Sharded norms, DRAM-sharded decode matmuls, memory/program/compute-kernel configs, and phase-local carry were measured.
- [x] Large-prefill programs were adapted after an L1 failure and compared; L1 prefill MoE was retained.
- [x] SDPA, dedicated RoPE/cache operations, sparse matmul, fused SwiGLU, and optimized composite ops are used where contracts fit.
- [x] Packed same-input attention and expert projections beat legal tuned separate controls.
- [x] MoE executes exactly the six selected experts; indexed `nnz` non-applicability is source/test documented.
- [x] Remaining tilize/untilize and shard transitions have exact operator-contract or measured-candidate dispositions; no host fallback/CCL/reshard remains.
- [x] Prefill and decode tt-perf-report text/CSV/raw/provenance exist for L0/L2/L3/L4 with advice enabled.
- [x] Profiled kernel/gap/window/e2e accounting and non-profiled warmed latency are reported separately.
- [x] Final traced decode beats fused, the prior best correct baseline, and every correct candidate.
- [x] Non-aligned lengths, final-source S=8,192 capacity, and million-token decode preserve the context contract.
- [x] Repeated-run and separate watcher-clean evidence exist.
- [x] Single-device decoder opportunities are complete; multichip/full-model/vLLM work was not started.

## Evidence index

- `work_log.md`: chronological commands, failures/retries, candidate results,
  review remediation, and commit records.
- `artifacts/final_remediated_*.json`: final correctness, latency, capacity,
  full-context, non-aligned, active-capacity, and watcher evidence.
- `artifacts/candidate_*.json`: retained and rejected real-weight experiments.
- `tracy/layer{0,2,3,4}/`: human tables, CSV, compressed raw ops, runner
  metrics, exact hashes, and command provenance.
- `watcher/layer4/`: compressed watcher log, console, and provenance.
- `triage/`: resolved BFP8 fill investigation and bounded 16K host-prep probe.
- `../context_contract.json`: preserved public capability and exact evidence.
