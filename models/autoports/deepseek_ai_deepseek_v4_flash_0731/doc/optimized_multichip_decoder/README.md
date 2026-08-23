# DeepSeek-V4-Flash optimized multichip decoder

## Scope

This stage optimizes the completed four-device `MultichipDecoder` in place on
the p300c `MeshShape(4, 1)` Ring.  It does not start full-model or vLLM work.
The accepted input stage is checkpoint `fcf0e37640` and the strongest correct
baseline is the default `grouped_o_a_split_shared_dram` path documented under
`../multichip_decoder/`.

All final numbers below come from the final no-experiment-environment default.
Candidate-only wins are kept in `candidate_summary.csv` and are not substituted
for final results.

## Operation-topology audit at stage start

The audit combines the final selected source with the accepted layer-4 S=33
profile at
`../multichip_decoder/tracy/20260823/final_selected_layer4_seq33/`.  The profile
contains 504 device rows/rank for traced decode and 1,278 rows/rank for warmed
prefill.  Its layer-4 device/e2e decode times are 3.142602/3.225572 ms; CCL is
44.756 us (1.42%) and data/layout/cache operations are 42.95% of summed device
time.

| Boundary or repeated producer | Current sequence and contract | Material movement / repeated work | Candidate family | Dtype/fidelity or API constraint | Stage action |
| --- | --- | --- | --- | --- | --- |
| decoder residual | replicated BF16 `[1,1,4,4096]`; `_hc_pre` flattens to global K=16384; `_hc_post` returns the same replicated contract | no inter-layer CCL, but the attention and MoE row-parallel results each become replicated inside the layer | replicated all-reduce; RS plus fractured carry through the next mHC/norm; fused MMRS plus fractured carry | mHC requires global RMS statistics and a global 24-wide mixing result; the following packed attention/router/gate-up consumers require global K=4096 unless rewritten | measure the families through the next consuming boundary; a restore immediately after RS is only a compatibility control |
| attention input projections | one inherited packed same-input projection (`q_a`, KV, compressor, indexer producers as applicable) | packed topology retained from optimized decoder | packed versus split | final weights BFP4/LoFi; BFP8/HiFi2 control exists in optimized-decoder evidence | verify packed row in final profile and use inherited real-weight split A/B as the floor |
| CSA post-QA projections | rank-local Q-B and replicated index-Q both consume the same normalized 1024-wide activation; multichip currently launches them separately | repeated activation read and launch on CSA layers | per-rank packed Q-B+index-Q with on-device slices versus separate rows | each rank needs a different Q-B shard but the same index-Q; construct rank-packed host layout before TP upload; BFP4/LoFi | implement and measure on real layer 4 and hash-router layer 2, including cache-consuming advancing decode |
| grouped attention output | two exact B=1 DRAM-sharded O-A matmuls, concat/permute/reshape, DRAM-sharded O-B, BF16 Ring all-reduce | two `InterleavedToSharded` plus two `ShardedToInterleaved`; O-B partial is tile-padded `[32,4096]` | exact split versus batched/padded O-A; local-row O-B+AR; O-B+RS; fused MMRS; AGMM with output-column O-B | BFP4/LoFi; selected O-A uses `in0_block_w=16`; selected O-B uses 4 on CSA and 8 otherwise; fused APIs require standard matmul programs and caller-owned buffers | retain the strongest projection baseline, retry fused/layout variants with adapted rank/layout/weight contracts, and measure whole-layer trace |
| router | replicated FP32 `[4096,256]`, followed by device top-6 | 56 us matmul plus typecasts/top-k in the layer-4 profile | keep FP32 correctness floor; test lower fidelity/precision only with real-weight routing and final layer PCC | selected experts are model-visible and must remain equal on all ranks | measure; dense all-expert execution is prohibited |
| routed MoE | packed sparse gate/up BFP4/LoFi (`active=6/256`, K=4096,N=1024), on-device split/SwiGLU, sparse down (K=512,N=4096) | gate/up 80 us and down 31 us representative rows; active top-6 only; L1 intermediates | packed versus tuned separate; geometry cross-product; static `nnz=6` only if exact nonzero invariant is proven | sparse programs currently gate/up grid 8x2, `in0_block_w=16`, subblock 2; down grid 8x4, block 16, subblock 4 | preserve routed execution; measure legal grids/blocks and reconcile any `nnz` attempt with watcher evidence |
| shared MoE | packed gate/up DRAM-sharded BFP4/LoFi, slice/SwiGLU, DRAM-sharded down, then add to routed partial | sharded/interleaved crossings around both rows | packed versus separate; input/output placement; DRAM geometry; persistent L1 working layout | gate/up block 16; down block 2 is material and requires wider working-shard/padding attempts before signoff | sweep phase-specific shard/geometry and whole-MLP latency |
| MoE output collective | add routed+shared partials, BF16 Ring all-reduce | tile-padded `[32,4096]`, 393,216 B/rank network volume; two profiler CCL rows | default async composite; BFP8 payload; explicit preallocated async all-reduce; RS/MMRS fractured carry | public `ttnn.all_reduce` already lowers to `experimental::all_reduce_async`; explicit persistent overload needs global semaphores and a compatible buffer memory config | measure dtype and persistence under the same collective/residual family |
| KV/attention | replicated one-head BFP8_B paged cache, device modulo update, explicit SDPA program, local query-head TP | no KV collective; cache update/layout and SDPA are material | BF16 cache control versus selected BFP8; explicit SDPA geometry controls | prefill fill tensors must match BFP8 cache; decode update stays BF16; logical batch 1 is tile-padded to 32 rows | preserve current passing reduced cache and validate final runtime rows/contract |
| public length and stack handoff | arbitrary logical S; padding/masks/slices owned internally; layer returns replicated `[B,S,4,4096]` | no gather/reshard/all-reduce between decoder calls | keep replicated handoff unless an end-to-end fractured family wins | no public aligned-length restriction; no context reduction | rerun non-aligned, full-context construction, and stacked-boundary contract gates |

### Starting cumulative contract

| Item | Accepted baseline |
| --- | --- |
| mesh / TP / fabric | four p300c devices, `4x1`, TP4 axis 0, Ring, two links, single ERISC, 8 KiB router payload |
| residual boundary | replicated BF16 `[B,S,4,4096]`; no inter-layer collective |
| attention topology | inherited packed input projections; TP Q-B; two exact B=1 grouped O-A rows; DRAM-sharded O-B |
| precision | BF16 activations/norms, BFP4/LoFi dense and MoE weights, BFP8_B KV cache, BF16 CCL payload, FP32 router/mHC |
| cache | replicated one-head cyclic local/raw rings plus full compressed/index banks; logical max context 1,048,576 |
| MoE | gate-selected top-6 packed sparse gate/up and sparse down; shared expert packed; no dense all-expert path |
| measured batch | one logical user, tile-padded activation height 32; batch support remains model-parameterized |
| accepted PCC floor | 0.995 prefill and decode for layers 0, 2, 3, and 4 |

## Final results

The final default changes two measured decode-path choices:

- convert the learned-router weight to BF16 once at construction instead of
  retaining FP32; selected expert IDs and top-6 sparse execution remain exact;
- use four wider BF16 activation shards with `in0_block_w=4` for the
  DRAM-sharded shared-expert down projection, replacing eight shards/block 2.

Everything else stays at the completed-stage contract: separate CSA Q-B and
index-Q projections, packed routed and shared gate/up, BFP4_B/LoFi weights,
BF16 composite asynchronous all-reduces, replicated inter-layer residual,
two CCL links, BFP8_B KV cache, and gate-selected six-of-256 experts.

### Final correctness and warmed latency

All rows are real checkpoint weights on the four-p300c `4x1` target mesh with
fabric and TTNN collectives enabled, `throw_exception_on_fallback=true`, two
advancing decode positions, reverse page tables, exact all-rank equality, and
100 deterministic trace replays.

| Layer kind | S | Before prefill / decode ms | Final prefill / decode ms | Final prefill / decode PCC |
| --- | ---: | ---: | ---: | ---: |
| sliding-window + hash MoE, L0 | 33 | 19.206 / 2.150063 | 20.151 / 2.140435 | 0.995942434 / 0.996004698 |
| CSA + hash MoE, L2 | 5 | 11.442 / 3.174081 | 11.287 / 3.172628 | 0.999171039 / 0.998348568 |
| HCA + learned MoE, L3 | 129 | 58.240 / 2.475292 | 56.955 / 2.472393 | 0.997736818 / 0.998691777 |
| CSA + learned MoE, L4 | 33 | 23.312 / 3.225572 | 23.816 / 3.221923 | 0.998510129 / 0.999299822 |

Layer-4 same-source paired control, with a warm reset before each gate, is
23.014008/3.227866 ms for the old FP32-router/eight-shard defaults and
23.107133/3.221315 ms for the final defaults.  Across final-default layer-4
runs, warmed host prefill spans 23.107--23.816 ms; the promoted candidate run
is 23.247 ms and the isolated BF16-router run is 22.939 ms.  The paired 0.40%
prefill difference is therefore below observed run-to-run spread and is not
claimed as a host-latency win.  Traced decode improves 0.20% in the paired
control and 0.11% against the completed-stage gate.  The four-device profile
is the less noisy operation-level comparison: per-rank summed device time
improves 13.045013 to 12.915829 ms (0.99%) for prefill and 3.142602 to
3.111184 ms (1.00%) for decode.

Exact numbers and paths are in `performance_summary.csv`; final JSONs are
under `final/`.

### Coherent family decisions

| Family | Evidence and action |
| --- | --- |
| residual layout | A first fractured attempt hit an invalid reshape; the implementation was adapted to keep a width shard through both mHC residual updates and gather only at each next global-mHC consumer.  A second run exposed only the output-composer assumption; after adapting that, `residual_fractured_final` passed deterministically at 23.115/3.228765 ms.  It loses whole-layer decode and would split the public prefill/decode boundary, so replicated BF16 remains.  It was not rejected with an immediate restore. |
| collective placement / fused CCL+matmul | Exact Blackhole O-B MMRS with caller-owned buffers and semaphore was tried with the required gather: one link is 3.257121 ms and the adapted two-link retry is 3.265522 ms, both PCC-clean.  The gather needed by the replicated consumer erases the fusion; the fair fractured family above also loses.  Keep post-matmul composite async all-reduce. |
| packed projections | Packed CSA Q-B+index-Q removes one same-input matmul/read but is 3.229443 ms versus 3.226422 ms baseline; paired with the selected BF16 router it is 3.228636 ms.  Keep separate QR.  Separate MoE gate/up is 3.306665 versus 3.225572 ms for packed, so packed has a 2.5% decode advantage and keeps active top-6 execution. |
| activation / CCL precision | BFP8 CCL passes PCC but is 3.239271 ms at 8 KiB; profiler advice was acted on with a 4,352-byte payload retry, which is 3.240181 ms.  Conversion cost dominates.  BF16 router is promoted; BFP8 router is rejected because it loses the BF16 prefill gain.  Inherited BFP4/LoFi weight and BFP8 cache reductions remain accepted. |
| persistent buffers | Explicit caller-owned BF16 decode all-reduce buffers and global semaphore pass but take 3.237382 ms and add about 3.7 seconds of build time.  MMRS buffers were also exercised by both fused families.  Keep TTNN's cached composite path. |
| activation sharding / DRAM decode matmuls | Shared-down 4-core/block-4 is promoted; 2-core/block-8 is neutral.  O-B 8-core/block-8 is neutral and 32-core/block-2 loses.  Routed gate 8-core and routed-down 64-core variants lose or are neutral; grouped O-A block-8 loses. |
| model-applicable async CCL | The default public `ttnn.all_reduce` lowers to reduce-scatter plus all-gather asynchronous collectives.  Final reports contain exactly those four merged device rows for the layer's two reductions; no hidden per-token or per-expert all-reduce exists.  Explicit persistence and fused MMRS alternatives are covered above. |

The profiler's generic L1/lower-fidelity matmul advice is also closed by
evidence rather than deferred.  This pass tested router precision, CCL
precision, DRAM activation shard geometry, O-B/O-A/routed/shared geometry, and
L1 persistent collectives.  The immediately preceding optimized-decoder pass
measured broad shard carries, mHC-norm L1 (3.1518 ms versus 2.6474 ms), and
FFN/router L1 as losses, and retained FP32/HiFi2 where Sinkhorn or mHC semantics
required them.  The multichip-only BF16 router conversion is safe because the
real-weight selected experts and final outputs remain PCC-clean on every
learned-router layer kind.

### Inter-layer residual contract

Full-model bringup must pass a replicated BF16 tensor of logical shape
`[B,S,4,4096]` from one decoder to the next.  Each rank holds identical bytes.
There is no gather, reshard, or all-reduce between layers.  Inside a layer,
attention and the combined routed+shared MoE partial each use one BF16 Ring
all-reduce; mHC consumes the replicated value directly.  The fractured A/B
proved that changing this contract without changing all global-mHC consumers
adds two gathers and is slower overall.

### Context, logical lengths, fallback, and stress

The final path owns tile/page padding, masks, and output slicing.  Final gates
cover non-aligned S=5, 33, and 129 plus advancing positions 8193, 8194, and
1,048,575; public callers are not required to align lengths.  Layer 4 also
passes S=8192 with a logical 1,048,576-row cache at 3.849 s prefill and 7.477 ms
decode, PCC 0.997754938/0.998861489.  The populated full-context gate at
position 1,048,575 passes independent gathered-attention PCC 0.999785988,
three deterministic trace replays, reverse page tables, wrap/overwrite,
adjacent-slot distinction, and equal writes on all four ranks.

KV dtype/layout, activation boundary sharding, per-device context memory, and
the maximum public context did not change, so `doc/context_contract.json`
requires no reduction or edit.  The final full-context construction allocates
1,524,154,368 bytes/rank and physically demonstrates the unchanged largest
decode position.  The 8,192-token prefill ceiling and its existing hard DRAM
evidence also remain unchanged.

Every final gate completed the entire production graph with strict fallback.
The scoped watcher gate used `TT_METAL_WATCHER=10` and
`TT_METAL_WATCHER_DISABLE_ETH=1`, completed PCC/trace/advancing checks, closed
cleanly, and has no assert, stall, error, fatal, hang, deadlock, or timeout
marker.  Ethernet watcher remains disabled because a separately diagnosed
active-ETH relaunch lifecycle defect is triggered by a prior mesh close; this
does not conceal a decoder fallback or worker-core fault.

### Profiler and provenance

`tracy/final_layer4_seq33/` contains the compressed raw ops CSV, signposts,
merged and per-device prefill/decode `tt-perf-report` text and CSV tables, tool
console logs, and runner JSON.  Coverage is 5,112 prefill rows
(1,278/device) and 2,016 decode rows (504/device), with four detected devices
and no dropped/missing-device marker.  CCL is 69.034 us/rank (0.535%) in
prefill and 47.054 us/rank (1.512%) in decode.  `provenance.json` records the
checkpoint/index, source and final-artifact hashes, software, hardware,
runtime, final selectors, row counts, and lifecycle constraint.

The exact commands, candidate rejections, AutoFix evidence, watcher/profiler
commands, validation, independent review, and commit SHAs are in
`work_log.md`.  `candidate_summary.csv` is the rectangular candidate ledger.
The fresh-context independent review is preserved in `STAGE_REVIEW.md` and
returned `clean-pass` with no required work or hard-check gap.
