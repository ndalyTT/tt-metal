# Decode topology candidates and selected phase-aware policy

## Scope and outcome

This document records the topology audit and the real-hardware A/B evidence used
to select the final DeepSeek-V4-Flash decoder policy on the four-ASIC p300c
QuietBox.  The target remains `MeshShape(4, 1)`, TP degree 4 on mesh axis 0,
two-link Ring collectives, replicated BF16 residuals, replicated one-head KV
state, and active top-6 expert tensor parallelism.

The selected setting is `grouped_o_a_split_shared_dram`:

- **Prefill retains the optimized interleaved multichip baseline.**  Grouped O-A
  uses the rank-local B=2 interleaved weight, and both shared-expert projections
  use their interleaved weights.  This applies to every `seq_len > 1` prefill,
  including non-tile-aligned and multi-chunk prefill.
- **Decode uses two split O-A projections and DRAM-sharded shared projections.**
  The split path is selected only by `seq_len == 1`; shared DRAM sharding is
  enabled only while the MoE input has `x.shape[2] == 1`.
- O-B, routed sparse experts, the combined routed-plus-shared reduction, the two
  layer-boundary all-reduces, residual placement, KV placement, and public tensor
  shapes are unchanged.

This phase split is required, not merely advisory.  The first all-phase grouped
O-A attempt failed at prefill S=33 because its fixed decode input shard
`[32,512]` could not represent the physical height 64:

```text
Shard height 32 must match physical height 64 for width sharded
```

That failure is preserved in
`topology_grouped_o_a_layer4_seq33_20260823.{json,log}`.  The passing grouped
A/B is the corrected decode-only artifact
`topology_grouped_o_a_decode_only_layer4_seq33_20260823.{json,log}`.

## Fixed TP tensor and boundary contract

The following shapes are logical unless a physical tile shape is called out.
Every decode activation with logical height 1 has physical tile height 32.

| Tensor | Global shape | Per-rank shape | Mesh placement / device placement |
| --- | --- | --- | --- |
| layer input/output streams | `[B,S,4,4096]` | same | mesh replicated, DRAM BF16 at public boundary |
| collapsed residual | `[1,1,S,4096]` | same | mesh replicated BF16 |
| Q-B weight | `[1024,32768]` | `[1024,8192]` | output-column TP; BFP4 DRAM width-sharded over 8 banks |
| query | `[1,64,S,512]` | `[1,16,S,512]` | query-head TP |
| KV projection/cache value | `[1,1,S,512]` | same | replicated single KV head |
| grouped O-A weight | `[1,8,4096,1024]` | `[1,2,4096,1024]` | two complete groups/rank |
| O-A result | `[1,1,S,8192]` | `[1,1,S,2048]` | O-rank fractured |
| O-B weight | `[8192,4096]` | `[2048,4096]` | input-row TP |
| attention partial | `[1,1,S,4096]` | same partial shape | BF16 reduction to replicated residual |
| packed routed gate/up | `[1,256,4096,4096]` | `[1,256,4096,1024]` | output-column TP, BFP4 DRAM |
| routed intermediate | `[1,6,S,2048]` | `[1,6,S,512]` | intermediate TP |
| routed down | `[1,256,2048,4096]` | `[1,256,512,4096]` | input-row TP, BFP4 DRAM |
| packed shared gate/up | `[4096,4096]` | `[4096,1024]` | output-column TP |
| shared down | `[2048,4096]` | `[512,4096]` | input-row TP |
| combined MoE partial | `[1,1,S,4096]` | same partial shape | routed and shared added before one BF16 reduction |

### Grouped O-A: current and selected contracts

| Phase/path | Input and weight | Exact device layout | Program and output |
| --- | --- | --- | --- |
| current decode | input `[1,2,1,4096]`, physical `[1,2,32,4096]` BF16; weight `[1,2,4096,1024]` BFP4 | input/weight/output DRAM interleaved; no `ShardSpec` | auto 1D matmul; profiler-resolved config is grid `11x10`, `in0_block_w=2`, `out_subblock=1x1`, `out_block=1x1`, `per_core_M=1`, `per_core_N=1`, `fuse_batch=false`, `mcast_in0=true`; output `[1,2,1,1024]` |
| selected prefill | input `[1,2,S,4096]`; same `[1,2,4096,1024]` weight | optimized interleaved multichip baseline; no `ShardSpec` | same baseline batched matmul; physical height follows `round_up(S,32)` |
| selected decode | two inputs `[1,1,1,4096]`, physical `[1,1,32,4096]`; two weights `[1,1,4096,1024]` | each input L1 width-sharded on 8 row-major workers, `ShardSpec [32,512]`; each BFP4 weight DRAM width-sharded on all 8 banks, `ShardSpec [4096,128]` | two `MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=16, per_core_M=1, per_core_N=1)` calls; requested L1 width-sharded output resolves to 32 shards of `[32,32]`; convert to L1 interleaved and concatenate to `[1,2,1,1024]` |

Both selected group outputs are permuted and reshaped to `[1,1,1,2048]`.
The unchanged O-B then uses a `[2048,4096]` BFP4 DRAM width-sharded weight
with `ShardSpec [2048,512]`.  For layer-4 CSA decode its BF16 input is L1
width-sharded over 16 cores with `ShardSpec [32,128]`, and the program is
`MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=4,
per_core_M=1, per_core_N=2)`.  Its `[1,1,1,4096]` partial is physically
`[32,4096]`; the inferred L1 output shards are `[32,64]` over 64 cores before
conversion to DRAM for the all-reduce.  HCA/sliding decode uses 8 input cores,
`ShardSpec [32,256]`, and `in0_block_w=8`; the weight and output contracts are
otherwise identical.

The old optimized batched DRAM-sharded O-A factory is not a B=2 alternative.
On Blackhole it unconditionally binds all eight per-bank readers, while the
program config exposes no bank/worker subset.  B=2 therefore cannot meet the
factory's batch-to-bank contract.  Padding B=2 to B=8 is legal but quadruples
the physical input, weight, output, and dummy compute, so the selected path uses
two exact B=1 standard DRAM-sharded matmuls instead.

### Shared expert: current and selected contracts

The shared gate and up columns are packed next to each other.  The local
gate/up output `[1,1,1,1024]` is split into 512-wide gate and up tensors,
SwiGLU produces `[1,1,1,512]`, and shared down returns a full-width partial
`[1,1,1,4096]`.

| Projection | Current / prefill baseline | Selected decode input and weight shards | Selected decode program and output |
| --- | --- | --- | --- |
| packed gate/up | input physical `[32,4096]` BF16 L1 interleaved; weight `[4096,1024]` BFP4 DRAM interleaved; output `[32,1024]` L1 interleaved | input L1 width-sharded on 8 row-major workers, `ShardSpec [32,512]`; weight DRAM width-sharded on 8 banks, `ShardSpec [4096,128]` | `in0_block_w=16`, `per_core_M=1`, `per_core_N=1`; 32 output shards `[32,32]`, then L1 interleaved |
| down | input physical `[32,512]` BF16 L1 interleaved; weight `[512,4096]` BFP4 DRAM interleaved; output `[32,4096]` L1 interleaved | input L1 width-sharded on 8 workers, `ShardSpec [32,64]`; weight DRAM width-sharded on 8 banks, `ShardSpec [512,512]` | `in0_block_w=2`, `per_core_M=1`, `per_core_N=2`; 64 output shards `[32,64]`, then L1 interleaved |

The generic optimized helper was not reused unchanged: for local gate/up
N=1024 its hard-coded `(N/32)/64` evaluates to zero.  This is a helper-geometry
blocker, not a TTNN op blocker.  The model-local programs above select legal
output geometries while preserving exact eight-bank weight shards.

## Collective tensor sizes and bytes

The selected phase-aware projection changes do not change CCL placement or
volume.  BF16 decode hidden tensors are tile-padded to `[32,4096]`, or 262,144
bytes.  For a four-rank Ring, each phase moves `(D-1)/D = 3/4` of the full
tensor per rank.

| Boundary | Local input to collective | Per-rank reduce-scatter bytes | Per-rank all-gather bytes | Per-rank all-reduce bytes |
| --- | --- | ---: | ---: | ---: |
| attention O-B partial | BF16 `[32,4096]`, 262,144 B | 196,608 | 196,608 | 393,216 |
| combined routed+shared MoE partial | BF16 `[32,4096]`, 262,144 B | 196,608 | 196,608 | 393,216 |
| decoder layer total, decode | two boundaries | 393,216 | 393,216 | 786,432 |

`ttnn.all_reduce` lowers each boundary to one reduce-scatter plus one all-gather,
which is why a decode profile contains four CCL rows.  Both use Ring topology,
mesh cluster axis 0, two links, BF16 activation/CCL dtype, and DRAM output.
There are no caller-owned persistent intermediate buffers in the current
all-reduce composite.

For a prefill partial with physical height `H = round_up(S,32)`, replace 32 in
the table by H: full bytes are `H * 4096 * 2`, and the two-phase all-reduce
network volume per rank is `3/2` of that value.  The implementation concatenates
all rank-local 32-token MoE chunks before the single MoE all-reduce; it does not
issue one collective per chunk.

## Real layer-4 A/B evidence

These runs used the official checkpoint, layer 4 (CSA/learned MoE), S=33,
`max_context=256`, reverse page tables, two advancing decode positions, 100
traced decode replays, the 0.995 PCC floor, real four-device Ring fabric, and
fallback throwing.  Every row shown below passed, completed the production
graph without fallback, produced deterministic trace replays, and used distinct
physical cache slots.  Decode delta is calculated against the current
3.351188-ms artifact; positive is faster.

| Candidate / artifact | Warmed prefill | Traced decode average | Decode delta | Prefill PCC / max abs | Decode PCC / max abs | Advancing PCC at 34 / 35 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| current — `topology_current_layer4_seq33_20260823.json` | 23.620971 ms | 3.351188 ms | baseline | 0.998510129 / 0.357910 | 0.999313577 / 0.164185 | 0.999233277 / 0.999229314 |
| shared DRAM-sharded — `topology_shared_dram_layer4_seq33_20260823.json` | 23.257105 ms | 3.306980 ms | 1.319% faster | 0.998509055 / 0.357910 | 0.999312197 / 0.164062 | 0.999233275 / 0.999228434 |
| grouped O-A split, decode-only — `topology_grouped_o_a_decode_only_layer4_seq33_20260823.json` | 25.858142 ms | 3.266836 ms | 2.517% faster | 0.998510129 / 0.357910 | 0.999301753 / 0.164062 | 0.999314188 / 0.999213600 |
| combined — `topology_combined_layer4_seq33_20260823.json` | 23.434946 ms | 3.226159 ms | 3.731% faster | 0.998509055 / 0.357910 | 0.999299612 / 0.164062 | 0.999313536 / 0.999211513 |

The prefill times are reported for completeness, but the candidates do not
change the selected prefill op graph; their spread is run-to-run measurement
variation and is not used to choose a prefill kernel.  The isolated decode gains
are coherent and approximately additive, so the combined path was promoted.

The independent promoted rerun is
`final_selected_layer4_seq33_20260823.{json,log}`.  It records 23.312243-ms
warmed prefill, 3.225572-ms traced decode, prefill/decode PCC
0.998510129/0.999299612, and advancing PCC 0.999313536/0.999211513.  That is
3.748% faster, or 1.03894x, than the current A/B decode artifact.  The selected
setting also passes representative layers 0, 2, 3, and 4 in
`final_selected_layer{0,2,3,4}_*.json`; the S=8192, logical-1M layer-4 artifact
`final_selected_layer4_seq8192_1m_20260823.json` passes prefill/decode PCC
0.997754938/0.998861961, confirming that multirow prefill still uses the
interleaved baseline while the following decode uses the selected kernels.

The JSONs were re-read before this document was written.  Their SHA-256 values
are:

| Artifact | SHA-256 |
| --- | --- |
| current | `36d252e60ebf8656554b840fb91ac4fb17e26e46fb9a5a764cee27cdf0980725` |
| shared | `518ad40f506f2000046679b66fc75122e1edf26951fa8eb668a49b4c88dbe73e` |
| grouped decode-only | `1e30a2616dd97578ae597317f75db35010a4b26fbe944a0976354c3549086e95` |
| combined | `303c10d356c06685df6cbf6bc1d52c6233061b29d5c9e275ed987ae291818a3b` |
| promoted layer 4 | `01a7081984d566a31c22ef16bb90bfe2be5dda9a4fee4848f1669933ac572a51` |

## Exact resident-weight cost

Phase-aware execution must retain the original interleaved weights for prefill
and add the decode layouts.  With BFP4_B's 576-byte physical 32x32 tile, the
extra resident payload per rank and per layer is exactly:

| Extra decode copy | Tiles | Bytes |
| --- | ---: | ---: |
| two split O-A `[4096,1024]` weights | `2 * 128 * 32 = 8192` | 4,718,592 |
| packed shared gate/up `[4096,1024]` | `128 * 32 = 4096` | 2,359,296 |
| shared down `[512,4096]` | `16 * 128 = 2048` | 1,179,648 |
| **total/layer/rank** | **14,336** | **8,257,536** |

This is 7.875 MiB/layer/rank, or 355,074,048 bytes/rank for 43 resident layers.
It is duplicate model-weight payload required by the two phase contracts, not
collective scratch.  Allocator `dram_after_build` deltas can include page/block
alignment and runtime allocations and therefore are not the payload accounting
source; the promoted layer-4 allocation delta versus the current A/B is
8,306,688 bytes, 49,152 bytes above the exact tensor payload.

## Topology families and rejection decisions

| Family | Exact decode contract | Per-rank large-tensor traffic per boundary | Decision |
| --- | --- | ---: | --- |
| local row matmul + all-reduce | current O-B `[32,2048] x [2048,4096]`, then replicated `[32,4096]` | 393,216 B | retained; movement minimum for the required replicated consumer contract |
| row matmul + reduce-scatter, delayed gather | RS output `[32,1024]`, carry hidden shard, gather before first full-width consumer | 196,608 B RS + 196,608 B later AG | rejected; same large bytes as current plus distributed mHC/norm collectives |
| fused matmul/reduce-scatter | fused O-B produces `[32,1024]` local hidden shard | 196,608 B before the same later AG | rejected; supported op cannot use the current DRAM-sharded matmul program and the next consumer still forces gather |
| fused minimal all-gather/matmul | gather O-A `[32,2048]` to `[32,8192]`, multiply output-column `[8192,1024]` weight | 393,216 B input AG + 196,608 B later hidden AG = 589,824 B | rejected; 50% more large-tensor traffic than current and still does not satisfy the next replicated consumer |
| full residual-sharded chain | carry `[1,1,4,1024]` per rank through mHC and distributed norms | 393,216 B RS+later AG plus 24,576 B auxiliary collectives | rejected on algebra, consumer, and movement grounds |

### Why delayed gather and a full residual shard do not close

The large-tensor RS+delayed-AG pair moves the same 393,216 bytes/rank as the
current all-reduce.  Carrying the shard through the real mHC boundary adds:

- 6,144 bytes/rank to all-gather one BF16 RMS statistics tile for the global
  16,384-wide four-stream norm;
- 12,288 bytes/rank to gather/reduce the one FP32 `[32,32]` padded mHC raw tile
  (no tensor dimension has four tiles, so this cannot be a four-way RS); and
- 6,144 bytes/rank for the collapsed 4,096-wide distributed RMS statistics.

The honest delayed boundary is therefore 417,792 bytes/rank, 6.25% above the
current 393,216 bytes, before accounting for new reshards and launches.
`hc_post` can be parameterized as shard-local, but current `_hc_pre` hard-reshapes
to 16,384 and `_hc_post` hard-reshapes to 4,096.  More importantly, the next real
consumers require full K=4096:

- attention's packed input projections have output widths 1,536 (sliding),
  2,560 (HCA), and 4,160 (CSA), and include the replicated one-head KV and
  compressor values;
- the learned router is `[4096,256]` and both routed and shared gate/up consume
  the same complete hidden tensor; and
- the routed gate/up is sparse and indexed, with no supported fused sparse
  matmul+RS or sparse AGMM contract.

A gather is therefore required before the packed attention projection or before
the router/gate-up fanout.  Deferring it farther is impossible on these shapes;
performing it immediately merely reconstructs the current all-reduce.

### Fused MMRS blocker

`ttnn.experimental.matmul_reduce_scatter_async` validates only the standard 2D
`MatmulMultiCoreReuseMultiCastProgramConfig`.  It cannot accept the selected
`MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` or its `[2048,512]`
eight-bank O-B weight shards.  A shape-correct screen would require an
interleaved `[2048,4096]` BFP4 weight and a 2D `(8,6)` program, caller-owned
BF16 intermediate `[32,4096]` (262,144 bytes), and output `[32,1024]` (65,536
bytes).  Blackhole Qwen decode evidence for the same API warns that the 2D
program can lose decode performance by collapsing the matmul to roughly eight
useful cores.  Since the later gather is still mandatory and CCL is only about
1.35% of the measured layer-4 decode report, replacing the 21.45-us optimized
O-B program is not a credible layer win.

### Fused AGMM blocker

The shape-correct alternate algebra repacks O-B as a per-rank output-column
weight `[8192,1024]`, gathers the local O-A tensor `[32,2048]` into a persistent
`[32,8192]` BF16 buffer (524,288 bytes), and produces `[32,1024]`.  The minimal
AGMM API supports these dense BFP4/BF16 shapes, but its input gather costs
393,216 bytes/rank.  The mandatory later gather to full hidden costs another
196,608 bytes/rank.  The 589,824-byte total is exactly 1.5x the current
393,216-byte boundary.  The classic fused API also accepts only standard
multicast programs, not the current DRAM-sharded O-B program.

### Other exact-shape rejections

- Padding local grouped O-A from B=2 to B=8 changes weight bytes from 4,718,592
  to 18,874,368, input bytes from 524,288 to 2,097,152, and output bytes from
  131,072 to 524,288.  It was rejected in favor of the measured exact B=1 split.
- `ttnn.experimental.deepseek.mla.matmul_wo` fixes 12 cores, K=512 tiles,
  N=28 tiles, and BFP8 for a different Wormhole MLA shape; it cannot execute
  p300c's K=64/N=128 O-B shape or use the eight-bank Blackhole layout.
- Minimal AGMM cannot replace routed down: it requires a dense weight with
  leading dimensions equal to one, while routed down is sparse/indexed with
  shape `[1,256,512,4096]` per rank.  Gathering the six active intermediates
  would also split the currently combined routed-plus-shared reduction and add
  communication.

The selected projection-only policy is consequently the smallest measured
change that improves decode while preserving the proven replicated residual,
single-KV-head cache, active-expert, prefill, and stacked-layer contracts.
