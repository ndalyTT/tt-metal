# DeepSeek-V4-Flash multichip decoder

## Pre-implementation mesh strategy freeze (2026-08-22)

This stage starts from `OptimizedDecoder` at commit
`bbb5d3812c9633ac31e7c6c95ccfa30bde3e1691`.  The target is the complete
four-ASIC p300c QuietBox2 as a logical `MeshShape(4, 1)`, with tensor-parallel
degree 4 on mesh axis 0 and a two-link ring.  The maintained QuietBox collective
tests use this logical topology.  Fabric initialization is explicit:
`FABRIC_1D_RING`, `RELAXED_INIT`, dual ERISC, fabric Tensix and UDM disabled,
default fabric manager, 14 KiB router payload, and `l1_small_size=2048`.
That initial fabric freeze was later narrowed by the 2026-08-23 AutoFix loop:
the production layer gate keeps `FABRIC_1D_RING`, `RELAXED_INIT`, disabled
Fabric Tensix/UDM, default manager, and `l1_small_size=2048`, but uses
`TT_METAL_DISABLE_FABRIC_TWO_ERISC=1` plus an 8 KiB router payload.  The TP,
cache, and layer-boundary contracts below are unchanged by that runtime
selection.

The layer boundary remains replicated `[B, S, 4, 4096]`.  This deliberately
keeps mHC, router selection, residuals, and stacked-decoder handoff identical on
every rank.  The two large sublayers are column-parallel into rank-local work
and row-parallel back to a replicated residual, requiring exactly one ring
all-reduce after attention and one after the combined routed-plus-shared MoE.
All public logical sequence lengths remain valid; tiling or collective padding
is internal and the returned sequence dimension is sliced to `S`.

### Tensor and activation plan

| Tensor / boundary | Global logical shape | Per-device shape | Placement / padding |
| --- | --- | --- | --- |
| hidden streams | `[B,S,4,4096]` | same | replicated; no public padding |
| collapsed residual | `[1,1,S,4096]` | same | replicated |
| mHC fn / base and norms | `[16384,24]`, `[24]`, `[4096]` | same | replicated FP32/BF16, matching optimized baseline |
| Q-A weight / activation | `[4096,1024]`, `[1,1,S,1024]` | same | replicated BFP4 weight / BF16 activation |
| Q-B weight | `[1024,32768]` | `[1024,8192]` | output-column shard; 16 of 64 query heads per device |
| Q activation | `[1,64,S,512]` | `[1,16,S,512]` | head-sharded, no padding |
| KV weight / activation | `[4096,512]`, `[1,1,S,512]` | same | replicated because the model has one KV head |
| attention sink | `[1,64,1,1]` | `[1,16,1,1]` | query-head shard |
| grouped O-A weight | `[1,8,4096,1024]` | `[1,2,4096,1024]` | group shard; two complete groups per device |
| O-A activation | `[1,1,S,8192]` | `[1,1,S,2048]` | group/rank shard |
| O-B weight | `[8192,4096]` | `[2048,4096]` | input-row shard |
| attention partial output | `[1,1,S,4096]` | same | partial replicated placement, BF16 ring all-reduce |
| router weight / logits / top-6 | `[4096,256]`, `[1,1,S,256]`, `[1,1,S,6]` | same | replicated FP32 router; identical active experts on every rank |
| routed W1 and W3 | each `[256,4096,2048]` | `[256,4096,512]` | output-column shard, BFP4/LoFi |
| routed intermediate | `[1,6,S,2048]` | `[1,6,S,512]` | intermediate shard; only gate-selected top-6 execute |
| routed W2 | `[256,2048,4096]` | `[256,512,4096]` | input-row shard |
| shared W1/W3 | each `[4096,2048]` | `[4096,512]` | output-column shard |
| shared W2 | `[2048,4096]` | `[512,4096]` | input-row shard |
| MoE partial output | `[1,1,S,4096]` | same | routed and shared partials are added before one BF16 ring all-reduce |
| CSA indexer tensors | heads `64 x 128`; top-k 512 | same | replicated; independent of the 64 attention-query heads |
| compressor projections | ratio-4 widths 1024; ratio-128 widths 512 | same | replicated to preserve compressor recurrence exactly |

Every dimension selected for TP is exactly divisible by four, so the final
path needs no weight padding: query heads `64/4=16`, output groups `8/4=2`,
O-rank `8192/4=2048`, and expert/shared intermediate `2048/4=512`.

### Paged KV-cache and metadata plan

The one KV head is replicated.  Full compressed KV values and CSA index banks
therefore keep one-to-one BFP8_B page layouts on every rank; page tables, row
LUTs, current positions, and fill/update metadata are also replicated.  This
avoids an all-gather of the single 512-wide KV vector before every QK/PV and
compressor operation.  Local attention and raw compressor state have bounded
lifetimes, so they use physical page rings while retaining full logical page
tables and row LUTs.  TTNN's `cache_position_modulo` update mode writes the
same periodic mapping that the inherited gather path reads.

A non-aligned 128-row window can straddle five 32-row pages, so the local ring
and ratio-128 HCA history each allocate five physical pages.  CSA needs the
last eight raw rows and allocates two pages.  The full-context per-device,
batch-one shapes and exact BFP8 payload plus int32 device-metadata bytes are:

| Layer kind / count | Local | Compressed | Raw history | Indexer | Bytes/layer |
| --- | --- | --- | --- | --- | ---: |
| sliding / 2 | `[5,1,32,512]` | none | none | none | 4,412,416 |
| CSA ratio 4 / 21 | `[5,1,32,512]` | `[8192,1,32,512]` | `[2,1,32,2560]` | `[8193,1,32,128]` | 189,336,992 |
| HCA ratio 128 / 20 | `[5,1,32,512]` | `[256,1,32,512]` | `[5,1,32,1024]` | none | 13,402,112 |

The complete 43-layer cache is therefore `4,252,943,904` bytes = `3.96086`
GiB per device and batch lane at 1,048,576 tokens.  The earlier 111.081
GB/device claim belonged to the rejected full-history local/raw allocation and
must not be used for capacity planning.  The accepted strategy is cyclic
physical storage for local and raw-history cache rows, while retaining the
complete logical page-table/current-position contract.  Identity and reverse
logical page tables are represented exactly by periodic ring permutations;
arbitrary non-periodic full logical permutations are rejected.  The public
contract still accepts arbitrary non-aligned logical sequence lengths; internal
padding or modulo placement is not exposed at the API boundary.  A cache-width
shard was rejected because every rank needs the full 512-wide one-head value
and it would add a collective on every attention/compressor read.  Cache bytes
multiply by `max_batch_size` batch lanes.

### MoE strategy and rejected alternatives

Tensor parallelism is used inside every expert, not expert parallelism across
expert IDs.  Each rank receives the same top-6 IDs and performs only its
512-wide slice of those active experts, then the row-parallel down projections
are reduced.  This keeps gate-selected sparse execution and gives every rank
equal work for batch-one decode.

- Expert parallelism (`64` experts per rank) was rejected for the primary path:
  batch-one top-6 routing is imbalanced, needs token dispatch/all-to-all plus
  output combine, and can leave ranks idle.
- Dense all-256-expert execution is rejected: it violates the active-expert
  contract and multiplies decode work by about `256/6 = 42.7x` before CCL.
- Sequence parallel prefill was rejected initially because supported non-aligned
  lengths would require per-rank tail padding plus an all-gather at each mHC
  boundary; head/intermediate TP has exact divisibility and one stable contract.
- Fully sharded residuals were rejected for the initial candidate because mHC
  consumes the full 16,384-wide four-stream vector and both router and KV
  projections consume the full hidden width.  It replaces two large output
  reductions with several input/statistics collectives and complicates the
  stack boundary.  Profiler evidence can reopen this choice.

### Weight-capacity constraint for the official checkpoint

The complete official backbone cannot be resident on the four p300c ASICs under
the current `MultichipDecoder` implementation.  The earlier planning number
that divided a 165.225 GB checkpoint/logical bound by four is superseded by the
TT-resident audit in `capacity_weights.csv`: source checkpoint routed experts
are MXFP4, but the delivered decoder uploads resident expert weights as TT
BFP4_B 32x32 tiles, where each tile is 576 bytes.  The current implementation
also retains interleaved copies for some DRAM-sharded decode weights because
multirow prefill falls back to those interleaved weights.

The hard capacity result is:

| Resident tensor group | Bytes/device |
| --- | ---: |
| Routed MoE TP BFP4_B weights only | 38,956,695,552 |
| Shared MoE + non-MoE decoder weights, excluding RoPE | 2,668,173,824 |
| Current per-layer 1M RoPE tables/transforms | 11,542,812,672 |
| Full 43-layer 1M cache, batch lane 1 | 4,252,943,904 |
| Decode constants | 45,545,632 |
| Selected all-resident decoder total | 57,466,171,584 |
| Production usable DRAM/device | 33,910,295,552 |
| Over budget | 23,555,876,032 |

Routed experts plus the accepted 1M cache alone require `43,209,639,456`
bytes/device, already `9,299,343,904` bytes beyond the production allocator
total before dense weights, RoPE tables, constants, activations, scratch, or
allocator slack.  The selected phase-aware decode programs add exactly
`8,257,536` bytes/layer for split O-A and DRAM-sharded shared-expert copies, or
`355,074,048` bytes/device for all 43 layers.  Removing every interleaved or
DRAM-sharded duplicate, including the selected copies, would save
`1,080,115,200` bytes/device; removing just Q-B/O-B would save `405,798,912`.
Neither changes the hard conclusion.  Sharing or recomputing RoPE would save
`11,542,812,672` bytes/device, but the selected no-RoPE all-layer decoder plus
cache/constants remains `12,013,063,360` bytes over budget.

The largest decoder-only resident prefix, assuming all 43 full-context caches
are already resident, is 23 layers (`0..22`), using `32,728,492,224` bytes and
leaving `1,181,803,328` bytes.  The accepted phase-aware duplicate layouts
reduce the prior 24-layer upper bound to 23.  This is not a full-model claim:
it excludes embedding, final norm, lm-head, activations, scratch, and allocator
slack.  The
checkpoint embedding and lm-head are each BF16 `[129280,4096]`; even ideal TP4
placement costs about `264,765,440` bytes/rank for each table, plus final norm.
Therefore an all-resident full-model layer count must be `<=23` and must be
measured by the later full-model stage.

This is a hard p300c DRAM limit, not a context reduction and not a
decoder-shape reduction.  The delivered layer preserves all 256 experts, top-6
routing, all model widths, and the 1,048,576 logical decode contract.  A future
full-model stage must preserve that logical capability through explicit
host/layer weight streaming, use more hardware, or qualify a materially
different weight-residency scheme.  TT BFP2_B remains rejected by
real-checkpoint precision evidence (mean linear-output PCC 0.8452).

### Acceptance measurements

Representative layers are 0 (sliding/hash), 2 (CSA/hash), 3 (HCA/learned), and
4 (CSA/learned).  Each must pass prefill and traced decode PCC against the
single-chip `OptimizedDecoder`, including non-aligned lengths, permuted page
tables, advancing current positions, deterministic replay, and cache-layout
checks.  Warmed single-chip and four-chip latency are measured with the same
inputs and precision; speedup is `T1/T4` and efficiency is `speedup/4`.
Profiler runs use separate signposts for prefill and traced decode and retain
human-readable and CSV `tt-perf-report` output plus provenance.  Watcher runs
are separate from profiler runs.

## Implementation state and real-weight diagnostic evidence

`tt/multichip_decoder.py` implements the frozen TP4 plan as an
`OptimizedDecoder` subclass.  Q-B, attention sink, grouped O-A/O-B, routed
experts, and the shared expert use rank-local TTNN tensors.  Routed and shared
gate/up columns are packed as adjacent per-rank blocks before upload, preserving
the optimized baseline's one gate/up projection.  All 256 expert weights remain
represented and indexed sparse matmul executes only the selected top 6.  CSA's
replicated indexer explicitly names size-one mesh axis 1 as its sequence axis;
this prevents `indexer_score_dsa` from incorrectly treating TP axis 0 as four
sequence ranks.

TP-local Q-B `[1024,8192]` and O-B `[2048,4096]` retain the optimized
decoder's width-sharded DRAM decode programs, with interleaved fallback for
multirow prefill.  The final `grouped_o_a_split_shared_dram` policy is also
phase-aware: prefill keeps the optimized interleaved grouped O-A and shared
expert paths, while decode uses two exact B=1 O-A DRAM-sharded projections and
eight-bank DRAM-sharded shared gate/up and down projections.  The first
all-phase O-A attempt proved why the split must be decode-only: S=33 has
physical height 64, which cannot use the fixed `[32,512]` decode input shards.

`topology_candidates.md` records every tensor and shard shape, collective byte
count, the isolated real-hardware A/Bs, exact extra residency, and rejected
topology families.  In particular, reduce-scatter with a delayed gather moves
the same large bytes as the current all-reduce and adds distributed mHC/norm
collectives; the next packed attention, router, KV, and gate/up consumers still
require complete K=4096.  Fused MMRS loses the accepted DRAM-sharded matmul
program, while AGMM plus the mandatory later hidden gather moves 1.5x the
current boundary traffic.

The implementation is locked to the evidence-backed `optimized` profile.  It
concatenates every 32-token rank-local MoE partial before issuing the one MoE
all-reduce at the sublayer boundary; S=8192 therefore uses one MoE collective,
not 256.  Its bounded local/raw cache rings preserve the full logical context
using periodic page mappings and device-side modulo updates.

Before the final fabric runtime was selected, a fabric-disabled diagnostic
replaced only the two all-reduces with explicit host composition.  It is not
reachable from the delivered decoder or production gate.  Its artifacts set
`ccl_validated=false`, `latency_valid=false`,
`diagnostic_host_composed_reductions=true`, and, for decode,
`diagnostic_untraced_decode=true`.  Against the independent HF layer oracle,
all representative real-checkpoint layers pass the 0.995 PCC floor with
reversed local/compressed page tables:

| Layer / kind | Logical S | Prefill PCC | Decode PCC | Advancing decode PCC | Cache slots |
| --- | ---: | ---: | ---: | --- | --- |
| 0 sliding/hash | 33 | 0.995943 | 0.996010 | 0.995893, 0.996965 at 34/35 | distinct |
| 2 CSA/hash | 5 | 0.999171 | 0.998394 | 0.999381, 0.999109 at 6/7 | distinct |
| 3 HCA/learned | 129 | 0.997739 | 0.998698 | 0.999410, 0.999142 at 130/131 | distinct |
| 4 CSA/learned | 33 | 0.998512 | 0.999315 | 0.999234, 0.999140 at 34/35 | distinct |

After the cyclic-cache change, layer 4 was rerun with the same official
checkpoint, S=33, `max_context=256`, reverse page tables, TP-local DRAM Q-B/O-B,
and two advancing decode positions.  It stayed in the same passing PCC range
(`0.998512` prefill, `0.999315` decode, `0.999232`/`0.999136` advancing) with distinct slots in
`triage/host_reduced_decode_layer4_seq33_cyclic_cache_20260823.json`.  This
validates the new fill/read/modulo-update path diagnostically, not CCL or trace.
The other five-page ring users were then checked at the non-aligned window
boundary S=129 with the same reverse mapping:

| Cyclic-ring diagnostic | Prefill PCC | Decode PCC | Advancing PCCs |
| --- | ---: | ---: | --- |
| layer 0 sliding/hash | 0.995890 | 0.996202 | 0.996175, 0.996820 |
| layer 3 HCA/learned | 0.997739 | 0.998697 | 0.999408, 0.999142 |

Both reported distinct physical slots.  Artifacts are
`triage/host_reduced_decode_layer{0,3}_seq129_cyclic_cache_20260823.json` and
carry the same diagnostic-only flags.

The focused placement probe additionally verifies local Q shapes
`[1,16,1,512]` on every device, attention TP algebra PCC 0.984434, and packed
active-MoE TP algebra PCC 0.980463.  Exact JSONs and the diagnostic runner are
under `triage/`; their timings are synchronization-heavy diagnostics and are
not performance claims.

## Production layer-gate evidence

The production layer gate that anchors this docs pass is layer 4 with the final
8 KiB fabric payload.  It used the real `MultichipDecoder`, real TTNN
collectives/fabric, reverse local/compressed page tables, advancing decode
positions, trace capture/replay, and `throw_exception_on_fallback=true`.

Artifact-recorded argv:

```bash
/home/ttuser/deepseekv4flash/tt-metal/python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 \
  --permute-pages --trace-region-size 268435456 \
  --prefill-warmup-replays 2 --decode-trace-replays 20 \
  --advancing-decode-steps 2 --minimum-pcc 0.995 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/production_layer4_seq33_payload8k_20260823.json
```

The script sets `TT_METAL_DISABLE_FABRIC_TWO_ERISC=1` before importing TTNN and
configures `FABRIC_1D_RING`, `RELAXED_INIT`, Fabric Tensix disabled, UDM
disabled, default fabric manager, 8 KiB router payload, and `l1_small_size=2048`.
The log reports `Fabric initialized on 4 devices`, `Fabric Initialized with
config FabricConfig::FABRIC_1D_RING`, then clean device close.

Final layer-4 8 KiB evidence:

| Evidence | Value |
| --- | --- |
| JSON / log | `production_layer4_seq33_payload8k_20260823.{json,log}` |
| materialize / build | 20.243 s / 21.166 s |
| DRAM after build | 968,151,040 B allocated; 32,942,144,512 B free |
| warmed prefill | 0.023996 s |
| decode trace capture | 0.679688 s |
| traced decode replay | 20 replays, 0.066982 s total, 0.003349 s average |
| deterministic replay | true |
| prefill PCC / max abs | 0.9985101288739199 / 0.35791015625 |
| decode PCC / max abs | 0.9993135767102557 / 0.1641845703125 |
| advancing decode | positions 34/35: 0.9992332765993489 / 0.9992293138391432 |
| cache rows | distinct physical slots; reverse local/compressed page tables |
| fallback audit | `throw_exception_on_fallback=true`, complete production graph completed |

The prior layer-4 production attempt with the same single-ERISC path but the
14 KiB payload also passed and warned that 14 KiB is suboptimal for 2048-byte
CCL pages (`production_layer4_seq33_20260823.{json,log}` and
`production_layer4_seq33_20260823_retry2.log`).  The 8 KiB rerun is the final
promoted layer-4 artifact because it removes that packet-size warning and cuts
decode trace-capture time from 20.624 s to 0.680 s.

After the layer-4 final artifact, the same payload-8K production gate was run
for the remaining representative layers.  These are real-fabric HF-oracle layer
gates with trace replay and fallback audit.  The speedups in this table use the
dated direct single-chip `OptimizedDecoder` JSONs under
`direct_baseline/20260823` as the baseline.  They are useful acceptance
accounting, while the direct-output A/B table below is the stricter same-runner
single-chip comparison.

| Layer / kind | Logical S | JSON / log | Prefill PCC | Decode PCC | Advancing decode PCC | Warmed prefill | Traced decode avg | Speedup vs direct optimized |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| 0 sliding/hash | 33 | `production_layer0_seq33_payload8k_20260823.{json,log}` | 0.995942434 | 0.996008159 | 0.995891314 at 34; 0.996962842 at 35 | 19.586 ms | 2.236 ms | 1.402x prefill; 1.195x decode |
| 2 CSA/hash | 5 | `production_layer2_seq5_payload8k_20260823.{json,log}` | 0.999171039 | 0.998388782 | 0.999378151 at 6; 0.999108564 at 7 | 11.310 ms | 3.302 ms | 1.177x prefill; 1.159x decode |
| 3 HCA/learned | 129 | `production_layer3_seq129_payload8k_20260823.{json,log}` | 0.997736818 | 0.998694247 | 0.999407124 at 130; 0.999141112 at 131 | 57.190 ms | 2.604 ms | 1.716x prefill; 1.173x decode |
| 4 CSA/learned | 33 | `production_layer4_seq33_payload8k_20260823.{json,log}` | 0.998510129 | 0.999313577 | 0.999233277 at 34; 0.999229314 at 35 | 23.996 ms | 3.349 ms | 1.358x prefill; 1.154x decode |

The exact production argv array is embedded in each JSON.  All four use this
same command shape with the listed `--layer`, `--seq-len`, and artifact path:

```bash
/home/ttuser/deepseekv4flash/tt-metal/python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer {0,2,3,4} --seq-len {33,5,129,33} --max-context 256 \
  --permute-pages --trace-region-size 268435456 \
  --prefill-warmup-replays 2 --decode-trace-replays 20 \
  --advancing-decode-steps 2 --minimum-pcc 0.995 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/production_layer{layer}_seq{seq}_payload8k_20260823.json
```

## Final selected-topology acceptance

The A/B winner is `grouped_o_a_split_shared_dram`; leaving
`DSV4_MULTICHIP_TOPOLOGY_EXPERIMENT` unset selects it.  The final independent
HF-oracle reruns cover every meaningful attention/router layer kind.  Latency
uses warmed `optimized_decoder/artifacts/final_remediated_*` single-chip
`OptimizedDecoder` JSONs and the final selected multichip JSONs.  Speedup is
`T1/T4`; efficiency is `speedup/4`.

| Layer / kind / S | Final selected artifact | Prefill PCC | Decode PCC | Optimized / TP4 prefill | Prefill speedup / efficiency | Optimized / TP4 decode | Decode speedup / efficiency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 sliding/hash / 33 | `final_selected_layer0_seq33_20260823.{json,log}` | 0.995942434 | 0.996004679 | 21.690 / 19.206 ms | 1.1293x / 0.2823 | 2.647 / 2.150 ms | 1.2313x / 0.3078 |
| 2 CSA/hash / 5 | `final_selected_layer2_seq5_20260823.{json,log}` | 0.999171039 | 0.998348498 | 9.384 / 11.442 ms | 0.8202x / 0.2050 | 3.794 / 3.174 ms | 1.1953x / 0.2988 |
| 3 HCA/learned / 129 | `final_selected_layer3_seq129_20260823.{json,log}` | 0.997736818 | 0.998691779 | 74.029 / 58.240 ms | 1.2711x / 0.3178 | 3.038 / 2.475 ms | 1.2274x / 0.3068 |
| 4 CSA/learned / 33 | `final_selected_layer4_seq33_20260823.{json,log}` | 0.998510129 | 0.999299612 | 25.314 / 23.312 ms | 1.0859x / 0.2715 | 3.845 / 3.226 ms | 1.1920x / 0.2980 |

All four selected runs use real Ring CCL, reverse page tables, fallback throw,
two advancing decode positions with distinct physical rows, rank-equal finite
mesh outputs/cache rows, and deterministic warmed trace replay.  Layer 2's
five-token prefill is the only reported small-shape prefill regression; the
selected policy wins decode on all four kinds and prefill on the other three.

The advertised boundary is exercised separately at S=8192 and logical context
1,048,576 by `final_selected_layer4_seq8192_1m_20260823.{json,log}`.  It passes
HF PCC 0.997754938/0.998861961 and direct single-chip TTNN PCC
0.999557576/0.999400797 for prefill/decode, with two advancing PCCs
0.999591253/0.999773724 and distinct physical rows 32/33/34.  The direct warmed
single-chip / TP4 times are 6.322 / 11.496 s prefill (0.5499x, efficiency
0.1375) and 32.868 / 7.486 ms decode (4.3904x, efficiency 1.0976).  The decode
result is a measured long-context cache-placement benefit, not a claim of
general superlinear scaling.

Populated final-row cache oracles on the target mesh pass for the three cache
geometries:

| Layer / cache kind | Artifact | Independent gathered-attention PCC | Required exact evidence |
| --- | --- | ---: | --- |
| 0 sliding | `final_selected_full_context_layer0_1m_20260823.json` | 0.999695079 | five-page local ring, reverse mapping, wrap/adjacent/final all-rank writes |
| 4 CSA | `final_selected_full_context_layer4_1m_20260823.json` | 0.999785988 | local/raw cyclic rings, full compressed/indexer banks, TP-rank indexer geometry |
| 3 HCA | `final_selected_full_context_layer3_1m_20260823.json` | 0.999924936 | five-page raw ring, 8,320-row exact chunked gather, wrap overwrite |

All three complete three warmed trace replays deterministically at position
1,048,575.  Identity and reverse periodic page tables are supported; arbitrary
non-periodic full logical permutations are rejected.  Public non-aligned
sequence lengths remain supported because tile/page padding and cyclic storage
are internal.

## Direct `OptimizedDecoder` baseline comparison

The original topology screen under `direct_baseline/20260823` captured the
single-chip `OptimizedDecoder` direct outputs and the multichip direct outputs,
then compared all five tensors: `prefill`, `decode`, `decode_repeat`,
`advancing_decode_1`, and `advancing_decode_2`.  Every layer has shape matches,
no missing or extra outputs, and all five PCCs pass the 0.995 floor.

The selected topology was then recaptured against the same still-present
single-chip tensors.  This is the final direct correctness evidence:

| Layer / S | Selected output PCCs: prefill, decode, repeat, adv1, adv2 | Max abs: prefill, decode, repeat, adv1, adv2 | Artifacts |
| --- | --- | --- | --- |
| 0 / 33 | 0.999681553, 0.999793788, 0.999793788, 0.999839146, 0.999798918 | 0.242188, 0.126953, 0.126953, 0.123047, 0.125320 | `direct_baseline/final_selected_20260823/layer0_seq33_{multichip,compare}.json` |
| 2 / 5 | 0.998880459, 0.998478721, 0.998478721, 0.999309283, 0.998782552 | 0.402344, 0.285156, 0.285156, 0.226562, 0.275879 | `direct_baseline/final_selected_20260823/layer2_seq5_{multichip,compare}.json` |
| 3 / 129 | 0.998013313, 0.999254914, 0.999254914, 0.999636265, 0.999413325 | 0.788574, 0.171875, 0.171875, 0.132812, 0.179688 | `direct_baseline/final_selected_20260823/layer3_seq129_{multichip,compare}.json` |
| 4 / 33 | 0.998190519, 0.999250491, 0.999250491, 0.999331468, 0.999096276 | 0.468750, 0.156250, 0.156250, 0.164062, 0.193359 | `direct_baseline/final_selected_20260823/layer4_seq33_{multichip,compare}.json` |

The comparable direct timings, calculated speedups, and profiler summaries are
also recorded in `performance_summary.csv`.  The layer-2 and layer-3
single-chip optimized attempts first failed in the same active-Ethernet
firmware lifecycle during init/teardown, then passed on the retry artifacts
`layer2_seq5_optimized_retry.log` and `layer3_seq129_optimized_retry.log`.
That is retained as a reset/lifecycle limitation, not a tensor mismatch.

## Profiler evidence

All representative layers have Tracy captures and `tt-perf-report` text/CSV
reports under `tracy/20260823/layer{0,2,3,4}_seq{33,5,129,33}`.  The runner
argv arrays in `runner_metrics.json` use real fabric, reverse page tables,
`--skip-reference`, one prefill warmup replay, one decode trace replay, and
`--flush-device-profiler`.  Each `provenance.json` records the exact
post-processing commands, `tt-perf-report` 1.2.8, ttnn
0.75.0rc10.dev733, git head `089f8661affe54fcd2e75f9fcf570f8dc6a0bb99`,
source hashes, raw `ops_perf_results_*.csv` path, `ops.csv.xz` hash, and report
hashes.

| Layer / S | Runner prefill / decode | `tt-perf-report` prefill | `tt-perf-report` decode | CCL rows / percent | Main audit fact |
| --- | --- | --- | --- | --- | --- |
| 0 / 33 | 26.994 ms / 2.550 ms | 1086 ops, 10,701 us, 67 GB/s, 13.1% DRAM | 339 ops, 2,204 us, 24 GB/s, 4.7% DRAM | prefill 4 / 0.49%; decode 4 / 1.94% | layout plus eltwise/reduce/cast dominate; CCL is small |
| 2 / 5 | 17.089 ms / 3.699 ms | 577 ops, 3,896 us, 39 GB/s, 7.6% DRAM | 489 ops, 3,210 us, 20 GB/s, 3.9% DRAM | prefill 4 / 2.09%; decode 4 / 1.39% | small-S decode is SDPA-heavy; CCL is still low |
| 3 / 129 | 74.665 ms / 2.978 ms | 3401 ops, 36,861 us, 74 GB/s, 14.4% DRAM | 414 ops, 2,564 us, 21 GB/s, 4.2% DRAM | prefill 4 / 0.22%; decode 4 / 1.60% | S=129 prefill is sparse-matmul/layout heavy; CCL is negligible |
| 4 / 33 | 38.877 ms / 3.761 ms | 1278 ops, 13,038 us, 59 GB/s, 11.5% DRAM | 492 ops, 3,261 us, 20 GB/s, 3.8% DRAM | prefill 4 / 0.34%; decode 4 / 1.35% | CSA decode tops on SDPA; CCL remains small |

Those four captures identified grouped O-A and shared gate/up as the decode
rows with low DRAM/compute utilization.  After the candidate A/B, the exact
accepted source was recaptured under
`tracy/20260823/final_selected_layer4_seq33`.  Its compact directory contains
`ops.csv.xz`, human-readable merged/per-device reports, CSV reports,
`runner_metrics.json`, `tracy_console.log`, and `provenance.json`.  The first
48,000-byte-per-RISC attempt filled the profiler buffers and is preserved under
`failed_48k_final_selected_layer4_seq33`; `$autofix` confirmed that the earlier
successful captures used 240,000 bytes, and the accepted rerun explicitly set
`--op-support-count=5000`.  It has no dropped markers or missing device rows.

| Accepted layer 4 S=33 phase | Ops / summed device time | MM/attention | eltwise/reduce | data/layout/cache | CCL device time | DRAM |
| --- | --- | --- | --- | --- | --- | --- |
| prefill | 1,278 / 13,045.013 us | 43.24% | 16.87% | 39.37% | 68.509 us / 0.53% (4 rows) | 58.70 GB/s / 11.46% |
| decode | 504 / 3,142.602 us | 27.76% | 27.87% | 42.95% | 44.756 us / 1.42% (4 rows) | 20.12 GB/s / 3.93% |

The selected decode rows replace the old 116.809-us batched O-A with two
11.584/11.687-us DRAM-sharded calls, replace shared gate/up 57.519 us with
11.519 us, and reduce shared down 10.880 us to 9.161 us.  Targeted projection
time falls 185.208 to 43.951 us (4.214x); complete decode device time falls
3,261.421 to 3,142.602 us (3.64%) after 17.037 us of added sharding/layout
work.  Prefill device time changes only +0.057%, confirming its optimized graph
was preserved.  CCL remains small; layout/data movement is the largest category.

One accepted decode report row has a 268-ms host op-to-op gap, which makes the
report's `Total %` timeline attribution unusable for that phase.  The values
above use complete per-device row counts and summed device durations; every
device has exactly 504 decode rows, four CCL rows are present, and there are no
null times or duplicate `(device, global-call-count)` keys.

The profiler decode reports are operation-attribution evidence from one traced
replay delimited by `PERF_DECODE` and `PERF_DECODE_END`, not the primary latency
source.  Host latency acceptance remains the production/direct JSON timing
fields, because profiler flushing, one-replay capture, and signpost extraction
change absolute replay timing.  The separate `signposts.txt` files only confirm
the signpost names; their "no device operations after last signpost" line is
from asking `tt-perf-report` to print signposts, not from the phase reports.

## Watcher evidence

Watcher was rerun separately from profiler on the exact selected source under
`watcher/20260823/final_selected_layer4_seq33`.  With
`TT_METAL_WATCHER=10` and `TT_METAL_WATCHER_DISABLE_ETH=1`, the full graph
completed with fallback throw, the selected topology was recorded, two warmed
trace replays were deterministic, and the device/cluster close was clean.
`watcher.log.xz` contains no `ASSERT`, `TRIPPED`, `NOC STALL`, `ERROR`, `FATAL`,
`hang`, `deadlock`, or `timeout` signature.  `console.log`,
`runner_metrics.json`, and `watcher.log.xz` are the accepted watcher artifacts.

The prior active-ETH watcher experiment under
`watcher/20260823/layer4_seq33` completed
the graph and trace work (`complete_production_graph_completed=true`,
deterministic two-replay trace), then failed in teardown:

```text
Device 0: Timed out while waiting for active ethernet core 29-25 to become active again
```

Artifacts: `console.log`, `runner_metrics.json`, and
`failed_active_eth_watcher.log.xz`.

Its scoped control rerun set `TT_METAL_WATCHER=10` and
`TT_METAL_WATCHER_DISABLE_ETH=1`.  Its console reports "Watcher server
initialized, disabled features: ETH", fabric initialized on four devices,
`PERF_PREFILL`/`PERF_PREFILL_END`, `PERF_DECODE`/`PERF_DECODE_END`,
deterministic trace replay, watcher thread stop, clean device close, and
cluster destructor completion.  `watcher_scoped.log.xz` contains no
`ASSERT`, `TRIPPED`, `NOC STALL`, `ERROR`, `FATAL`, `hang`, `deadlock`, or
`timeout` strings, and `post_list.log` lists all four p300c boards after the
run.

Historical scoped watcher artifacts:

- `watcher/20260823/layer4_seq33/console_scoped.log`
- `watcher/20260823/layer4_seq33/runner_metrics_scoped.json`
- `watcher/20260823/layer4_seq33/watcher_scoped.log.xz`
- `watcher/20260823/layer4_seq33/post_list.log`

The limitation is explicit: the accepted evidence is a clean layer-4 model/watcher run with
active Ethernet watcher checks disabled.  It does not prove the active-ETH
teardown/lifecycle issue is fixed, and it is not an all-layer watcher sweep.

## Fabric AutoFix status and final review state

Fresh independent `$stage-review` returned **`clean-pass`** after checking the
completed source, target-mesh evidence, profiler/watcher artifacts, capacity,
and scope.  Its only new finding was an evidence-serialization defect:
comma-containing shapes made `capacity_weights.csv` non-rectangular.  The
fields are now quoted and all 23 compact CSV artifacts parse with one stable
column count.  `STAGE_REVIEW.md` contains the full finding ledger and residual
risk assessment.  The implementation and compact evidence were committed
locally as `706afc6b2b8f9ac0260656702f5d970bcd6f8776`; nothing was pushed.

The original dual-ERISC fabric path remains
broken: canonical `FABRIC_1D_RING` and `FABRIC_2D_TORUS_XY` initialize fabric
firmware on all four p300c devices, then device 0 times out before mesh open
returns.  Master router channel 2 and subordinates 4/8/9 all reach
`REMOTE_HANDSHAKE_COMPLETE` but never complete the local NoC notification
barrier.  No collective or model operation launches on that path.  Teardown can
leave frozen device-0 Ethernet heartbeats, so failed fabric attempts and
subsequent diagnostic mesh opens require serialized reset and four-device
inventory checks.

Three isolated `$autofix` hypotheses were refuted:

1. Canonical QuietBox relaxed-init, auto-discovery, dual-ERISC, 14 KiB payload,
   and disabled Fabric Tensix/UDM reproduce the same barrier.
2. `FABRIC_2D_TORUS_XY` selects the same routers and reproduces it.
3. Runtime/build provenance is current: loaded libraries, precompiled firmware,
   and freshly JIT-built router ELFs match this checkout, while Ninja reports no
   pending rebuild.

`AUTOTRIAGE.md`, `triage/canonical_quietbox_fabric_smoke_20260822.md`,
`triage/torus_xy_quietbox_fabric_smoke_20260822.md`,
`triage/runtime_provenance_audit_20260822.md`, and the 2026-08-23 live capture
logs contain the source-level and exact command evidence.  The decisive
sync-word discriminator is now settled for the failing dual-ERISC/14 KiB path:
the router build artifact
`/home/ttuser/.cache/tt-metal-cache/1141417705779835698/kernels/fabric_erisc_router/6598669829886012296/named_ct_arg_map_generated.h`
has `MY_ETH_CHANNEL=2`, `IS_LOCAL_HANDSHAKE_MASTER=1`,
`LOCAL_HANDSHAKE_MASTER_ETH_CHAN=2`, `NUM_LOCAL_EDMS=4`,
`EDM_CHANNELS_MASK=788` (`0x314`, channels 2/4/8/9),
`EDM_LOCAL_SYNC_PTR_ADDR=89088` (`0x00015c00`), and
`EDM_STATUS_PTR_ADDR=89104` (`0x00015c10`).  Live TTExaLens reads in
`triage/live_sync_capture_words_20260823.log` found `0x00015c00 == 0x00000000`
and `0x00015c10 == 0xa1b1c1d1` on e0,2/e0,4/e0,8/e0,9 during the 30 s timeout
recorded in `triage/live_sync_capture_fabric_smoke_20260823.log`.

That value rules out the `==3` master-poll visibility hypothesis and the `>3`
duplicate-producer hypothesis for that run.  It leaves a narrower dual-ERISC
firmware problem: no subordinate notification reached/landed at the master
sync word before timeout, or all subordinates were stuck before notify.  The
single-ERISC/8 KiB path is therefore an evidence-backed production workaround,
not a root-cause firmware repair.
