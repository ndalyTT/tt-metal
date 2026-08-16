# Multichip mesh plan — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 03 (multichip-decoder). Baseline: `tt/optimized_decoder.py` (stage 02,
checkpoint b54c409ce37/b3fff654892) — the fastest verified single-chip TTNN
implementation (traced decode: attention 138 µs, mamba 373 µs, moe 530 µs).

## Target hardware

QuietBox2 Blackhole: 2 × p300c boards = 4 Blackhole chips (110 worker cores,
12 DRAM banks, ~512 GB/s DRAM each). UMD auto-discovery reports every chip with
exactly 2 Ethernet neighbors (`intra-mesh degree histograms mesh0 {2:4}`) — the
4 chips form a physical ring with 2 eth links per edge
(`p300_x2_mesh_graph_descriptor.textproto`: 2×2 device topology, `channels
{ count: 2 }`).

**Chosen mesh: `MeshShape(1, 4)` opened with `FABRIC_1D_RING`,
`ttnn.Topology.Ring` CCLs** — the same shape the in-tree GPT-OSS factory uses
for this exact SKU ("QuietBox 2 (2xP300)" → `(1,4)` + `FABRIC_1D_RING`). The
1×4 logical ring maps 1:1 onto the physical 4-cycle, so every CCL hop is one
physical hop. Verified on hardware: mesh opens, all_gather / reduce_scatter /
all-reduce composites produce correct sums under trace replay
(`ccl_microbench.log`, `ccl_decode_variants.log`, `ccl_tune.log`).

### Measured CCL costs (traced, warmed)

| payload (per-device) | op | links | time |
|---|---|---|---|
| 32×2688 bf16 (decode) | all_gather(dim0)+fast_reduce_nc, L1, no barrier | 1 | 34.6 µs |
| 32×2688 bf16 (decode) | same, DRAM + barrier | 1 | 39.4 µs |
| 32×2688 bf16 (decode) | reduce_scatter_minimal_async + all_gather | 1 | 48.1 µs |
| 32×2688 bf16 (decode) | all_gather only (floor probe) | 1 | 33.5 µs |
| 32×32 bf16 | all_gather only (launch floor) | 1 | 7.7 µs |
| 2048×2688 bf16 (prefill) | reduce_scatter + all_gather | 2 | 293 µs |
| 2048×2688 bf16 (prefill) | reduce_scatter + all_gather | 1 | 478 µs |
| 2048×2688 bf16 (prefill) | all_gather+fast_reduce | 2 | 588 µs |

Conclusions: the per-CCL-op launch floor is ~8 µs and decode-size all-reduce
costs ~35 µs; **minimizing the number of collectives per layer dominates every
other consideration at decode**. For prefill, bandwidth matters:
reduce-scatter+all-gather is the composite of choice — **pinned to
`num_links=1` (478 µs at S=2048)**: the 2-link composite (293 µs) turned out
to intermittently corrupt devices 1/3 on every other invocation (maxerr ~6 or
NaN; `tests/repro_rs_ag_links2_corruption.py`; rs alone and ag alone are
stable at both link counts — work_log step 6).
`ttnn.experimental.all_reduce_async` (one-shot) rejects this config (TypeError:
needs from_remote/to_remote multi-device semaphores; the composite path is the
supported one here). Linear topology all_gather measured 47.2 µs vs 32.3 µs
Ring — Ring selected.

## Parallelization strategy: 1D TP=4, replicated residual, one collective per layer

Every layer kind is tensor-parallel over the 4-chip ring with **replicated
activations** at the layer boundary; each mixer output is a row-parallel
partial reduced with a single all-reduce (decode: `all_gather(dim0)` +
`fast_reduce_nc`; prefill: `reduce_scatter(dim3)` + `all_gather(dim3)` at
**1 link** — the faster 2-link composite is corruption-pinned, see the CCL
table above). The decoder layer public contract is **replicated DRAM-interleaved
(1,1,B,2688)** in and out — identical for all three kinds, so stacked layers
compose with no boundary conversion; the sharded → replicated reduction is
inside the layer where the row-parallel projection requires it anyway.

### Residual-contract topology table (decode, batch 1, hidden 2688 = 84 tiles)

| contract | CCLs per layer | measured cost/layer | consumable by next layer? | verdict |
|---|---|---|---|---|
| **replicated residual: local partial → AG(dim0)+fast_reduce** | 1 | ~35 µs | yes — norms local, column-parallel projections read replicated input directly | **selected** |
| sharded residual: RS(dim3) after mixer, AG(dim3) before next projection | 2 | 33.5 (RS) + ~33 (AG) ≈ 67 µs + distributed-norm stats AG | yes, but needs `rms_norm_pre/post_all_gather` (3 ops replace 1) | rejected: 2× CCL count at a ~8 µs/op latency floor; hidden 672/device = 21 tiles starves the 28-core sharded norm |
| fused matmul+RS / AG+matmul boundary ops | ≥2 | n/a on BH for these shapes (no fused variant for DRAM-sharded/1D-mcast decode matmuls of this size) | — | rejected: no supported fused op for the M=1-tile decode shapes; would still leave a sharded residual (row above) |
| replicated compute (no TP) | 0 | 0 | yes | rejected: no speedup; kept only as the conceptual baseline |

At 2688 hidden × batch ≤ 32, the all-reduce payload is one tile-row
(172 KB gathered); reduce-scatter's bandwidth advantage is irrelevant and its
extra op latency is not. For prefill (S ≥ 512 rows) the composite flips:
RS+AG beats AG+local-reduce (478 vs 588 µs at S=2048 at the stable 1-link
setting; the 2-link 293 µs composite is corruption-pinned). Both are
implemented; the decoder picks by mode.

## Per-kind sharding plan

Notation: dims are (K, N) torch `weight.T` as loaded by the baseline;
`d` = device index 0..3. All per-device slices are assembled host-side in
device order and split with `ShardTensorToMesh` on the concat axis; replicated
tensors use the replicate mapper. All slice boundaries below are tile-aligned
(multiples of 32) unless noted.

### Attention (6 layers) — heads 32Q/2KV ×128, GQA

| tensor | global | per-device | mapping / padding |
|---|---|---|---|
| wqkv (packed Q\|K\|V) | 2688×4608 | 2688×1280 = [Q 8 heads (1024) \| K 1 head (128) \| V 1 head (128)] | column-parallel by head; **KV heads duplicated ×2** (KV0 → dev 0,1; KV1 → dev 2,3; Q 0-7/8-15 pair with KV0, 16-23/24-31 with KV1 — HF GQA order). Host concat (2688×5120), shard dim −1 |
| paged K/V cache | (blocks, 2, 64, 128) | (blocks, **1**, 64, 128) | local KV head per device; page table + cur_pos replicated; per-device cache bytes = ½ global |
| SDPA decode/prefill | 32 Q heads | 8 Q heads / 1 KV head | `nlp_create_qkv_heads(_decode)` with (8, 1); k_chunk=512 pin unchanged |
| wo | 4096×2688 | 1024×2688 | row-parallel over local concat-heads (heads contiguous per device → plain shard dim −2); output = partial → all-reduce |
| decode program configs | `_dram_mm_cfg`/`_mcast1d_cfg` on global dims | same helpers on local dims (K 2688→N 1280; K 1024→N 2688) | per-core work ÷4 |

No padding needed (1280 = 40 tiles, 1024 = 32 tiles).

### Mamba2 (23 layers) — 64 heads ×64, 8 groups, state 128, conv 4

Groups are the TP unit: device d owns groups {2d, 2d+1} = heads 16d..16d+15.
The gated RMSNorm is **per-group** (gsize = 512), so it stays device-local —
no distributed norm needed. All SSD/state ops are per-head/per-group → local.

| tensor | global | per-device | mapping / padding |
|---|---|---|---|
| in_proj (packed gate\|xBC\|dt) | 2688×10304 | 2688×**2576** (logical) = [gate 1024 \| x 1024 \| B 2×128 \| C 2×128 \| dt 16] | column-parallel with per-device repacking (global packing interleaves groups); the 16-col dt block is left logical (tile storage pads 2576→2592 implicitly); tile-pad lanes are killed by the zero pad rows of the local `expand_hp` selector |
| conv1d taps/bias, conv_block32 | width 6144 | width 1536 = [x_d 1024 \| B_d 256 \| C_d 256] | depthwise → column-parallel with the same repack |
| conv_state | (B,1,32,6144) | (B,1,32,1536) | local zeros |
| ssm_state (transposed group-width) | (B,8,512,128) fp32 | (B,2,512,128) fp32 | local zeros; layout per group unchanged |
| A, dt_bias | 64 | 16 (logical; tile pad zeros) | per-head slice |
| D_row, gated-norm weight | 4096 | 1024 | per-head slice (contiguous) |
| expand_hp selector | 64×4096 | 16×1024 (logical; tile-pad rows zero) | same values on every device (local heads → local cols) → replicated |
| out_proj | 4096×2688 | 1024×2688 | row-parallel (groups contiguous → plain shard dim −2); partial → all-reduce |

Local dims: heads 16, groups 2, inter 1024, conv_dim 1536, gw 512 (unchanged),
hpg 8 (unchanged). Prefill SSD batches shrink B·C·H 4×.

### MoE (23 layers) — 128 routed experts top-6 + 1 shared, relu², inter 1856

**Active-expert TP** (each device runs all gate-selected experts on a ¼-wide
slice), not expert-parallel — see rejected alternatives.

| tensor | global | per-device | mapping / padding |
|---|---|---|---|
| router gate w / bias | 2688×128 | replicated | router chain (gate matmul, sigmoid, top-k, scatter sel) runs identically on all devices from bitwise-identical replicated input → identical sel/sparsity on all devices; keeps the exact static `nnz=6` batch-1 contract per device |
| experts.up | 128×2688×1856 → padded 1920 | 128×2688×**480** (15 tiles) | column-parallel on the *padded* intermediate: stage-02's 1856→1920 padding divides exactly by 4 → per-device 480, zero waste added |
| relu² intermediates | (E,32,1920) bfp8 | (E,32,480) | elementwise, 4× smaller |
| experts.down (scale-folded) | 128×1920×2816(pad) | 128×**480**×2816 | row-parallel on intermediate; N stays hidden_pad 2816 (88-tile grid, out_block (1,1) corruption-bug pin unchanged); output = K-partial |
| expert combine | multiply w_e (1,E,32,2816) + sum over E | **batch-1: single matmul** `w0 (1×E) @ down (E × 32·2816)` — reads the 12 MB/dev tensor once instead of 3×, kills inactive-expert garbage via w=0, exact by linearity (padding rows sliced) | batch>1 keeps the baseline multiply+sum |
| shared up | 2688×3712 → pad 3840 | 2688×960 | column-parallel; stage-02 3712→3840 padding again divides by 4 |
| shared down | 3840×2688 | 960×2688 | row-parallel; partial summed with routed partial **before** the single all-reduce |
| sparsity/sel masks | (1,1,G,E) | replicated (identical by construction) | per-(G,E) work streams only active experts on every device |

Static nnz=6 at batch 1 stays valid: every device processes the same 6
gate-selected experts (count is data-independent per device). Active-expert
execution is preserved — no dense-all-expert fallback anywhere.

## Rejected strategies (with numbers)

1. **Expert parallelism (EP=4, 32 experts/device)** — expected active experts
   per device 1.5 but latency is max-bound (E[max] ≈ 3 of 6 for batch 1);
   per-device expert weight reads become data-dependent (expected ½, worst 6/6
   of global vs TP's deterministic ¼); static `nnz` becomes data-dependent →
   invalid (deadlock risk, tt-metal#45943) forcing the slower dynamic-nnz path;
   relu² stays full-width. Strictly worse for batch-1 latency on every axis.
2. **Hybrid EP=2 × TP=2** — E[max(X, 6−X)], X~Binom(6,½) ≈ 3.7 experts/device
   × ½-width slices ≈ 0.31 of global bytes vs TP=4's exact 0.25, plus dynamic
   nnz and routing-mask complexity. Rejected.
3. **2×2 2D mesh (TP=2 × TP=2, split K and N)** — halves the dense-over-E
   combine tensor, but requires collectives on *two* mesh axes per layer
   (≥2 CCL ops ≈ +35 µs) to save ~13 µs of elementwise; hidden 2688 is too
   small to feed a 2D decomposition at M=1 tile. Rejected by the CCL floor.
4. **Sharded residual contract** — see topology table: 2 CCLs/layer ≈ +32 µs
   over replicated at decode, and 21-tile-per-device norms. Rejected.
5. **Replicated attention (no TP, no CCL)** — ties TP at 2K context
   (saves the 35 µs all-reduce, loses ~35 µs of projection/SDPA sharding) but
   loses 2× on per-device KV-cache bytes and 2× on SDPA cache streaming at
   long context (1M decode SDPA reads 0.53 GB/layer replicated vs 0.27 GB
   sharded), and would double advertised per-device KV memory. Rejected.
6. **`all_reduce_async` one-shot / linear topology / barrier-less prefill** —
   measured or unsupported, see CCL table.

## Predicted vs measured decode budget (batch 1, ctx 2048, per layer, traced)

| kind | single-chip | predicted | measured (final default policy) | prefill S=2048 single → multi |
|---|---|---|---|---|
| attention | 138 µs | ~140 µs | **118 µs** (1.17×) | 2.0 ms → **1.1 ms** (1.8×) |
| mamba | 373 µs | ~280 µs | **309 µs** (1.21×) | 24.3 ms → **8.7 ms** (2.8×) |
| moe | 530 µs | ~265 µs | **413 µs** (1.28×) | 168.5 ms → **92.5 ms** (1.82×) |

Decode is launch-latency-bound on this model (hidden 2688, M=1 tile). The
prediction misses on MoE/mamba came from three effects quantified after
profiling (work_log step 8, tracy tables):
- the per-device MoE up-projection has only 15 N tiles → the 1D sparse grid
  caps at 15 cores (62 GB/s); mitigated with a full-K in0 block for the
  static-nnz decode path (62→~45 µs) — a named `ttnn.sparse_matmul`
  parallelization limit at this expert width, not fixable by config;
- the replicated router chain (~120 µs of gate/topk/scatter/small ops) and
  the dense-over-E combine do not shrink under TP;
- the mamba decode small-op launch floor (~55 ops) is count-bound, not
  size-bound.
Full 52-layer stack estimate: decode 21.6 → 17.3 ms/token (1.25×, 31%
efficiency); prefill S=2048 4.45 → 2.33 s (1.9×, 48% efficiency). Prefill
scales best where compute-bound (mamba SSD 2.8×).

## KV-cache / context contract impact

Per-device attention KV at 1M context: 1 KV head × 1,048,576 × 128 × 1.0625 B
× 2 (K+V) = **0.27 GiB/layer/device** (was 0.53 single-chip); 6 layers =
1.6 GiB/device. Mamba/MoE unchanged (context-free per-device state shrinks
4×). Weights ÷4 per device. Advertised context stays 1,048,576 — capacity
strictly improves; `doc/context_contract.json` updated with the mesh section.
