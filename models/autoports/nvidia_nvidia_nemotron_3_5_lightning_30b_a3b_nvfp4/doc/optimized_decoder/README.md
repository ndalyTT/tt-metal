# Optimized decoder — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 02 of the autoport pipeline: the functional NemotronH decoder block
(`tt/functional_decoder.py`, stage 01) optimized for a single Blackhole p300c chip
(1×1 mesh, 11×10 = 110 worker cores, 12 DRAM banks @ ~512 GB/s aggregate).

- Implementation: `tt/optimized_decoder.py` (same public prefill/decode/paged-KV contract
  as the functional decoder; `OptPolicy` defaults are the selected policy)
- Tests: `tests/test_optimized_decoder.py` (full functional matrix + traced stress),
  `tests/test_optimized_no_host_fallback.py`, `tests/test_optimized_long.py` (1M context)
- Candidate bench: `tests/bench_optimized.py`; perf artifacts: `tests/run_perf_collection_optimized.sh`
- Work log (all candidates, evidence, hardware notes): `work_log.md`
- Sparse-matmul silent-corruption repro: `tests/repro_sparse_matmul_out_block.py`

## Headline results (warmed, single layer, batch 1, ctx 2048)

| kind | prefill S=2048 | | traced decode /step | | decode speedup |
|---|---|---|---|---|---|
| | functional | optimized | functional | optimized | |
| attention | 5.1 ms | **2.1 ms** | 287 µs | **138 µs** | 2.1× |
| mamba | 51.0 ms | **24.3 ms** | 885 µs | **373 µs** | 2.4× |
| moe | 924.6 ms | **168.5 ms** | 2664 µs | **530 µs** | 5.0× |

Full-model decode estimate (52 layers): functional Σ = 23·0.885 + 6·0.287 + 23·2.664 ≈ 83.4 ms/token
→ optimized Σ = 23·0.373 + 6·0.138 + 23·0.530 ≈ **21.6 ms/token** of layer-stack time (3.9×).
Archived runs: `bench_final_{attention,mamba,moe}.log` (unprofiled, 32 traced replays).

Wall-clock numbers: `tests/bench_optimized.py` (32 traced replays); op tables:
`tracy/<kind>/{prefill,decode}_perf_report.{txt,csv}` (advice enabled; decode windows use
8 replays and `--no-warm-prefill` — see Tooling notes).

## Correctness (PCC vs fp32 HF reference, bar ≥ 0.995)

`pytest_main.log`: **41 passed, 1 intentional skip** — the full functional matrix run
against the optimized path: prefill+decode at S ∈ {32,128,129,333,1000} (aligned and
non-aligned), single-call batched prefill (B=2), staggered 4-user decode, batch-32 decode,
traced decode (8 steps, bitwise-idempotent replay), 96-replay traced stress, bitwise
determinism, chunked prefill + decode, and **real dequantized checkpoint weights**
(S=333, 3 decode steps, pytest_main.log: mamba 0.99971/≥0.99829, attention 0.99997/≥0.99999,
moe 0.99934/≥0.99915). Real weights are the acceptance gate (bar 0.995 everywhere);
synthetic mamba runs use a documented 0.98 diagnostic bar (`SYNTH_BAR`) because the
selected BFP4 projection weights quantize random synthetic weights to PCC ~0.989 —
the OPT-012 selection evidence is the real-weight PCC + latency, not the synthetic PCC.

`pytest_long.log` (advertised context 1,048,576, BFP8 KV cache):

| test | PCC |
|---|---|
| attention decode at position 1,048,575 over a full 1M BFP8 paged cache | 0.99986 |
| attention continuation chunk (511 tokens, non-aligned) at chunk_start 1,048,064 | 0.99841 |
| attention one-shot 32K prefill (exact sampled rows) | 0.99999 |
| mamba 4×32K chunked prefill, transposed group-width state carry (synthetic weights, 0.98 diagnostic bar) | 0.9897 per chunk, flat — no drift across 128K |

Functional-stage evidence at 1M with bf16 cache was 0.99997 (decode) / 0.9986 (chunk):
the BFP8 cache costs ≤ 1.1e-4 of decode PCC at the full advertised context.
`doc/context_contract.json` updated: KV cache bytes halve (0.5 GiB/layer at 1M).

Runtime fallback audit (`test_optimized_no_host_fallback.py`): 3 passed — no
torch/from_torch/to_torch/as_tensor/host-copies inside prefill or decode.
Watcher (`pytest_watcher.log`, `watcher/generated_watcher/watcher.log`): 12-test subset
(traced decode, stress, batch32, S=333 all kinds) under `TT_METAL_WATCHER=10`, clean.

## Selected policy (cumulative contract)

| group | dtype / fidelity | layout / config | measured row |
|---|---|---|---|
| decode residual + norms | BF16, HiFi4+fp32acc norm | width-sharded L1, 28 cores × 3 tiles, `LayerNormShardedMultiCoreProgramConfig` | 6.3 µs (was 42 µs on 1 core) |
| attention wqkv (packed Q/K/V, inherited) | **BFP4 × LoFi** | 1D mcast (72 cores), interleaved weights, L1 out | 25.7 µs (`LoFi BF16 x BFP4`) |
| attention wo | **BFP4 × LoFi** | 1D mcast (42 cores) | 22.7 µs |
| KV cache | **BFP8** paged (block 64); prefill fill cast to BFP8, decode update tensors BF16 | same page-table contract as functional | SDPA row `BF16, BFP8 => BF16` |
| SDPA decode | HiFi2, explicit `SDPAProgramConfig(grid=(11,10), q=0, k_chunk=512, exp_approx=False)` | k_chunk-512 accuracy pin kept from stage 01 | 30-35 µs @ ctx 2048 |
| mamba in_proj/out_proj (packed gate|xBC|dt, inherited) | **BFP4 × LoFi** | DRAM-sharded (12 bank cores) | 60 µs @ 230 GB/s, 26 µs @ 214 GB/s (`LoFi BF16 x BFP4`; 12-core compute floor — see accounting) |
| mamba SSM state | fp32, **transposed group-width (B, G, hpg·P, N)** | decay = column broadcast; dt folded into x; explicit bmm configs | state update 18+18 µs (was 62+62+17 µs) |
| MoE expert up/down | **BFP4 × LoFi**, inter padded 1856→1920, down N padded 2688→2816 | `ttnn.sparse_matmul`, 60 / 88 (11×8) cores, in0_block_w 12, **static nnz=6 at batch 1** (sel-mask sparsity), nnz=None otherwise | 72-74 µs each, `active=6/128`, `LoFi x BFP4 => BFP8` |
| MoE expert intermediates | **BFP8**, L1 (decode) | relu² via `unary_chain[RELU,SQUARE]` | 31 µs (was 60) |
| MoE shared expert | **BFP4 × LoFi**, inter padded 3712→3840 | 1D mcast | 22+22 µs |
| MoE router | fp32 gate matmul (4-core 1D config), fp32 score path, bf16 topk with fp32 max-subtract | routed_scaling folded into down weights | gate 14.6 µs |
| prefill projections | same weight dtypes, LoFi | 2D mcast, full grid, M sliced ≤2048 rows | in_proj 2048×2688×10304 ~0.5 ms |
| prefill SDPA | HiFi2, q/k chunks 256 | | 32K one-shot PCC 0.99999 |

Logical batch: decode supports 1..32 users in one padded tile row (tests at 1, 4 staggered,
32); tile-padding rows are masked out of MoE routing (batch mask) so they cannot inflate
the active-expert union. max_batch ≤ 8 keeps conv/SDPA scratch in L1; batch 32 uses DRAM
scratch (L1 CB collision otherwise — see work log).

## What was done (topology → geometry → precision)

1. **Operation-topology audit** (work_log.md, table): single-core decoder norm, DRAM
   interleaved residual, per-head Mamba tensor shuffles, dense-over-128-expert MoE
   elementwise, split-vs-packed projections (QKV and gate|xBC|dt were already packed in
   the functional stage — kept), out_proj→residual layout, router op chain.
2. **Decode residual sharded in L1** across norm → mixer → residual add for all kinds;
   boundary conversions only at the layer edge (public DRAM-interleaved contract kept).
3. **Mamba decode restructure**: SSM state stored transposed group-width `(B,G,hpg·P,N)`
   so all per-head work becomes 8 group-level matmuls; per-(head,pos) decay becomes a fast
   column broadcast (row-broadcast fp32 multiply measured 2.7× slower — 66.8 vs 24.5 µs);
   dt folded into x before the outer product; conv window slice removed via 32-row
   zero-padded taps; in-place `output_tensor=` state add (no copy op).
4. **MoE**: BFP4/LoFi experts (mandatory trial → selected on real weights), BFP8
   intermediates, `moe_seq_chunk=32` (single-M-tile sparse calls; unchanged (group,expert)
   pair count; kills the 6D permute), exact static `nnz=6` for batch-1 decode via the
   scatter-sel sparsity mask (deadlock-safe: count cannot depend on weight magnitudes),
   60/88-core sparse grids from inert padding, `unary_chain` relu², routing scale folded
   into weights, 4-core router matmul config.
5. **Mamba prefill**: explicit batched-matmul configs (the 4 SSD bmms were on 8-16 cores
   by default), RM-roundtrip big reshapes (~2.6× over ReshapeView), merged-M cs cumsum
   matmul (broadcast-in1 bmm only gets 4 cores), bf16 L-path, `(decay@pad_front)@states`
   associativity fusion, M-sliced 2D mcast projections (≤2048 rows/slice).
6. **Precision sweeps on real weights** (per-group, one at a time): attention BFP4
   selected; mamba BFP4 selected via the precision-locked geometry cross on the final
   code path (BFP4: 373-374 µs under both dense styles; BFP8: 381 ds / 407 1d; real-weight
   PCC 0.99952-0.99986) — the synthetic 0.989 PCC is documented as a diagnostic bar per
   OPT-012, not a veto; MoE experts + shared BFP4 selected; KV BFP8 selected with
   1M-context evidence. Packed projections (QKV; mamba gate|xBC|dt) were inherited packed
   from the functional stage and kept: the separate-candidate family is dominated here —
   all sub-projections share dtype/fidelity, the packed output feeds the head-creation /
   slice contract natively, and splitting only adds M=1-tile matmul launches (~5-10 µs
   each) and repeated activation reads with no enabling benefit to block geometry.

## Rejected candidates (all with measured evidence — see work_log.md)

| candidate | result | reason |
|---|---|---|
| fused relu in sparse_matmul (`fused_activation=RELU`) | decode PCC 0.9996→0.9947 | applied before full K accumulation; wrong |
| sparse_matmul wide out_block on down path | PCC 0.836 / 0.0002 (repro) | silent corruption bug; repro kept, issue to file |
| static nnz for batch>1 / prefill | n/a | union cardinality data-dependent → deadlock risk (tt-metal#45943) |
| 1D mcast for mamba projections (measured under both dtypes) | BFP8: 381→407 µs; BFP4: 374 µs = tie with ds | ds kept (no win, fewer L1 conversions) |
| DRAM-sharded (12-core) for BFP4 attention | 147 vs 138 µs | compute-floor at 12 cores; 1D wins |
| mamba BFP8 weights | 381 vs 373 µs (final-path cross, real weights) | BFP4 wins; BFP8 kept only as the synthetic-robustness fallback knob |
| bf16 router weights | ≤8 µs | router near-ties are correctness-sensitive |
| threshold (kth-value) expert select | — | ties can select >k experts → breaks exact-nnz contract |
| `ttnn.cumsum` for the segsum | 25 ms | 13× slower than the merged-M matmul |
| ReshapeView for big SSD reshuffles | 1612 vs 620 µs (16 MB) | ~40 GB/s effective; RM round trip selected |
| fused_relu+wide-ob prefill (the "127 ms" run) | corrupt | out_block bug; correct equivalent is 165-170 ms |
| in0_block_w sweeps beyond 12 (up: 7/14/21/28; down: 10/15/20/30) | flat ±4% | not the bottleneck at 60/88 cores |

## Performance accounting (decode step, batch 1, ctx 2048)

| kind | roofline (weights+cache / 512 GB/s) | device time | e2e (traced) | gap explanation |
|---|---|---|---|---|
| attention | 28 µs | 118 µs | 138 µs | SDPA 31 µs + create-heads/update-cache small-op floor (16 ops); dispatch ~20 µs |
| mamba | 51 µs (BFP4 weights 21.8 MB + fp32 state r/w 4.2 MB) | 284 µs | 373 µs | 56 small ops (fp32 state path, conv, dt) ≈ 3 µs launch floor each; in_proj/out_proj at the 12-core DRAM-sharded compute floor (230 GB/s) — the 1D-mcast alternative measured no faster (374 µs) |
| moe | 95 µs | 518 µs | 530 µs | sparse streams at ~42% DRAM peak; dense-over-E elementwise ~120 µs; router small-op chain ~120 µs |

Remaining gaps are named ttnn/runtime limitations (see `perf_summary.json`), each with a
targeted attempt behind it: sparse elementwise/epilogue fusion does not exist (unary_chain
was the available step), the down matmul is capped at 1×1 out_blocks by the corruption
bug (repro attached), TopK is single-core for this shape, and per-op trace dispatch is
the floor for the remaining small ops.

## tt-perf-report conclusions

Reports (advice enabled): `tracy/<kind>/{prefill,decode}_perf_report.txt`.
- Dominant dtype/fidelity verified in rows: `LoFi BF16 x BFP4` (attention, mamba
  projections, MoE shared), `LoFi x BFP4 => BFP8` with `active=6/128` (MoE experts),
  `BF16, BFP8` SDPA (BFP8 KV).
- Advice "High Op-to-Op Gap" flags SDPA decode (7 µs after the paged cache updates) —
  inherent update→SDPA dependency, ~7 µs/step, not actionable beyond tracing (done).
- Remaining `SLOW` markers are the named limitations above: 12-core DRAM-sharded
  compute floor (BFP4 attention rows moved to 1D mcast instead), sparse-matmul stream
  efficiency, and small-M matmuls where `SLOW` reflects the M=1-tile shape.
- MoE prefill profile uses a reduced S=512 window (identical op structure): the S=2048
  session overflows device-profiler buffers (see Tooling notes).

## Tooling notes / known issues

- `ttnn.sparse_matmul` **silently mis-computes** with `out_block != (1,1)` while
  `per_core_M > 1` on the `is_input_a_sparse` path (`tests/repro_sparse_matmul_out_block.py`;
  PCC 0.836/0.0002/0.001 vs 0.9936 baseline). Upstream issue to file against tt-metal.
  It also **hangs** on osw=2 with out_block=(1,1) (invalid, not validated) — one bounded
  tt-smi reset recovered the board (work log, hardware notes).
- The 2D mcast matmul **silently reads garbage** from DRAM width-sharded in1
  (PCC 0.0013); decode DRAM-sharded matmuls keep separate width-sharded weight copies
  (~40 MB extra DRAM per mamba/attention layer; a later stage can drop the interleaved
  copy if prefill switches config family).
- Tracy/device-profiler overflows on sessions with >~1000 profiled ops
  ("Op ... not present in cpp_device_perf_report.csv"); decode windows use
  `--no-warm-prefill --decode-iters 8`, MoE prefill uses a reduced S=512 window.
- Weight-conversion cache (`NEMOTRON_WEIGHT_CACHE`) keys include a content fingerprint —
  synthetic vs real tensors can never cross-contaminate (this bug was found and fixed
  during the stage; see work log step 15).

## Notes for later stages

- The decoder returns/accepts DRAM-interleaved activations at the layer boundary; a
  full-model stage should keep the width-sharded L1 residual flowing between layers and
  drop the boundary conversions (i2s/s2i ≈ 2.5 µs/layer/step).
- Static `nnz=top_k` is enabled only when `max_batch_size == 1`. A continuous-batching
  stage must keep `nnz=None` (or prove exact per-step counts) — see tt-metal#45943.
- Mamba decode still advances all `max_batch_size` state slots per step (unchanged
  functional-stage contract; vLLM-stage landmine noted in stage 01).
- `k_chunk=512` SDPA accuracy pin and the 512-aligned chunk-start requirement carry over
  unchanged from stage 01.
