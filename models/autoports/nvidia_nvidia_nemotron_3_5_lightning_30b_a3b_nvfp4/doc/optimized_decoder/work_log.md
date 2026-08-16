# Optimized decoder — work log

Stage 02 (optimized-decoder) for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 on a
1×1 Blackhole p300c mesh (11×10 = 110 worker cores, 12-bank DRAM @ ~512 GB/s), branch
`agentic-research/hous/multigoal-claude`. Baseline: the stage-01 functional decoder
(`tt/functional_decoder.py`, evidence in `doc/functional_decoder/`).

Implementation: `tt/optimized_decoder.py` (self-contained rework of the functional decoder;
same public prefill/decode/paged-cache contract). Candidate sweeps were driven by
`tests/bench_optimized.py` (PCC vs the fp32 CPU reference at S=333 non-aligned + 2 decode
steps, warmed prefill S=2048 wall, 32 traced decode replays).

## Functional baseline (from doc/functional_decoder/perf_summary.md)

| kind | prefill S=2048 | decode wall/step (traced) | decode device/step |
|---|---|---|---|
| mamba | 51.0 ms | 885 µs | 420 µs |
| attention | 5.1 ms | 287 µs | 268 µs |
| moe | 924.6 ms | 2664 µs | 1616 µs |

All functional matmuls: BF16 weights/activations, HiFi4+fp32acc, DRAM interleaved,
default program configs. tt-perf-report stacked tables identified: MoE sparse_matmul 95%
of prefill and 57% of decode; mamba decode 61% matmul (in_proj/out_proj DRAM-bound BF16)
plus ~150 µs/step of small-op/TM overhead; attention decode with a 42 µs single-core
LayerNorm and non-sharded BF16 projections; mamba prefill 34% ReshapeView.

## Operation-topology audit (decode, per step, from the functional tracy CSVs)

| kind | sequence (material ops) | defects found | action |
|---|---|---|---|
| all | DRAM-interleaved rms_norm (42 µs, 1 core!) → mixer → residual add | norm single-core; residual in DRAM | width-sharded L1 residual (28 cores over 84 tiles) + LayerNormShardedMultiCoreProgramConfig; boundary i2s/s2i only at layer edges |
| attention | xqkv mm (67 µs) → create heads → paged_update ×2 → SDPA (37) → concat → wo mm (85, "SLOW") | BF16 weights, no program configs, packed QKV already present (kept) | DRAM-sharded decode matmuls, BFP4 weights, BFP8 KV cache, explicit SDPA config (full grid, k_chunk 512) |
| mamba | in_proj (147) → 3 slices → conv (2 mm + untilize/slice/tilize window) → dt (fp32) → per-head repeat_interleave ×2 (27 µs) → outer bmm → state mul/add (fp32 row-bcast) → y bmm → gated norm → out_proj (85) | per-head (B,H,1,·) tensors force tiny-tile reshapes; row-bcast fp32 mult 62 µs ×2; conv window slice untilize round trip | transposed group-width SSM state (B,G,hpg·P,N): group-level matmuls, col-bcast decay (24.5 vs 66.8 µs measured), dt folded into x, zero-padded 32-row conv taps (no window slice), selector-matmul dt/dA expansion |
| moe | router (~20 small ops incl fp32 gate mm 37-67 µs, 1-core topk 24.6) → sparse up → relu ×2 passes → 6D permute → sparse down → w-mul → sum → shared (2 mm) | dense-over-128-expert elementwise; sparse matmuls 20/42 cores with 1×1 out_subblocks; runtime-nnz overhead; DRAM intermediates | see MoE section |

## Key decisions and evidence (chronological)

1. **DRAM width-sharded weights are silently garbage under the 2D mcast prefill matmul**
   (PCC 0.0013 vs 0.9998 interleaved, single-op repro in the log `/tmp` bench history).
   Decode DRAM-sharded matmuls keep their own width-sharded copy (`_dual_weight`).
2. **DRAM-sharded decode matmuls on Blackhole run on 12 (bank) cores** and are
   compute-floor-limited there (~28.7 µs for the 5.8 MB BFP4 shared-expert matmul,
   ~202 GB/s). A 1D-mcast many-core candidate family was measured for every dense
   projection: it **loses** for attention/mamba (attention 149→164 µs, mamba 399→424 µs;
   the interleave conversions and mcast overhead outweigh the extra cores) and **wins
   slightly** for the MoE shared expert (541→531 µs step). Selected: `ds` for
   attention/mamba, `1d` for the MoE shared expert.
3. **Row-broadcast fp32 multiply is ~2.7× slower than full elementwise** (66.8 vs
   24.9 µs on the (1,8,128,512) state; column-broadcast in a transposed layout is 24.5 µs).
   The SSM state is stored transposed (B,G,hpg·P,N) so the decay is a column broadcast;
   dt is folded into x before the outer product (removes the second broadcast);
   `ttnn.add(..., output_tensor=ssm_state)` removes the copy op.
4. **Batched-matmul default configs use 4-16 cores.** Explicit
   `MatmulMultiCoreReuseProgramConfig` with batch-folded per_core_M spreads work across
   the grid (dBx outer: 35.8→17.7 µs; the four SSD prefill bmms: ~3 ms each @8-16 cores →
   full grid). Constraints found: per_core_M > per-batch M must be a multiple of it AND
   divide the total; per_core_M ≤ per-batch M must divide it.
5. **sparse_matmul out_block bug** (`tests/repro_sparse_matmul_out_block.py`): with
   per_core_M > 1, any out_block ≠ (1,1) silently corrupts the is_input_a_sparse (down)
   path — PCC 0.836 (ob=(1,2)+osw2), 0.0002 (ob=(1,2)+osw1), 0.001 (ob=(8,2)) vs the
   0.9936 quantization baseline; no assert fires. Model-level symptom: prefill PCC
   0.99955→0.9978 with identical decode results. Wide out_blocks are used only for
   single-M-tile sparse calls. Upstream issue to file.
6. **`moe_seq_chunk = 32`**: every sparse call becomes single-M-tile (bug-safe wide
   out_blocks legal everywhere), total (group,expert) pair count is unchanged, the
   G>1 6D permute disappears. Prefill 275→165 ms.
7. **Static `nnz=top_k` for batch-1 decode** (decode 767→568 µs): sparsity is built from
   the **scatter sel mask** (exactly top_k ones per row regardless of weight magnitude),
   masked with the batch mask, so with max_batch==1 the union has exactly 6 nonzeros and
   the tt-metal#45943 deadlock precondition (actual ≠ static count) cannot occur.
   Batch > 1 and prefill keep nnz=None (union cardinality is data-dependent).
   The functional-stage "always nnz=None on Blackhole" rule was a mismatch-safety rule;
   the sel-mask construction removes the mismatch, watcher run is clean (see below).
8. **Expert width padding 1856→1920 (60 tiles)** and **down output padding 2688→2816
   (88 tiles)**: rectangular 60-core / 88-core (11×8) sparse grids with per_core_N=1
   (avoids the buggy wide out_block on the down path). Padding is mathematically inert
   (zero weight columns/rows; outputs sliced back). Decode 621→579 µs.
   in0_block_w swept (up 7/12/14/21/28 K-tile divisors of 84; down 10/12/15/20/30 of 60):
   flat within noise at 60/88 cores (579 µs for 12/12 and 21/20; 602 for 7/10) → kept 12/12.
9. **`unary_chain[RELU, SQUARE]`** replaces relu+multiply for relu²(x): single pass,
   30.9 vs 59.9 µs on the 7.9 MB dense-expert intermediate. Decode 579→548 µs.
   **Fused relu inside sparse_matmul is rejected**: `fused_activation=RELU` is applied
   before full K accumulation on this path (decode PCC 0.9996→0.9947); evidence in
   bench history, kept out of the final path.
10. **routed_scaling_factor (2.5) folded into the down-projection weights** (exact —
    output is linear in down): one fewer per-step multiply.
11. **Router**: explicit 4-core 1D config for the fp32 gate matmul (67→14.6 µs).
    A threshold-select (kth-value compare) alternative to the scatter path was
    **rejected**: ties can select >k experts, which breaks the exact-nnz contract.
    bf16 router weights kept as a *rejected* candidate (router near-ties are
    correctness-sensitive; gain ≤8 µs).
12. **Weight dtype selection (real dequantized checkpoint weights, S=333 non-aligned,
    3 decode steps)**:
    - attention BFP4 wqkv/wo: prefill 0.99997, decode 0.99999; 146 vs 149 µs (BFP8).
      **Selected BFP4** (equal speed at the 12-core compute floor, half the DRAM).
    - mamba BFP4 in_proj/out_proj: real weights pass (0.99952-0.99986) and 392 vs
      399 µs, but synthetic-weight PCC is 0.989 (below the 0.995 suite bar). Win is
      ~2%; **selected BFP8** for robustness. Recorded per OPT-012: this is not a
      synthetic veto of a material real-weight win — the win is negligible because the
      12-core DRAM-sharded matmul is compute-floor-bound, not bandwidth-bound.
    - MoE experts BFP4+LoFi (mandatory trial): real-weight prefill 0.99934, decode
      0.99915-0.99955. **Selected.** Shared expert BFP4 likewise.
    - KV cache BFP8: real-weight attention passes (above); 1M-context decode PCC in
      `pytest_long.log`. **Selected** (halves cache bytes; context_contract updated).
13. **Mamba prefill**: RM-roundtrip reshapes for the big SSD reshuffles (ReshapeView
    runs at ~40 GB/s effective; untilize+view+tilize measured 620 vs 1612 µs on 16 MB,
    973 vs 3028 µs on 67 MB) — 8 call sites; merged-M cs cumsum matmul (broadcast-in1
    batched matmul only gets 4 cores → 2D mcast over the full grid); bf16 L-path
    (subtract dtype=bf16 + bf16 mask, drops a typecast); `(decay @ pad_front) @ states`
    associativity fusion. 38.3→26.5 ms. `ttnn.cumsum` was measured (25 ms for the cs
    shape) and rejected.
14. **Batch-32 support**: forced-L1 conv-state/SDPA intermediates collide with static
    CB regions at batch 32 ("Statically allocated circular buffers ... clash with L1
    buffers"); they are L1 only when max_batch ≤ 8. batch32 tests pass.
15. **Weight-cache poisoning bug (test infra)**: `NEMOTRON_WEIGHT_CACHE` keys initially
    did not distinguish real from synthetic weights, so the full suite loaded synthetic
    experts into the real-weight MoE test (PCC 0.971, order-dependent). Cache keys now
    include a content fingerprint; full suite green (41 passed, 1 intentional skip).

## Hardware / tooling notes

- One sparse-matmul candidate (osw=2 with out_block=(1,1), an invalid combination that
  validation does not reject) hung the device. Recovery: killed the stale process,
  bounded `tt-smi -ls` / `tt-smi -r` / `tt-smi -ls` (all boards returned on first
  reset), mesh open/close smoke OK, resumed the stage. Infrastructure event, not a
  model result. The config builder now forces osw to divide out_block_w.
- Tracy/device-profiler on sessions with the chunked (65-call) MoE warm prefill plus
  32 traced replays overflows profiler buffers ("Op ... not present in
  cpp_device_perf_report.csv", "profiler buffer filled up"). Decode profiles are
  collected with `--no-warm-prefill --decode-iters 8`; prefill profiles separately
  (`tests/run_perf_collection_optimized.sh`).

## Final policy (OptPolicy defaults)

- Weights: attention BFP4, mamba BFP8, MoE experts BFP4, shared expert BFP4, router fp32.
- KV cache BFP8 (paged fill casts to cache dtype; decode update tensors stay BF16).
- Activations BF16; MoE expert intermediates BFP8; SSM dt/decay/state fp32.
- Fidelity: LoFi for all reduced-precision projections, HiFi2 for SDPA/SSD bf16 matmuls,
  HiFi4+fp32acc for norms, router, dt/decay path.
- Decode: width-sharded L1 residual (28 cores), sharded RMSNorm, DRAM-sharded matmuls
  (12 bank cores) for attention/mamba, 1D-mcast for MoE shared, 60/88-core sparse
  expert matmuls with static nnz at batch 1.

## Commands (repo root, python_env)

```bash
# main correctness suite (pytest_main.log): 41 passed, 1 skipped
python -m pytest models/autoports/<model>/tests/test_optimized_decoder.py \
    models/autoports/<model>/tests/test_optimized_no_host_fallback.py -v -s -rA
# long-context (pytest_long.log)
NEMOTRON_LONG_TESTS=1 python -m pytest models/autoports/<model>/tests/test_optimized_long.py -v -s -rA
# perf + tt-perf-report artifacts (tracy/<kind>/)
tests/run_perf_collection_optimized.sh {mamba,attention,moe}
# candidate bench
python models/autoports/<model>/tests/bench_optimized.py --kind moe [--policy k=v ...] [--real-weights]
# sparse_matmul out_block bug repro
python models/autoports/<model>/tests/repro_sparse_matmul_out_block.py
```

(`<model>` = nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4)

## Final results and evidence runs

- Main suite (`pytest_main.log`): **41 passed, 1 intentional skip** (moe chunked-prefill —
  stateless, chunking covered internally), including real-weight tests for all kinds,
  batch-32 decode, 96-replay traced stress, determinism, chunked prefill.
- Long-context suite (`pytest_long.log`): 3 passed — 1M BFP8-cache decode PCC 0.99986,
  511-token continuation chunk at 1,048,064 PCC 0.99841, one-shot 32K PCC 0.99999,
  mamba 4×32K state carry ≥ 0.99969/chunk. Two long-suite bugs found and fixed on the way:
  the fused prefill 2D-mcast config exceeded L1 CBs at 32K rows (now M-sliced ≤ 2048
  rows per program) and the batched-matmul config exploded per_core_M at 32K-token chunk
  counts (falls back to the default heuristic above per_core_M 64).
- Runtime fallback audit (`test_optimized_no_host_fallback.py`): 3 passed.
- Watcher (`pytest_watcher.log`, `watcher/generated_watcher/`): 12-test subset under
  `TT_METAL_WATCHER=10`, clean, including the static-nnz traced MoE decode path.
- Perf artifacts: `tracy/<kind>/{prefill,decode}_perf_report.{txt,csv}` + raw `ops_*.csv`
  + `provenance.txt` (advice enabled). Decode windows: 8 traced replays,
  `--no-warm-prefill`; MoE prefill: reduced S=512 window (profiler buffer limits).
- Final wall numbers (`bench_optimized.py`, 32 traced replays, unprofiled):

| kind | prefill S=2048 | traced decode /step | functional baseline |
|---|---|---|---|
| attention | 2.1 ms | 138 µs | 5.1 ms / 287 µs |
| mamba | 26.5 ms | 381 µs | 51.0 ms / 885 µs |
| moe | 168.6 ms | 530 µs | 924.6 ms / 2664 µs |

- Performance accounting: `perf_summary.json` (roofline / device / e2e per kind with
  named limitations). Dominant-row dtype/fidelity verified in the perf reports
  (`LoFi BF16 x BFP4`, `LoFi BF16 x BFP8`, sparse `active=6/128 LoFi x BFP4 => BFP8`,
  SDPA `BF16, BFP8`).
- Late candidate: attention decode dense style re-measured under the final BFP4 policy —
  1D mcast 138 µs beats DRAM-sharded 147 µs (the earlier ds win was at BFP8); default
  `attn_1d=True`, attention decode profile recollected on the final path.

## Stage-review round 1 (more-work-needed) and resolution

Reviewer verdict: more-work-needed with two P2 findings (full report retained in the
stage-review transcript; findings restated here with resolutions).

1. **P2: mamba precision decision violated OPT-012 / missing OPT-014 precision×geometry
   cross.** Resolution: ran the full same-era cross on the final code path (synthetic
   perf sweep + real-weight confirmation, `bench` logs 2026-08-16):

   | candidate | traced decode /step | real-weight PCC (S=333 + 2 steps) |
   |---|---|---|
   | BFP8 + DRAM-sharded (old selection) | 381 µs | 0.99998 / ≥0.99972 |
   | BFP8 + 1D mcast | 407 µs | — |
   | **BFP4 + DRAM-sharded (selected)** | **373-374 µs** | **0.99972 / ≥0.99952** |
   | BFP4 + 1D mcast | 374 µs | — |

   BFP4 wins the precision-locked cross on real weights → selected per OPT-012.
   The synthetic-weight PCC (~0.989) is now a documented diagnostic bar
   (`SYNTH_BAR["mamba"] = 0.98` in the tests, with rationale; real-weight acceptance
   stays 0.995). The earlier mixed-era 392/399/381 numbers in README/work-log are
   superseded by this table. Full suite + long suite re-run green with the new default
   (41 passed / 3 passed); mamba 128K chunks sit flat at 0.9897 (no drift), and the
   dominant rows now read `LoFi BF16 x BFP4` (60 µs in_proj / 26 µs out_proj —
   the 12-core compute floor predicted: only ~7 µs faster than BFP8 despite half the
   bytes, which is why the earlier "negligible win" reasoning existed; the win is real
   and the policy now follows the evidence).
2. **P2: stale README row times (14-17/12 µs) and module docstring.** Fixed: policy table
   now cites the final-path rows (wqkv 25.7 µs @ 72 cores, wo 22.7 µs @ 42 cores from
   `tracy/attention/decode_perf_report.csv`), and the module docstring reflects BFP4
   weights, static-nnz gating, and the transposed state layout.

Other reviewer concerns addressed:
- **Archived bench logs**: `bench_final_{attention,mamba,moe}.log` in this directory back
  the headline numbers (2.1 ms/138 µs, 24.3 ms/373 µs, 168.5 ms/530 µs).
- **Two remaining ~1.6-1.7 ms ReshapeView rows in mamba prefill**: identified as the
  x_h width-split and x_dt merge around the dt scaling — two call sites missed in the
  RM-roundtrip conversion. Fixed (`_reshape_big`); mamba prefill 26.4 → 24.3 ms, largest
  remaining ReshapeView is 377 µs (16 small ops totalling 2.5 ms).
- **Matmul "Mismatch between computed MemoryConfig ... Using computed config" warnings**
  (pytest_main.log): classification — the width-sharded output configs I provide use a
  contiguous rectangular grid; the matmul planner re-expresses the same shard shape on
  its round-robin ND grid and uses that. Shard shape, layout, and buffer type are
  identical; correctness and all perf rows are measured on the actual (computed)
  configs. Cosmetic, no action.
- **Upstream issues**: two are ready to file against tt-metal — (a) sparse_matmul
  out_block silent corruption (`tests/repro_sparse_matmul_out_block.py` is the minimal
  repro + this work log's PCC table), (b) 2D-mcast matmul reading DRAM width-sharded in1
  as garbage. Not filed from this autonomous run: filing public GitHub issues is an
  outward-facing action outside this pipeline's authorization (same policy as
  never-push); the repro script, exact numbers, and issue text live in this evidence
  directory for the operator to file.
- **Prefill provenance**: mamba tracy windows recollected on the final BFP4 policy
  (provenance.txt has the run history; the latest entries are the current code state).
  Attention/moe prefill windows predate the decode-only `attn_1d` flag, which does not
  touch prefill code paths.
- **MoE trace idempotency**: not asserted (mamba/MoE replay at a fixed position is not
  bitwise-idempotent by design — mamba advances state in place; MoE is stateless so
  idempotency holds trivially but was not separately asserted; the 96-replay stress test
  covers replay stability for all kinds).

## Stage-review round 2 (more-work-needed) and resolution

1. **P2: stale metric citations after the BFP4 switch.** Fixed: `context_contract.json`
   mamba `optimized_evidence` now cites the current synthetic 0.9897-flat 128K result
   with the diagnostic-bar context and the real-weight 0.995-bar evidence pointer
   (prefill 0.99971 / decode ≥ 0.99829 from pytest_main.log); the README real-weight
   mamba decode minimum corrected to ≥ 0.99829 (pytest_main.log 3-step harness — the
   earlier ≥0.99952 was the 2-step bench harness).
2. **P2: watcher evidence predated the final policy.** Fixed: the 12-test watcher subset
   re-run under `TT_METAL_WATCHER=10` on the shipped defaults (mamba BFP4 + final prefill
   reshape path): 12 passed, watcher.log clean; `pytest_watcher.log` and
   `watcher/generated_watcher/` refreshed (2026-08-16 ~01:0x).

Other concerns addressed: the mamba precision×geometry cross candidate cells are now
archived (`bench_cross_mamba_{bfp8_ds,bfp8_1d,bfp4_1d}.log`: 381 / 406 / 374 µs —
reproducing the work-log table within 1 µs); the observed synthetic worst case (0.9822)
is noted next to `SYNTH_BAR` with guidance for a future flake; the operator hand-off for
the two unfiled tt-metal issues is called out in the checkpoint notes below.

## Operator hand-off

Two tt-metal bugs are staged for upstream filing (not filed from this autonomous run —
outward-facing action reserved for the operator):
1. `ttnn.sparse_matmul` silent corruption with `out_block != (1,1)` and `per_core_M > 1`
   on the `is_input_a_sparse` path — repro `tests/repro_sparse_matmul_out_block.py`,
   numbers in this log; also an unvalidated-config hang (osw=2 with out_block=(1,1)).
2. 2D-mcast matmul silently reading DRAM width-sharded in1 as garbage (PCC 0.0013) —
   repro recipe in this log (interleaved vs width-sharded in1 A/B).

## Stage-review round 3: clean-pass

Independent reviewer verdict: **clean-pass** (no required work, no hard-check gaps; all
anomalies controlled/fixed). Rounds 1-3 findings and resolutions are recorded above.
Review transcript: stage-review subagent (rounds 1-3), 2026-08-16.

## Checkpoint commits (branch agentic-research/hous/multigoal-claude, tt-metal repo — never pushed)

- b54c409ce37 — optimized-decoder stage: implementation (tt/optimized_decoder.py), tests
  (test_optimized_decoder.py, test_optimized_no_host_fallback.py, test_optimized_long.py,
  bench_optimized.py, repro_sparse_matmul_out_block.py, run_perf_collection_optimized.sh),
  evidence (doc/optimized_decoder/), context-contract update (doc/context_contract.json).
  Pre-commit formatters (black/isort/autoflake/whitespace) reformatted the staged files;
  a 3-test post-format smoke run passed on the committed code.
- (this SHA-recording commit follows immediately after.)
