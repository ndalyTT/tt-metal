# Optimized multichip decoder work log — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 04: optimize the stage-03 multichip decoder (`tt/multichip_decoder.py`,
TP=4 on the 1x4 QuietBox2 Blackhole ring) in place. Baseline checkpoints:
5b509d7cc8f + 9184b63e27a + c077cde1cab + 1635bffb7f8.

## Step 0 — baseline reproduction (before numbers, this session, 2026-08-16)

`python tests/bench_multichip.py --kind <k> --skip-correctness` (default
MultichipPolicy, 32 traced replays; logs `baseline_<kind>.log`):

| kind | warmed prefill S=2048 | traced decode /step |
|---|---|---|
| attention | 1.2 ms | 118 µs |
| mamba | 8.3 ms | 309 µs |
| moe | 92.6 ms | 413 µs |

Matches the stage-03 archived numbers (1.1/8.7/92.5 ms, 118/309/413 µs).
Device health: `tt-smi -ls --local` all 4 chips visible before starting.

## Step 1 — operation-topology audit (from stage-03 tracy tables + code)

Sources: `doc/multichip_decoder/tracy/<kind>/decode_perf_report.txt` (stacked
tables, per-device-step values below = Device Time Sum / 8 device-steps),
`tt/multichip_decoder.py`, `tt/optimized_decoder.py`.

Decode device-time vs e2e (per step): attention ~102 µs device / 118 e2e
(gap 16 µs), mamba ~193 µs device / 309 e2e (gap 116 µs — launch-bound,
~55 ops), moe ~411 µs device / 413 e2e (gap ~0 — device-bound).

| # | Path element | Current op sequence | Cost /step/dev | Candidate lower-movement/fused replacement | Dtype/fidelity constraint | Action |
|---|---|---|---|---|---|---|
| T1 | decode all-reduce (all kinds) | [i2s→L1] + all_gather_async(dim0, BF16 attn/mamba, BFP8 moe) + fast_reduce_nc + slice | AG 26.5 µs (bf16) / 20.5 µs (bfp8) + 2.3 + 2 | (a) BFP8 payload for attn/mamba (halves gather bytes; MoE already BFP8); (b) persistent_output_tensor on AG; (c) one-shot ttnn.all_reduce — already blocked in stage 03 (work_log step 2: `all_reduce_async` TypeError, needs a from/to_remote semaphore variant not exposed in this checkout; AG-alone 33.5 µs vs AG+fast_reduce 34.6 µs bounds one-shot headroom at ~1-2 µs) | partial K-sums quantized to BFP8 before reduction → PCC gate | try a, b; c re-cited from stage-03 blocker |
| T2 | inter-layer residual | layer I/O replicated DRAM interleaved; every layer does i2s(28-core width shard) at entry + s2i at exit | ~2×1.3 µs + 2 dispatches | keep residual width-sharded L1 across layers (contract change, documented for full model) | none | try |
| T3 | prefill all-reduce | reduce_scatter_minimal_async + all_gather_async @1 link BF16 (2-link composite corrupts — pinned, repro) | 478 µs @S=2048 | (a) BFP8 payload (~half); (b) mixed links rs@2+ag@1 (corruption repro gate); (c) matmul_reduce_scatter_async fused with the row-parallel projection; (d) persistent_output_buffers | BFP8 partial quantization → PCC gate | try a,b,c,d |
| T4 | MoE combine (dense over E=128) | typecast+permute w → multiply (1,128,32,2816)×w_e 45 µs → sum(dim=1) 15 µs | ~67 µs (+transpose 7) | combine-as-matmul: A=(w@R)*IdMask (1,1,32,E*32), out=A@view(down,(1,1,E*32,2816)) — one pass over down instead of two | matmul accum ≥ current bfp8 elementwise sum; garbage inactive rows killed by 0 weights (BFP8 has no NaN/inf) | try (decode+prefill chunks) |
| T5 | MoE relu² | unary_chain RELU+SQUARE on dense (1,128,32,480) BFP8 | 33 µs | (a) act dtype BF16; (b) mul(up, relu(up)); (fused-relu-in-matmul already rejected stage-02: PCC 0.9996→0.9947, applied pre-K-accumulation) | act BFP8 policy | probe |
| T6 | MoE router gate matmul | fp32 typecast + matmul 32×2688×128 FP32×FP32 HiFi4, 4 cores (N=4 tiles caps 1D grid), 97 GB/s | 14-15 + 2 µs | router_bf16=True (existing policy flag): BF16×BF16→FP32, no typecast, half weight bytes. DRAM-sharded blocked: N=4 tiles < 12 banks | routing top-k parity on real weights (subtract-max trick already handles bias resolution) | try + parity evidence |
| T7 | MoE TopK | TopKDeviceOperation width 128, single core | 25 µs | pad E→256/512 with −1e9 to hit multi-core path if it exists | exact top-k semantics must be preserved | probe |
| T8 | MoE up sparse | sparse_matmul 15 cores (N=480/dev=15 tiles structural 1D-grid cap), ibw=84, 100 GB/s | 39 µs | core-starved: N-tile cap is structural; padding N reads more bytes than the extra cores return (checked stage-03) | — | keep, documented |
| T9 | mamba SSM state | persistent fp32 (B,2,512,128) in DRAM; decayed-mul + add + typecast read/write DRAM | ~3 ops on 512 KB | move persistent state to L1 | fp32 kept | try |
| T10 | mamba small-op chain | ~55 ops/step (reshape/slice/typecast/bmm), launch-bound gap 116 µs | gap-dominated | inherited stage-02 contract; no structural multichip change identified beyond T1/T2; op count already minimized in stage-02 review | — | keep, documented |
| T11 | repeated same-input projections | wqkv packed (1 matmul), mamba in_proj packed ([gate|x|B|C|dt] per device), MoE shared up/down separate from routed (different op class: dense vs sparse) | — | already packed per OPT-001/OPT-010 in stages 01-03 | — | keep |
| T12 | fused CCL+matmul (decode) | AG output feeds fast_reduce (not a matmul); next-layer first matmul consumes replicated input with no preceding CCL | — | no adjacent matmul+CCL pair exists in the 1-collective decode design; fused AG-matmul family belongs to the gathered-input decomposition (see families below) | — | n/a, documented |

Multi-device family comparison (decode, measured in stage-03 CCL microbenches,
re-cited here as the family baseline; `ccl_microbench.log`/`ccl_decode_variants.log`):

- replicated residual + 1 collective/layer (AG(dim0)+local reduce): 34.6 µs —
  **selected** (latency floor ~8 µs/CCL op means CCL count dominates decode).
- reduce-scatter+all-gather (sharded-residual carry): 48.1 µs for the CCL pair
  alone, before any distributed-norm cost; a fractured residual would still
  need the hidden gathered before wqkv/in_proj/up (column-parallel consumes
  full hidden) → ≥2 CCLs/layer. Rejected on measured CCL-count grounds, not
  by an immediate-restore measurement.
- fused matmul+RS / AG+matmul in decode: members of the ≥2-CCL family above.

## Steps (this stage)

2. **MoE combine-as-matmul (T4)** — implemented `moe_combine_matmul` in
   `_MoEMixer._experts` (policy-gated, default off for the single-chip
   path): `routed = A @ view(down, (1,1,E*32,hidden_pad))` with
   `A = (w @ R) * IdMask`, replacing typecast+reshape+permute+multiply
   (45 µs) + expert-sum (15 µs) with two small ops + one matmul pass over
   the dense-E down tensor. First failure: `ttnn.as_tensor` requires
   `memory_config` with `device` — fixed. Measured (bench_multichip moe,
   correctness on): decode **413 → 367 µs/step**, prefill S=2048
   **92.6 → 89.6 ms**, PCC prefill 0.99952 / decode 0.99954 (= baseline
   0.9995 level). Inactive-expert garbage safety: BFP8 has no NaN/Inf
   encodings, so zero weights annihilate garbage exactly — the same
   argument the old multiply-by-zero combine relied on.

3. **BFP8 all-reduce payloads (T1a/T3a)** — `ccl_bfp8_decode` writes the
   payload dtype directly from the producing output projection
   (`_ar_payload_dtype`: attention wo, mamba out_proj emit BFP8; MoE mixer
   output was already BFP8), so no typecast op is added; `ccl_bfp8_prefill`
   typecasts once before rs+ag. Measured (correctness on):
   - attention: decode 118 → **111 µs**, prefill 1.2 → **1.0 ms**; PCC
     0.99998 pf / 0.99999 dec — unchanged from baseline.
   - mamba (+`mamba_state_l1`): decode 309 → **301 µs**, prefill 8.3 → 8.3 ms
     (mamba prefill AR is a small fraction); synthetic PCC 0.9896/0.9896/0.9887
     (baseline synthetic ~0.9897 flat; 0.98 diagnostic bar) — real-weight
     gate rerun in the final battery below.
   - attribution: mamba `ccl_bfp8` alone 302 µs → `mamba_state_l1` ≈ 1 µs,
     kept (exact change, frees DRAM traffic on the state ops).

3b. **MoE router gate matmul (T6)** — `router_bf16=True` (BF16 weights +
   BF16 input, fp32 logits out, HiFi4): decode 367 → **360 µs**; PCC values
   bit-identical to the fp32-router run at S=333 + 2 decode steps (same
   top-k selections). Real-weight routing-parity evidence in the final
   battery. DRAM-sharded gate matmul is shape-blocked: N=128 = 4 tiles < 12
   DRAM banks (per-bank shard under one tile).

3c. **Combine matmul fidelity (T4)** — `moe_combine_lofi=True`: 367 µs, no
   change vs HiFi2 (M=1 tile, launch/BW-bound). Kept HiFi2 (equal speed,
   higher fidelity). Rejected LoFi with same-harness evidence.

4. **Persistent AG output + sharded residual I/O (T1b/T2)** — attention with
   `ccl_bfp8 + ar_persistent + resid_sharded_io`: decode **106 µs** (−5 µs
   over bfp8 alone); PCC bit-identical to the bfp8 run (both changes are
   exact). Inter-layer residual contract becomes replicated width-sharded L1
   (28-core grid); entry accepts either layout so single-layer tests and
   DRAM-fed traces still work.

5. **Full-stack candidates per kind** (bench_multichip, correctness on):
   - moe (combine + router_bf16 + persist + shardio + bfp8-prefill-AR):
     **355 µs** decode / **89.6 ms** prefill (PCC 0.99951/0.99954/0.99952).
   - mamba (bfp8 CCLs + state_l1 + persist + shardio): **297 µs** / 8.3 ms.
   - attention (bfp8 CCLs + persist + shardio): **106 µs** / 1.0 ms.

6. **Combine-matmul geometry sweep (T4, OPT-004/014)** — `moe_combine_ibw`
   under the final dtype policy (BF16 A × BFP8 down, HiFi2), K=128 tiles,
   88 cores × per_core_N=1: ibw 8 → 368 µs, **16 → 360 µs (kept)**,
   32 → 387 µs (same-run config family: combine+router_bf16, no
   persist/shardio).

6b. **MoE act dtype (T5)** — `moe_act_dtype=bf16` (relu² unary in BF16
   instead of BFP8, wider down-mcast/combine reads): decode 396 µs vs 360 —
   **rejected with evidence** (the relu gain is eaten by doubled expert-
   activation traffic). `moe_fused_relu` remains rejected from stage 02
   (relu applied before full K accumulation; PCC 0.9996→0.9947).

6c. **Attribution (T1b/T2)** — attention decode-only: bfp8 111 µs,
   +persistent AG output 108, +sharded resid I/O 109, both 106. Each is
   ~2-3 µs, exact; both kept.

6d. **Mixed prefill CCL links (T3b)** — `probe_stage04_ops.py --probe
   rs2_ag1` (32 iters, torch-checked every call, 2048×2688):
   rs@2+ag@1 corrupts every readback (128/128 — the rs@2-in-composite is
   the broken half); **rs@1+ag@2 is stable (0/128)** → prefill_ag_links=2
   is a legal candidate; measured in the full-stack runs below.

7. **TopK padding probe (T7)** — `probe_stage04_ops.py --probe topk`:
   k=6 latency 128-wide **29.5 µs**, 256-wide 49.9 µs, 512-wide 89.4 µs
   (all correct). No faster multi-core path appears at wider widths on this
   build — padding rejected with measured evidence; the single-core ~25 µs
   TopK stays a named limitation.

8. **prefill_ag_links=2 (T3b) — rejected on real-path corruption.** The
   isolated rs@1+ag@2 probe passed 32/32, but the full bench with the same
   setting broke the replicated-output contract on device 2 in all three
   kinds (maxdiff 0.03 attention / 2.9 mamba / **inf** moe at the very first
   prefill). Board health verified afterwards (`tt-smi -ls` + known-good
   MoE rerun reproduced 361 µs). Both prefill link counts stay pinned at 1;
   this extends the stage-03 2-link corruption family (now: rs@2-in-composite
   corrupts every call; ag@2 corrupts under real mixed shapes/dtypes).

8b. **Fused matmul+reduce-scatter (T3c, OPT-008)** — adapted
   `matmul_reduce_scatter_async` to its real contract in three rounds
   (persistent intermediate+output buffers, 3 global semaphores, explicit
   2D mcast program config, then a grid rebalance 8x6 → 11x8 with the RS
   workers on the top rows): fused **422 µs** (8x6) / **369 µs** (11x8) vs
   separate matmul+rs **362-366 µs** at the prefill wo shape
   (2048x1024 @ 1024x2688 bf16, scatter dim 3). The matmul loses more grid
   than the RS overlap returns; with BFP4 weights in the real path the
   matmul is even faster and the imbalance worse. Rejected with measured
   whole-pair evidence (`probe_stage04_ops.py --probe mm_rs`).

9. **Final default policy flipped in `MultichipPolicy`** (combine matmul,
   router_bf16, mamba_state_l1, bfp8 CCL payloads, persistent AG output,
   sharded residual I/O; links pinned 1/1) and re-gated on real weights —
   `realweight_final_policy.log`:
   - attention 0.99997 pf / 0.99999+0.99999 dec, 106 µs / 1.0 ms;
   - mamba 0.99972 pf / 0.99951+0.99986 dec (stage-03 floor was ≥0.9983 —
     within the same band), 297 µs / 8.3 ms;
   - moe first run hit `device 2 differs by inf` — residual board poisoning
     from the earlier ag@2 inf (stage-03 documented this poisoning mode;
     the intervening decode-only "health" rerun had no readback compare).
     Recovery per tt-device-usage: bounded `tt-smi -ls` / `tt-smi -r` /
     `tt-smi -ls` (8 rows), mesh smoke OK; post-reset rerun **passes**:
     0.99914 pf / 0.99900+0.99944 dec (bar 0.995), 354 µs / 85.9 ms.
   - moe PCC delta vs stage-03 (0.9993/≥0.9992 → 0.9991/0.9990): attributed
     by a router-fp32 control run with **bit-identical PCCs**
     (0.9991444543611648 etc.) — top-k routing selections are unchanged by
     `router_bf16`; the small delta comes from the BFP8 payload/combine
     dtype, at bar and accepted. router_bf16 keeps −7 µs (354 vs 361).

10. **Final evidence battery round 1** — pytest main matrix **42 passed,
    1 intentional skip** (`pytest_main.log`). Two failures elsewhere:
    - fallback audit: `ttnn.as_tensor called inside a runtime pass` — the
      persistent-AG buffer was allocated lazily inside the first decode
      call. Fixed: preallocated at decoder `__init__`
      (`_alloc_ar_buf`), runtime only looks up the cache.
    - watcher subset: `test_batch32_decode[attention]` broke the
      replicated-output assert once (device 1 maxdiff 0.0390625).

    Anomaly ledger:
    - Observed anomaly: one-time replication violation (0.039, device 1,
      eager batch-32 attention, watcher run, after traced tests in-process).
    - Evidence: first `pytest_watcher.log` (superseded), failing assert in
      `utils_mc.py:36`.
    - Affected path: decode all-reduce with the *lazy-allocated* persistent
      AG output tensor (same defective code the fallback audit flagged —
      host allocation inside the runtime pass).
    - Control: after preallocating the buffer at init, the identical
      watcher subset passed 3x (12/12 each) and the isolated test passed;
      the failure never reproduced post-fix.
    - Likely subsystem: in-pass lazy host allocation of the CCL persistent
      output while mixed traced/eager passes were live.
    - Resolution: fixed (allocation moved to init); post-fix watcher/audit
      evidence archived (`pytest_watcher.log`, `pytest_no_host_fallback.log`).

11. **Final evidence battery round 2** (clean board, final defaults,
    post-fix): fallback audit **3 passed**, watcher subset **12 passed**
    (watcher.log clean, TT_METAL_WATCHER_DISABLE_ETH=1 as in stage 03),
    long context (NEMOTRON_LONG_TESTS=1), tracy + tt-perf-report, final
    headline benches — logs in this directory.

12. **Long-context gate: mamba_state_l1 rejected.** First long run:
    attention 1M decode + 32K one-shot PASS, mamba 128K chunked state
    carry FAILED with `Out of Memory: ... 150994944 B L1 buffer ...
    each bank needs 1376256 B, free 1290496 B` at chunk 1. Bisect with
    `/tmp/drv_mamba128k.py` (test-identical build): defaults → OOM at
    chunk 1; `mamba_state_l1=False` alone → PASS. The persistent L1 state
    written between chunks pins mid-arena addresses and the 32K-chunk SSD
    fp32 intermediate no longer fits. Default reverted to DRAM state
    (decode cost: ~1 µs). This preserves the context contract (32K chunked
    prefill) instead of trading it for a decode micro-win. Long suite
    rerun after the revert: **3 passed** (`pytest_long.log`) — 1M decode
    PCC 0.99985 (stage-03: 0.99986), 511-token continuation chunk at
    1,048,064 PCC 0.99835 (0.99841), one-shot 32K 0.99999, mamba 4x32K
    chunked carry 0.9896 flat (0.9897) — all at stage-03 levels with the
    full optimized policy (bfp8 CCLs, combine matmul, persistent AG,
    sharded resid I/O).

13. **Router chain in L1 (tt-perf-report advice)** — the final decode report
    still showed 56 DRAM-interleaved small binaries + a DRAM TopK input in
    the MoE router chain. `router_l1=True` anchors the gate logits (and the
    inheriting sigmoid/add/max/topk/scatter chain) in L1: decode
    **355 → 347 µs**, PCC bit-identical. Kept as default. (Warmed-prefill
    single-shot readings ranged 85.9-92.6 ms across this session's MoE
    runs — single-measurement noise; decode uses 32 traced replays.)

14. **router_l1 prefill regression + gate.** Prefill A/B (2 runs each):
    router_l1 91.5/91.5 ms vs off 89.7/89.6 ms — reproducible +1.9 ms at
    prefill T. Gated to decode-size routes (`T == TILE`); MoE prefill back
    to 89.6 ms with the decode win kept.

15. **Full battery rerun on the exact final defaults** (router_l1 T-gate
    was the last change). All archived logs reflect the final policy:
    - `final_default_bench.log`: attention **106 µs / 1.0 ms**, mamba
      **298 µs / 8.3 ms**, moe **348 µs / 89.6 ms** (synthetic PCC at
      baseline levels printed in-run).
    - `pytest_main.log` **42 passed, 1 skipped**; `pytest_no_host_fallback.log`
      **3 passed**; `pytest_watcher.log` **12 passed** with
      `watcher/generated_watcher/watcher.log` clean (0 error/assert lines);
      `pytest_long.log` **3 passed**.
    - MoE tracy re-collected post-router_l1 (`tracy/moe/`): decode device
      sum 343 µs/device-step vs 348 e2e — device-bound; router-chain DRAM
      binaries moved to L1 visible in the report.
    - Real-weight MoE rerun on final code: PCC bit-identical to step 9
      (router_l1 is exact), 348 µs decode, 86.0 ms prefill (real-weight
      prefill consistently ~86 ms vs synthetic ~89.6 — weight-content
      timing noise band noted).

16. **Stage review round 1** (independent xhigh subagent): verdict
    `more-work-needed`, two P2 findings; both fixed:
    - P2a (doc): README's perf-report section attributed the ~4.1 µs
      `32x128x4096` combine weight-replication matmul row to the router
      gate; the real gate row (`32x2688x128`) is 9.5 µs (was 14-15 µs
      fp32). README corrected; router_bf16's e2e −7 µs decision unaffected.
    - P2b (untried row advice): gate-matmul HiFi2 advice. Added
      `router_hifi2` knob and measured (`router_hifi2_ab.log`): real
      weights decode 347 µs (vs 348), step-0 PCC bit-identical
      (0.9989961881512267), but prefill PCC 0.99897 vs 0.99914 and decode
      step-1 0.999439 vs 0.999443 (HiFi2 perturbs the fp32 logits →
      routing weights); synthetic 348 µs, no e2e gain. **Rejected**: no
      measurable e2e win, small real-weight PCC cost. Default stays
      HiFi4 + fp32 acc.
    - Reviewer other-concerns addressed in-place: T1(c) one-shot
      all-reduce now cites the stage-03 TypeError blocker + ~1-2 µs
      headroom bound; `chunks_per_sync`/`num_workers_per_link` blocker
      cross-cited from stage-03; the combine-ibw vs up-sparse-ibw role
      distinction noted under the CCL table.

17. **Stage review round 2: verdict `clean-pass`** (same independent
    review flow, delta review of 2e224362a92..bc6761ffeb8). Both P2s
    verified closed against the raw CSV/logs; cross-cites verified against
    the stage-03 work log; no new inconsistencies. Reviewer hard-check
    gap (evidence `.log` files gitignored, matching stages 01-03) fixed
    beyond precedent: the bench/pytest/A-B evidence logs are force-added
    to the checkpoint commits so the raw before/after and battery logs
    survive a workspace wipe. Raw tracy ops CSVs and the raw 1.1 MB
    watcher.log stay untracked (repo 500 KB pre-commit limit); their
    compact derivatives (perf_report .txt/.csv, provenance, and the
    pytest_watcher.log summary) are tracked.

## Checkpoint commits (branch agentic-research/hous/multigoal-claude, local only, never pushed)

- 2e224362a92 — optimized multichip decoder stage (implementation, tests,
  docs, tracy, probes)
- bc6761ffeb8 — stage review round-1 fixes (README gate-row correction,
  router_hifi2 A/B + rejection, stage-03 blocker cross-cites)
- 26fd12d9d6b — review round-2 clean-pass record + compact evidence logs
  force-added past the *.log ignore
- (this SHA-recording line lands in a final follow-up commit, same
  pattern as stages 01-03)

## CCL row table (final path; OPT-009)

| CCL row | when | payload dtype | in/out memcfg | axis/dim | topology | links | persistent out | persistent intermediate | row time | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| all_gather_async (decode AR gather) | every layer, every token, traced | BFP8 (was BF16 attn/mamba) | L1 interleaved → L1 interleaved | cluster_axis 1, dim 0 | Ring | 1 | **yes** (`persistent_output_tensor`, preallocated at init) | n/a (op has none) | ~20 µs | kept: bfp8 −6 µs, persistent −2..3 µs |
| fast_reduce_nc (decode AR reduce) | every layer, every token | BFP8 | L1 → L1 | dim 0 | local | — | n/a | n/a | ~2 µs (overlapped) | kept (stage-03: reduce variant irrelevant, e2e-identical) |
| reduce_scatter_minimal_async (prefill AR) | once per layer per prefill call, untraced | BFP8 (was BF16) | DRAM → DRAM | cluster_axis 1, dim 3 | Ring | 1 (rs@2-in-composite corrupts every call — probe) | not used | not used | ~half of bf16 rs+ag 478 µs | kept bfp8; persistent buffers not used: untraced once-per-call collective, shapes vary per S, and the buffer contract needs llama_ccl-style intermediate shape plumbing — alloc-only benefit on a non-hot path |
| all_gather_async (prefill AR gather) | once per layer per prefill call | BFP8 | DRAM → DRAM | cluster_axis 1, dim 3 | Ring | 1 (ag@2 passed isolated probe but corrupts the real replicated contract — step 8) | not used (same rationale) | n/a | — | kept |

`chunks_per_sync` / `num_workers_per_link` / `num_buffers_per_channel`: left
at op defaults; the decode AG is a latency-floor 172 KB→86 KB payload (probe
floor ~8 µs/op) where worker-count tuning targets bandwidth-bound transfers.
Stage-03 additionally recorded the exact blocker for the overload the model
uses: these kwargs were not accepted by this checkout's cluster-axis
`all_gather_async` binding (stage-03 work_log step 2).

Note on sparse-matmul geometry: the MoE up-sparse `in0_block_w` role was
swept with numbers in stage 03 (12→437, 28→425, 42→420, 84→413 µs decode;
its work_log step 8) — the ibw 8/16/32 rows in the candidate table above
are for this stage's new combine matmul, a different role.

## Candidate summary (traced warmed decode, µs/step; prefill S=2048)

| candidate | attention | mamba | moe | decision |
|---|---|---|---|---|
| stage-03 baseline (reproduced this session) | 118 / 1.2 ms | 309 / 8.3 ms | 413 / 92.6 ms | before |
| + moe_combine_matmul | — | — | 367 / 89.6 ms | kept |
| + router_bf16 | — | — | 360 | kept (bit-identical routing, real weights) |
| moe_combine_lofi | — | — | 367 | rejected (no gain; HiFi2 kept) |
| moe_combine_ibw 8 / **16** / 32 | — | — | 368 / 360 / 387 | ibw=16 kept |
| moe_act_dtype=bf16 (relu² trial) | — | — | 396 | rejected (traffic outweighs relu gain) |
| + ccl_bfp8_decode(+prefill) | 111 / 1.0 ms | 302 / 8.3 ms | (payload already BFP8) | kept |
| + mamba_state_l1 | — | 301 | — | **rejected after long-context gate** (step 12: OOMs 32K-chunk prefill; ~1 µs decode gain) |
| + ar_persistent | 108 | — | — | kept (preallocated at init) |
| + resid_sharded_io | 109 | — | — | kept (also removes per-layer boundary ops when stacked) |
| + router_l1 (decode-size routes only; step 13/14) | — | — | 347-348 | kept |
| **final default (all kept minus state_l1)** | **106 / 1.0 ms** | **298 / 8.3 ms** | **348 / 89.6 ms** | after (`final_default_bench.log`) |
| prefill_ag_links=2 | corrupt | corrupt | corrupt (inf) | rejected, pinned 1 |
| fused matmul_reduce_scatter_async (prefill wo shape) | 369-422 vs 362-366 separate | — | — | rejected after 3-round adaptation |
| TopK pad 256/512 | — | — | 49.9/89.4 vs 29.5 | rejected |
| router_hifi2 (gate matmul HiFi2, review P2b) | — | — | 347-348 (no gain) | rejected (real-weight PCC 0.99897 vs 0.99914 pf; no e2e win) |
