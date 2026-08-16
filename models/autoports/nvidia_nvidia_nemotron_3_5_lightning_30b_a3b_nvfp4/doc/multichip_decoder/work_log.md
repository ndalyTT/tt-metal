# Multichip decoder work log — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 03 of the autoport pipeline. Baseline: stage-02 optimized decoder
(`tt/optimized_decoder.py`, checkpoint b54c409ce37 + b3fff654892).
Target hardware and strategy: see `mesh_plan.md` (written before coding the
final path, per the multichip skill).

## Steps

1. **Hardware discovery** (2026-08-16). `tt-smi -s`: 2 x p300c boards
   (000004613193402c chips 0,1; 0000046131935060 chips 2,3), 4 Blackhole
   chips, UMD auto-discovery intra-mesh degree histogram `{2:4}` = physical
   4-cycle with 2 eth links/edge (`p300_x2_mesh_graph_descriptor.textproto`).
   `MeshShape(2,2)` and `MeshShape(1,4)` both open; GPT-OSS's in-tree factory
   maps this SKU ("QuietBox 2 (2xP300)") to (1,4) + `FABRIC_1D_RING`.
   Selected the 1x4 ring (every CCL hop = one physical hop).

2. **CCL microbenchmarks** (before any decoder code; logs
   `ccl_microbench.log`, `ccl_decode_variants.log`, `ccl_tune.log`):
   - decode payload (32x2688 bf16): all_gather(dim0)+fast_reduce_nc 34.6 us
     (L1, no barrier) / 39.4 us (DRAM+barrier); rs+ag 48.1 us; all_gather
     alone 33.5 us; 1-tile all_gather 7.7 us (per-op latency floor).
   - prefill payload (2048x2688): rs+ag 293 us @2 links / 478 @1 link;
     ag+reduce 588 @2 links.
   - `all_reduce_async` one-shot: TypeError (needs from/to_remote semaphore
     variant not exposed here); Linear topology slower than Ring (47 vs 32 us);
     `chunks_per_sync`/`num_workers_per_link` kwargs not accepted by this
     checkout's all_gather_async binding.
   - Conclusion: decode = 1 CCL per layer (gather+local-reduce), prefill =
     rs+ag at 2 links. Correctness of all composites verified vs torch sums
     under 64-128 trace replays.

3. **Plan** (`mesh_plan.md`): 1D TP=4, replicated residual, one all-reduce per
   layer; attention 8Q+1KV heads/device with KV duplication x2; mamba
   group-parallel (2 groups/device, per-device repacked in_proj/conv, local
   gated group-norm); MoE active-expert TP (replicated router keeps exact
   static nnz=6; stage-02 1856->1920 padding divides exactly into 480/device).
   Rejected with numbers: EP=4, EP=2xTP=2, 2x2 2D, sharded residual,
   replicated attention, bfp8 CCL payloads (not attempted for v1; noted).

4. **Implementation** (`tt/multichip_decoder.py`): TP mixers subclass the
   stage-02 mixers and inherit both forwards unchanged; only construction
   differs (local dims + `ShardTensorToMesh`/`ReplicateTensorToMesh` weights,
   per-device host-side repacking for the packed mamba in_proj / conv /
   attention wqkv layouts). Decoder wrapper adds the per-layer collective.
   Local-dim consequences worked through before coding: mamba per-device
   packed width 2576 (dt block = 16 local head cols; tile-pad lanes killed by
   the zero rows of the local expand_hp selector), attention qkv_dim 1280,
   MoE per-device inter_pad 480 / shared_pad 960 / hidden_pad 2816 (88-core
   down grid and the out_block=(1,1) corruption-bug pin unchanged).

5. **HANG + infrastructure finding**: first smoke test (baseline
   OptimizedDecoder on a 1x1 submesh interleaved with multichip CCLs in one
   process) deadlocked in `reduce_scatter_minimal_async`
   (`ring_reduce_scatter_minimal_async_writer` stuck in
   `noc_semaphore_wait_min`, `ring_reduction` in `cb_wait_front`;
   tt-triage callstacks in `triage/hang1_rs_prefill_callstacks.txt`).
   Isolation (`tests/repro_submesh_ccl_hang.py`):
   - rs+ag rows=352/2048, links 1/2, standalone mesh-only: all pass;
   - identical CCL after creating a 1x1 submesh and running one matmul on it:
     hangs (>120 s, killed).
   Conclusion: interleaving single-device submesh ops with mesh CCLs
   deadlocks the CCL on this system — infrastructure/runtime limitation, not
   a model bug. Recovery: bounded `tt-smi -r`, all 8 device rows visible,
   mesh smoke OK. Workaround: the single-chip baseline for the PCC comparison
   runs in a separate process (`tests/gen_singlechip_baseline.py`) and its
   outputs are replayed from disk. Staged for OPERATOR to file upstream with
   the repro.

6. **Debug round 1** (isolation scripts, mesh-only):
   - `fast_reduce_nc` returns the tile-padded row count (Bt=1 -> 32); the
     decode all-reduce now slices back to Bt (shape divergence otherwise
     broke the replicated-output contract).
   - mamba per-device in_proj (PCC 0.9937 vs torch slice) and full per-device
     mixer partials (0.986 = synthetic-BFP4 level) verified correct against a
     per-device torch SSD reference before touching the CCL path.
   - **CCL finding**: `reduce_scatter_minimal_async -> all_gather_async` at
     `num_links=2` corrupts devices 1/3 on every other call (maxerr ~6, or
     NaN) — repro `tests/repro_rs_ag_links2_corruption.py`; `rs` alone and
     `ag` alone are stable at both link counts; semaphore reset does not fix
     it; barrier on/off does not fix it. `num_links=1` composite measured
     stable over 32 repeated calls across rows {64,128,352,2048}. Prefill
     all-reduce pinned to 1 link (478 us at S=2048 vs 293 at the broken
     2-link setting). Staged for OPERATOR to file upstream.

7. **Debug round 2 — mamba prefill C>=3 garbage (PCC ~0.0004)**: bisection
   (S sweep) showed C={1,2} SSD chunk counts pass and C>=3 fail regardless of
   tile alignment; per-op isolation found the stage-02 `_bmm_cfg` heuristic
   emits `grid_cores * per_core_M < total_M_tiles` at the TP-local batch
   count B*C*H = 48 (grid 9x10=90 x pcM 2 for 192 M tiles), and
   `MatmulMultiCoreReuseProgramConfig` silently computes garbage for the
   uncovered tiles (PCC 0.00016 on the isolated matmul; 0.9655 on a 1x1 mesh
   with the same under-covered config — repro
   `tests/repro_bmm_undercovered_grid.py`). The single-chip H=64 shapes
   happened to always land on exactly- or benignly-covered grids, so stage 02
   never saw it. Fix: `_bmm_cfg_exact` in multichip_decoder (config only when
   coverage is exact; default heuristic otherwise), overriding `_bmm` in the
   TP mamba mixer. After the fix: mamba prefill PCC 0.9898 at C=3 (S=320/333)
   and C=4 (S=500) — the synthetic-BFP4 level. Staged for OPERATOR as an
   upstream validation-gap issue (op should reject under-covered configs).

8. **Perf tuning round (per the optimize skill, decode traced e2e)**:
   - AR-reduce variants at (4,1,32,2688): fast_reduce_nc / ttnn.sum / add-tree
     all ~37.5 us e2e (the reduce overlaps the gather; the 23-27 us
     "device FW duration" of fast_reduce in the profile is producer-stall,
     not extra wall time). AR kept as ag+fast_reduce.
   - tt-perf-report decode findings (tracy/moe): up sparse 62 us on 15 cores
     @62 GB/s (core-starved: per-device inter_pad is only 15 tiles), down
     sparse 27 us on 88 cores @150 GB/s, router chain (gate fp32 matmul 15 us
     on 4 cores, TopK 25 us single-core, scatter/untilize/typecast chain)
     unchanged from stage 02 and replicated (does not shrink under TP).
   - MoE decode policy sweep (bench_multichip --policy, 32 traced replays):
     ibw 12 -> 437 us, 28 -> 425, 42 -> 420, 84 -> 413 us (selected);
     moe_dec_l1=False -> 522 (rejected); moe_down_dec ibw 15 -> no gain.
   - **Incident**: `moe_up_pf=(0,84)` (dynamic-nnz prefill path) produced inf
     on device 1 and poisoned the board across process restarts until a
     bounded `tt-smi -r` (subsequent known-good configs also failed until
     reset; all clean after). Decode ibw=84 with static nnz re-verified
     correct post-reset (prefill 0.99955, decode 0.99953). Prefill up ibw=42
     then validated separately (PCC 0.99951) and accepted: MoE prefill
     S=2048 119.5 -> 92.5 ms. Recovery recorded per tt-device-usage:
     reset + list (8 rows) + rerun.
   - relu2 unary_chain probed standalone: 14.4 us at (1,E,32,480) — the
     69.6 us FW duration in the profile is stall time, not compute; no change.

9. **Final evidence battery** (single serialized run, `/tmp` script; all
   artifacts under this directory):
   - Final default-policy benches (32 traced replays): attention 118 us
     decode / 1.1 ms prefill; mamba 309 us / 8.7 ms; moe 413 us / 92.5 ms.
   - Fresh same-day single-chip baselines (`bench_singlechip_*.log`,
     bench_optimized on 1x1): 138/373/529 us decode, 2.0/24.2/168.4 ms
     prefill — matching the stage-02 archived numbers.
   - Tracy prefill+decode windows regenerated with the final policy
     (`tracy/<kind>/`); MoE up sparse now 39 us @100 GB/s on its 15-core
     grid (was 62 @62 GB/s before the ibw change).
   - Fallback audit 3 passed; watcher subset 12 passed
     (TT_METAL_WATCHER_DISABLE_ETH=1), watcher.log clean, archived.
   - Long-context on the mesh (`pytest_long.log`, 3 passed): 1M decode over
     the per-device bfp8 paged cache PCC 0.99986; non-aligned 511-token
     continuation chunk at 1,048,064 PCC 0.99841; one-shot 32K PCC 0.99999;
     mamba 4x32K chunked state carry PCC 0.9897 flat (synthetic bar) —
     all at single-chip stage-02 levels.

10. **Stage review round 1** (independent reviewer, verdict more-work-needed,
    two P2 findings; both fixed):
    - P2a: `ccl_microbench.log` / `ccl_decode_variants.log` were cited but
      missing (the original `tee` writes failed on a not-yet-created doc dir).
      Regenerated on hardware — all numbers reproduce (decode ag+reduce
      39.4 µs w/ barrier, 34.5 L1 no-barrier; prefill rs+ag 478 @1 link /
      293 @2 links; ag+reduce 588 @2 links). The rerun's correctness checks
      additionally captured the 2-link corruption live (`correct=False` on
      the links=2 rows — the every-other-call parity documented in step 6).
    - P2b: stale "2 links" prose in the module docstring and one mesh_plan
      paragraph contradicted the corruption-pinned `prefill_ar_links = 1`;
      both now state 1 link with the pin and repro pointer.
    - Reviewer "other concerns" addressed: mesh_plan mamba rows corrected to
      the implemented logical 2576 packing (dt=16, implicit tile pad);
      `get_ccl_manager` cache hardened against id-aliasing after
      close/reopen (identity-validated strong ref).
    - Noted, deliberately not changed: 68 inherited-from-stage-02
      MemoryConfig-mismatch warnings (op self-corrects; same family in
      stage-02 logs); bfp8 CCL payload candidate recorded for the full-model
      stage (perf_summary named limitations); tracy decode windows are
      untraced by profiler necessity while headline numbers come from traced
      replays.

11. **Stage review round 2: verdict `clean-pass`** (same independent
    reviewer, delta review of git diff 5b509d7cc8fe..9184b63e27aa). Both P2
    findings verified closed against the raw artifacts; the regenerated CCL
    logs re-derive every mesh_plan decision-table row within 0.1-0.4 µs and
    additionally capture the 2-link corruption live. Reviewer's one
    non-blocking pointer fix (bfp8-CCL candidate missing from
    perf_summary.json named limitations) applied in the checkpoint commit.

## Checkpoint commits (branch agentic-research/hous/multigoal-claude, local only, never pushed)

- 5b509d7cc8fe — multichip decoder stage (implementation, tests, docs,
  evidence, context contract)
- 9184b63e27aa — stage review round-1 fixes (regenerated CCL logs, 1-link
  prose, mamba table, CCL-cache hardening)
- c077cde1cab — perf_summary bfp8-candidate pointer + review clean-pass
  record
- (this SHA-recording line lands in a final follow-up commit, same pattern as
  stages 01/02)

## Evidence checklist (filled as produced)

- [x] Mesh/CCL characterization logs (`ccl_*.log`)
- [x] Plan with tensor table + rejected alternatives (`mesh_plan.md`)
- [x] Multichip vs single-chip TTNN PCC (all kinds, prefill + decode):
      attention 0.999999, moe 0.99999, mamba 0.99996 (`pytest_main.log`)
- [x] Functional matrix vs CPU reference: 42 passed, 1 intentional skip
      (S ∈ {32,128,129,333,1000}, B∈{1,2,4,32}, real weights ≥0.9983)
- [x] Paged KV (permuted tables everywhere) / staggered / batch32 / traced
      (8-step + 96-replay stress) / bitwise determinism incl. collectives
- [x] Stacked-kind chain layout contract (on-device mamba→moe→attention,
      all-device replication asserted at every readback)
- [x] Long-context on the mesh (`pytest_long.log`, 3 passed: 1M decode
      0.99986, 511-token chunk at 1M offset 0.99841, 32K one-shot 0.99999,
      mamba 128K carry 0.9897 flat)
- [x] Runtime fallback audit (`pytest_no_host_fallback.log`, 3 passed)
- [x] Watcher-clean run (`pytest_watcher.log`, 12 passed;
      TT_METAL_WATCHER_DISABLE_ETH=1 — watcher does not fit the fabric
      ACTIVE_ETH kernel-config buffer, documented false-negative-free
      exception: all worker/dispatch cores watched)
- [x] Warmed single-chip vs multichip latency + speedup/efficiency
      (`bench_multichip_*.log`, `bench_singlechip_*.log`, README table)
- [x] tt-perf-report tables + provenance (`tracy/<kind>/`)
- [x] Updated context contract (doc/context_contract.json multichip section)
