# AutoTriage: `cumulative_bfp8_cache` warmed-prefill hang

> **Superseded hypothesis report.** The reshape-cache hypothesis below was
> subsequently refuted by an exact-shape changed-address cache-hit reproducer.
> AutoFix source inspection instead proved that BF16 prefill tiles were being
> raw-copied into BFP8 cache tiles, overrunning the paged-cache destination.
> Casting every prefill fill to the exact cache dtype fixed the original
> real-weight profile and a stronger three-warmup repeat; decode updates remain
> BF16 by contract. See `work_log.md`,
> `artifacts/autofix_fixed_cumulative_bfp8_cache_original_layer0_seq33.json`,
> and `artifacts/autofix_fixed_cumulative_bfp8_cache_warmup3_layer0_seq33.json`.
> This file is retained as the original triage record, not as the final root
> cause.

## Diagnosis

**Verdict:** the first actionable defect is most likely an unbalanced private scratch circular buffer in the tiled `ReshapeViewDeviceOperation` writer, exposed on cached replay. The writer reserves the one-page `c2` scratch CB before doing work, but exits by pushing that page without any wait/pop or consumer. If that credit survives the cached program replay, every writer blocks at its next initial `c2.reserve_back(1)`. Each reader can then stage one input tile into the one-page `c1`, and all readers block at their next `c1.reserve_back(1)`, exactly matching the capture. This is a source-backed hypothesis rather than a proved PC localization because tt-triage could not symbolize the BRISC PCs.

The hang is in the second (measured) prefill, after one successful warmup, not in decode trace replay. Sequence 33 is chunked as 32 + 1; only the tail sequence-1 chunk takes `OptimizedDeepSeekSparseMoE`'s L1 path. The stopped operation is op 2180, the reshape immediately after sparse routed-down. This first-use-success/second-use-hang pattern strongly discriminates program/CB reuse from illegal first-use geometry.

No implementation was changed and no hardware was used for this investigation.

## Root-cause ranking

1. **Unbalanced reshape writer scratch CB `c2` on cached replay — high confidence.** `writer_reshape_tiled.cpp:38-39` reserves its sole scratch page; `:84` pushes it at exit, but there is no consumer or self-pop. The program factory allocates exactly one output/scratch tile (`reshape_tiled_program_factory.cpp:349-358`). A balanced single-kernel scratch precedent performs `push -> wait -> pop` (`slice/.../reader_unary_unpad_dims_interleaved_start_id_tensor_args.cpp:56-66`). The Metal-2 reshape explicitly replaces the legacy working CB with private scratch and calls a DM-kernel producer/consumer DFB self-loop unsupported (`experimental/quasar/.../writer_reshape_tiled_metal2.cpp:45-48`). This mechanism predicts the captured state on all 12 cores.

2. **Tiled-reshape cached launch/runtime binding defect — medium confidence.** The reshape is a cached `WorkloadDescriptor`. Its reader binds input and mapping and its writer binds output plus identical page ranges (`reshape_tiled_program_factory.cpp:403-407`); the adapter re-patches bindings on a hit. A stale/missed writer launch or corrupted writer range/address would also leave `c1` full. However, the mapping tensor is deliberately owned by the cached workload (`:454-466`), so a simple mapping-buffer use-after-free is already fixed in current source and must not be proposed again.

3. **Allocation/address-sensitive L1 alias exposed by the BFP8 cache policy — low to medium confidence.** `cumulative_bfp8_cache` differs from `cumulative_dense_bfp8` only by `cache_dtype="bfp8"` (`optimized_decoder.py:182-195`), implemented as typecast, BF16-cache deallocation, and replacement (`:346-354`). The cache itself is DRAM (`fused_decoder.py:447-454`), so BFP8 does not directly add L1 pressure, but it changes allocation/address chronology and may expose stale cached arguments or an alias. One prior dense-BFP8 pass weakens a deterministic reshape-only theory but is only one observation and does not outweigh the exact CB signature.

4. **Sparse-matmul protocol defect — low confidence.** Op 2179 is recorded complete and op 2180 is running. Indexed sparse mode intentionally shortens the expert axis to `num_active=6` (`sparse_matmul_device_operation.cpp:65-69,232-289`), and the sparse factory uses that loop count and two multicast semaphores (`sparse_matmul_multicore_reuse_mcast_1d_optimized.cpp:77-94,284-292`). The reshape readers successfully read and push at least one sparse-output tile on every active core. Sparse output corruption remains possible, but it does not naturally explain a warmed-only, uniform CB-credit stop.

5. **BFP8 cache math, hardware, or Ethernet NoC failure — low confidence.** Execution stopped after sparse down in a BF16 L1 reshape, before decode trace. Worker magic/L1-location/assert checks and ARC/DDR health were good. Ethernet NoC counter warnings appeared broadly, including inactive devices, and are not localized to the 12 reshape workers.

## CB and semaphore ledger

| Operation/resource | Producer | Consumer | Capacity/protocol | Captured or inferred state | Assessment |
|---|---|---|---|---|---|
| Reshape `c0` mapping | NCRISC reader reserves, reads mapping, pushes once per output page (`reader:43-49`) | BRISC writer waits and pops once per output page (`writer:40-42,75`) | One mapping page | A reader blocked later in `c1` has already pushed the current `c0`; writer is not consuming normally | Secondary backpressure, not root |
| Reshape `c1` input | NCRISC reader reserves/reads/pushes each new source tile (`reader:53-75`) | BRISC writer waits, pops on transitions, and final-pops (`writer:45-62,77-83`) | One BF16 tile | All 12 NCRISCs stopped at reader line 68 `reserve_back(1)`: the sole slot is occupied and the writer has not released it | Direct observed wait; victim of writer stall |
| Reshape `c2` working scratch | BRISC writer alone reserves once (`writer:38`) and uses the address for every output page | No other kernel consumes it | One BF16 tile; writer pushes at exit (`writer:84`) | After successful warmup, cached replay can see no free credit; missing symbols prevent direct confirmation of BRISC line 38 | Leading root cause |
| Reshape semaphores | None | None | CB-only handshake plus NoC barriers | None to inspect/reset | Rules out a local semaphore-cycle theory |
| Sparse op 2179 CBs | Sparse readers/compute/writers | Internal to completed op | Indexed `num_active=6`, 32-core configured path | Op is complete; its output is op 2180 input | Upstream, unlikely live blocker |
| Sparse multicast semaphores | One in0 sender and receivers; two semaphore IDs | Sparse workers | Created across the sparse core set | No sparse kernel is current in the op window | Completed upstream protocol |
| Dispatch queues | Host prefetch/dispatch | Device workers | Dispatch waits for worker completion | Device 1 dispatch waits for workers; prefetch subsequently blocks on dispatch pages | Downstream consequence |

## Triage evidence

- Device 1 alone has op 2180 running; op 2179 is `SparseMatmulDeviceOperation`, and downstream ops have not started.
- Op 2180 input is tiled BF16, interleaved L1, logical `[6, 1, 4096]`. Op 2179 consumed BF16 L1 `[1,6,1,2048]`, BFP4 DRAM expert weights, BF16 sparsity, and UINT16 six-entry indices.
- Every one of the 12 active reshape NCRISCs is stopped in `reader_reshape_tiled.cpp:68`, `cb_input.reserve_back(1)`.
- All corresponding BRISCs are attributed to `writer_reshape_tiled`, but PCs `0x136a8/0x136dc` are outside the provided ELF symbol ranges. Therefore the exact writer wait is inferred, not observed.
- `cq_dispatch` is waiting for worker completion and `cq_prefetch` is backpressured. Other devices are idle/upstream-waiting; these are downstream effects.
- Binary-integrity failures refer to different cores and stale slice-kernel images, not the 12 current reshape workers. “Was halted by triage but is no longer halted” entries are triage perturbation artifacts, not original failure evidence.

## Source evidence and downstream effects

The model L1 path performs sparse routed-down followed immediately by `ttnn.reshape(routed, (top_k, 1, hidden_size))` (`optimized_decoder.py:291-304`). The runner executes and synchronizes warmup prefill before the measured prefill (`tools/run_real_layer_gate.py:353-364`), while decode trace setup begins only afterward (`:371+`). Thus the live stop is the second execution of the same tail-chunk reshape shape.

The tiled reshape factory gives `c0`, `c1`, and `c2` one page each (`reshape_tiled_program_factory.cpp:301-314,326-358`) and assigns the same start/end page interval to reader and writer (`:391-409`). The reader's observed wait means it already filled `c1`; progress requires the writer to wait/pop that tile. If the writer is stuck on full `c2`, `c1` can never drain, `c0` follows, worker completion never arrives, and dispatch/prefetch backpressure follows. This is one causal chain, not several independent hangs.

## Proposed fix

First test and, if confirmed, fix the legacy tiled reshape writer so the private `c2` scratch CB is balanced on every invocation. The minimal legacy pattern is to self-consume the reserved page at exit (`push_back(1); wait_front(1); pop_front(1)`), mirroring the existing slice scratch-CB pattern. A cleaner architectural change is raw/private scratch storage without CB credit semantics, as the Metal-2 reshape does. Preserve the existing `c1` final pop.

Do **not** change model precision, disable L1 MoE, or retain another mapping tensor as the primary fix. Those may mask the trigger; current reshape source already pins the mapping tensor in `WorkloadDescriptor` across cache hits.

## Focused verify/refute experiments

1. **Exact two-call reshape reproducer (highest value):** create tiled BF16 interleaved-L1 input with logical `[1,6,1,4096]`, reshape to `[6,1,4096]`, synchronize, then repeat with the same program-cache key. Capture writer entry/before-and-after `c2.reserve_back` and CB `c0/c1/c2` pointers/credits. Second-call stop before the post-reserve marker with `c2` full verifies rank 1; two clean calls refute it.
2. **Balance only `c2`:** temporarily add the self `wait/pop` after the final push (or use private scratch), then run the exact reproducer and the original `cumulative_bfp8_cache`, warmup-1, seq-33 command. Require repeated passes, not one pass. If the hang remains with balanced `c2`, revert this hypothesis.
3. **Cache-hit discriminator:** run the exact pair once with normal cache reuse and once forcing a fresh reshape program between calls. Normal-hit-only failure supports a persistent CB/cache-state defect. Log program-cache hit/miss rather than inferring it from timing.
4. **Runtime-binding parity:** if rank 1 is refuted, enable descriptor fast-path parity checking or log cached versus rebuilt reader/writer args on all 12 cores: input, mapping, output addresses and identical start/end pages. Also confirm the writer GO/entry marker. Any mismatch verifies rank 2.
5. **Allocation trigger:** replay the exact reshape pair with and without the cache BF16-to-BFP8 typecast/deallocate sequence, recording input/output/mapping and CB L1 ranges. A failure following an address/range rather than cache reuse promotes rank 3.
6. **Sparse refutation:** synchronize and checksum/materialize op 2179 output immediately before reshape, then feed it to the two-call reshape reproducer. Correct, available sparse output followed by the same second-call CB stop excludes sparse compute/semaphores.

All new hang experiments should use an operation timeout plus watcher/LLK/CB-state capture so the writer wait becomes directly attributable.

## Uncertainty

The primary mechanism fits both the source imbalance and the exact all-core wait topology, but the writer PC was not symbolized and current evidence does not directly show `c2` credits. A previous `cumulative_dense_bfp8` run with L1 MoE passed once, so deterministic reproduction is required before editing. The BFP8 cache is best treated as an allocation/cache-reuse exposure condition, not yet as the faulty kernel.
