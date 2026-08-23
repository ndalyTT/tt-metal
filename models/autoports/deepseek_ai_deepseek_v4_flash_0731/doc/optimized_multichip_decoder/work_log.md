# Optimized multichip decoder work log

## 2026-08-23: stage start and baseline audit

- Target: `deepseek-ai/DeepSeek-V4-Flash-0731`, decoder-only optimization on
  the four-p300c `MeshShape(4, 1)` path.
- Input checkpoint: `fcf0e37640` (`Record multichip decoder stage checkpoint`).
- Required skills read: `$optimize`, `$tt-device-usage`, `$autofix`, and
  `$stage-review`; section 4 of `tech_reports/LLMs/llms.md` was also read.
- Worktree at entry contained only unrelated/untracked `.agents/`, two prior
  Tracy capture directories, and four repo-local analysis tools.  They are not
  owned by this stage and will not be included in the checkpoint commit.
- The operation-topology audit was written to `README.md` before candidate code
  changes.  Its starting profiler is the final-selected multichip layer-4 S=33
  report from the completed input stage: 3.142602 ms summed device decode,
  3.225572 ms warmed traced host decode, 44.756 us / 1.42% CCL, and 42.95%
  data/layout/cache device time.

### Device health and infrastructure recovery

Initial health:

```bash
timeout 60 tt-smi -ls --local
PYTHONPATH=build_Release python_env/bin/python - <<'PY'
import ttnn
mesh = ttnn.open_mesh_device(ttnn.MeshShape(4, 1), trace_region_size=0)
ttnn.close_mesh_device(mesh)
print("MESH_SMOKE_OK")
PY
```

Both passed and all four p300c devices were visible.  The first fresh baseline
then failed before model construction at fabric firmware initialization:

```bash
env -u TT_MESH_GRAPH_DESC_PATH -u DSV4_MULTICHIP_TOPOLOGY_EXPERIMENT \
  PYTHONPATH=build_Release \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  TT_METAL_DISABLE_FABRIC_TWO_ERISC=1 \
  timeout 600 python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --permute-pages \
  --trace-region-size 268435456 --prefill-warmup-replays 2 \
  --decode-trace-replays 100 --advancing-decode-steps 2 --minimum-pcc 0.995 \
  --artifact-json doc/optimized_multichip_decoder/baseline/layer4_seq33.json
```

Evidence: `baseline/layer4_seq33.log`.  Device 0 active Ethernet cores
29-25/28-25/24-25/22-25 had frozen heartbeats and firmware init timed out;
teardown then timed out returning an active Ethernet core.

`$tt-device-usage` recovery was serialized:

```text
timeout 60 tt-smi -ls --local  -> 4/4 visible
timeout 180 tt-smi -r           -> exit 0, reset devices [0,1,2,3]
timeout 60 tt-smi -ls --local  -> 4/4 visible
4x1 mesh open/close smoke       -> MESH_SMOKE_OK
```

The exact baseline retry failed at the same pre-model fabric-init point.
Evidence: `baseline/layer4_seq33_retry.log`.  Because reset plus mesh smoke did
not recover the proven single-ERISC/8-KiB fabric path, hardware optimization is
paused and a fresh `$autotriage` subagent was started under `$autofix`.  Its
report target is `AUTOTRIAGE.md`.  Neither failure is a latency or correctness
candidate result.

## Candidate ledger

| Candidate | Contract varied | Correctness | Warmed prefill | Traced decode | Decision / evidence |
| --- | --- | --- | ---: | ---: | --- |
| completed-stage baseline | none; selected `grouped_o_a_split_shared_dram` | accepted layers 0/2/3/4 all pass >=0.995 | 19.206 / 11.442 / 58.240 / 23.312 ms | 2.150 / 3.174 / 2.475 / 3.226 ms | input baseline from `../multichip_decoder/final_selected_*`; initial fresh reproduction was blocked before model code and later passed under the verified first-opener lifecycle rule |

## AutoFix report

### Starting evidence

- Current failing logs: `baseline/layer4_seq33.log` and
  `baseline/layer4_seq33_retry.log`.
- Historical report: `../multichip_decoder/AUTOTRIAGE.md`; it describes the
  older dual-ERISC barrier failure, while this run fails the previously passing
  single-ERISC path and therefore requires a fresh report.

### Hypothesis experiments

Fresh diagnosis is in `AUTOTRIAGE.md`.  It localizes the current failure before
fabric-router firmware: device-0 active Ethernet application ERISC0 consumes
the correct `0x3330` release but does not deassert ERISC1 or publish
`RUN_MSG_DONE`; all four ring cores remain at reset word `0x47000`.  The older
dual-router local-handshake failure is downstream of this stop site and is not
the current failure.

1. **Warm-reset / exact-fabric discriminator (verified recovery, insufficient
   for the layer gate).**  After the second failed layer attempt, list/reset/list
   again showed 4/4 p300c devices.  The exact fabric-only production geometry
   then passed:

   ```bash
   env -u TT_MESH_GRAPH_DESC_PATH -u TT_METAL_DISABLE_MULTI_AERISC \
     TT_METAL_DISABLE_FABRIC_TWO_ERISC=1 \
     TRACE_REGION_SIZE=268435456 ROUTER_PAYLOAD_BYTES=8192 \
     PYTHONPATH=build_Release timeout 120 python_env/bin/python \
     ../multichip_decoder/triage/canonical_quietbox_fabric_smoke.py
   ```

   Evidence: `triage/recovery_after_retry_{pre_list,reset1,post_reset1_list}.log`
   and `triage/recovery_fabric_smoke_after_reset1.log`.  Fabric initialized on
   all four devices and every rank returned exact BF16 value 4.0.  However, an
   immediate real layer retry spent 17.876 s materializing the checkpoint and
   then reproduced the same four-core `0x47000` startup failure.  Evidence:
   `baseline/layer4_seq33_recovered.log`.  This refutes the model topology,
   router payload, and a persistently broken link as sufficient causes, but it
   also proves that an immediate post-reset smoke is not enough to certify the
   longer pre-open layer process.

2. **Host single-runtime-ERISC selector (rejected after adapted retry).**  A
   source audit found that the fallback branch used `RiscType::ERISC1`, which
   aliases the TRISC0 selector, while Blackhole physical ERISC1 occupies the
   NCRISC reset bit.  One isolated patch changed that selector to `NCRISC`,
   rebuilt and installed `libtt_metal.so`, and ran the exact fabric smoke with
   both `TT_METAL_DISABLE_MULTI_AERISC=1` and the existing fabric-only override.
   This was not rejected at the first API error: register evidence changed from
   `0x47000` to `0x80007000`, proving both application RISC reset bits cleared,
   but all four cores still timed out in `RUN_MSG_INIT`.  Evidence:
   `autofix_selector/global_single_erisc_fabric_smoke.log`.  The selector patch
   therefore did not repair the launch contract; it was reverted and the
   original library rebuilt/installed.  No runtime source change remains.

3. **Pre-open process-state discriminator (verified).**  The exact A/B controls
   the 18-second checkpoint materialization, Torch allocator/thread state,
   import order, environment timing, and JIT cache:

   - warm reset -> inventory only -> unchanged real layer-4 gate directly:
     17.662 seconds materialization, fabric initialized on four devices, full
     gate passed (`baseline/layer4_seq33_direct_after_reset.{log,json}`);
   - warm reset -> exact 8-KiB/256-MiB fabric smoke open/close -> unchanged
     gate: smoke passes, the gate materializes for 17.876 seconds, then the
     same four device-0 active-ETH cores stop at `0x47000` before fabric init
     (`triage/recovery_fabric_smoke_after_reset1.log` and
     `baseline/layer4_seq33_recovered.log`).

   Mesh close returns application firmware to base heartbeat, asserts reset,
   and disables routing; the next open clears launch rings, enables routing,
   and relaunches.  Clean teardown heartbeat is therefore weaker than a
   reset-clean relaunch state.  The operational rule for every subsequent
   measurement was: after any mesh close, run a serialized warm reset and
   inventory only, then make the real gate the first `MeshDevice` opener.
   This recovered every optimization run.  No decoder or runtime fix was
   justified, and the isolated selector patch was fully reverted.

## Optimization candidate evidence

The complete rectangular ledger is `candidate_summary.csv`; every successful
row uses real layer-4 checkpoint weights on the four-device target mesh,
strict fallback, reverse page tables, advancing decode, rank equality, and
100 traced replays unless its log says otherwise.

### Repeated-input and packed projection family

- CSA Q-B and index-Q consume the same normalized 1024-wide activation.
  `DSV4_MULTICHIP_QR_PROJECTION=packed` constructs rank-specific
  `[local Q-B | replicated index-Q]` weights and slices both device outputs.
  It removes a material matmul/read but measures 23.152198/3.229443 ms versus
  fresh baseline 23.501523/3.226422 ms.  Combined with BF16 router it is
  23.052834/3.228636 ms.  The material-op removal was implemented and retried,
  not dismissed at an API boundary; separate QR remains faster in decode.
- `DSV4_MULTICHIP_MOE_PROJECTION=separate` runs real sparse routed gate/up and
  real shared gate/up separately while preserving selected top-6 experts.  It
  passes bit-identically at 23.644931/3.306665 ms.  Packed MoE is about 2.5%
  faster in decode and remains final.  Dense all-expert execution was never
  introduced.

### Residual layout, collective placement, and fused CCL+matmul family

- The first `fractured` residual attempt failed an invalid local-width reshape.
  The candidate was adapted so attention MMRS returns a width shard, the mHC
  post update is performed locally, the shard is carried through both residual
  updates, MoE returns reduce-scatter output, and gathers occur only at each
  next global-mHC consumer.  The API retry then exposed a host output-composer
  replicated assumption; after adapting that, the final fair family is
  deterministic and PCC-clean at 23.114687/3.228765 ms.  It is rejected because
  whole-layer decode loses and it would require distinct prefill/decode public
  contracts.  It was never measured with an immediate restore to the old
  contract.
- Exact Blackhole O-B `matmul_reduce_scatter_async` uses an 8x6 legal worker
  grid, caller-owned intermediate/output buffers, three global semaphores, a
  barrier, and the current required gather.  One link passes at
  23.679325/3.257121 ms.  Adapting the link count and retrying two links passes
  at 23.957855/3.265522 ms.  Fused MMRS loses under the replicated consumer;
  the no-immediate-restore fractured result above closes the lower-movement
  alternative.
- Final placement remains O-B matmul followed by TTNN composite async
  all-reduce.  The inter-layer boundary is replicated, so there is no
  gather/reshard/all-reduce between decoder layers.

### CCL dtype, persistence, and payload family

- `DSV4_MULTICHIP_CCL_DTYPE=bfp8` casts each attention/MoE partial, runs the
  Ring all-reduce, and restores BF16.  It passes at 23.294368/3.239271 ms and
  PCC 0.998506682/0.999286971.  `tt-perf-report` advice reported 1,088 routing
  pages for the 8-KiB payload; an adapted 4,352-byte payload retry reduces the
  page allocation but is 23.468383/3.240181 ms.  Conversion cost dominates.
- `DSV4_MULTICHIP_CCL_MODE=persistent` owns exact-shape L1 input/output and
  intermediate buffers plus global semaphores, and calls the explicit async
  overload for decode.  It passes at 23.681685/3.237382 ms and increases build
  time to 21.17 seconds from 17.50 seconds.  Keep the cached composite API.
- The final BF16 public `ttnn.all_reduce` lowers to asynchronous reduce-scatter
  plus all-gather.  Final profiles have four CCL rows total: exactly two
  collectives for attention and the combined sparse+shared MoE partial.

### Precision, sharding, and matmul geometry family

- Router weight controls are real learned-router weights.  BF16 is
  bit-identical at 22.938556/3.223920 ms and is promoted.  BFP8 passes at
  23.483322/3.222795 ms but gives back the BF16 prefill gain, so it is rejected.
  Top-6 expert IDs remain equal on all ranks and final learned-router layer
  PCC is preserved.
- Shared-expert DRAM-sharded down projection: 4 input cores/block 4 passes at
  23.449200/3.223405 ms and is promoted; adapted 2-core/block-8 is neutral at
  23.531199/3.225879 ms.  This geometry is decode-only because the prefill path
  retains interleaved weights.
- O-B activation/DRAM controls: 8-core/block-8 is neutral at 3.225028 ms;
  32-core/block-2 loses at 3.232194 ms; retain 16 input cores.  Grouped O-A
  block-8 loses at 3.234853 ms; retain block 16.
- Routed sparse controls preserve selected six-of-256 execution.  Gate grid
  eight cores loses at 3.282816 ms.  Down grid 64 cores is neutral at
  3.224634 ms, and the final combined BF16-router/shared-c4/down64 retry is
  3.221768 ms versus 3.219807 ms without down64.  Retain gate 8x2 and down 8x4.
- Inherited optimized-decoder evidence closes generic profiler advice for
  broad L1 carries and mHC/router math: broad carries, mHC norm L1
  (3.1518 ms), and FFN/router L1 lose against 2.6474 ms; Sinkhorn 10 fails PCC
  and 11 is the batch-one floor.  This pass additionally tried BF16/BFP8
  router, BF16/BFP8 CCL, L1 persistent buffers, DRAM activation shard counts,
  and every material decode matmul geometry above.  No advice is deferred.

## Final selection and gates

Promoted defaults are learned-router BF16 and shared-down four-core/block-4.
All experiment variables were unset for final-default runs.  Same-source paired
control, including a separate reset for each member:

```bash
# Old-default control on final source
DSV4_MULTICHIP_ROUTER_DTYPE=fp32 \
DSV4_SHARED_DOWN_INPUT_CORES=8 DSV4_SHARED_DOWN_BLOCK=2 \
  python_env/bin/python .../run_multichip_decoder_gate.py \
  --checkpoint "$CHECKPOINT" --layer 4 --seq-len 33 --max-context 256 \
  --permute-pages --trace-region-size 268435456 \
  --prefill-warmup-replays 2 --decode-trace-replays 100 \
  --advancing-decode-steps 2 --minimum-pcc 0.995

# Final default: the same command with those three variables unset.
```

Old defaults are 23.014008/3.227866 ms; final defaults are
23.107133/3.221315 ms.  Both pass PCC and all runtime audits.  The paired 0.40%
prefill delta is below the observed 22.939--23.816 ms warm-host spread and is
not represented as a win; decode improves 0.20%.  The final operation profile
improves per-rank summed device prefill/decode by 0.99%/1.00%.

Final no-selector layer gates:

| Layer | Kind | S | Warm prefill ms | Trace decode ms | Prefill / decode PCC |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | sliding + hash | 33 | 20.151434 | 2.140435 | 0.995942434 / 0.996004698 |
| 2 | CSA + hash | 5 | 11.287305 | 3.172628 | 0.999171039 / 0.998348568 |
| 3 | HCA + learned | 129 | 56.954643 | 2.472393 | 0.997736818 / 0.998691777 |
| 4 | CSA + learned | 33 | 23.815743 | 3.221923 | 0.998510129 / 0.999299822 |

All are deterministic for 100 trace replays, advance twice to distinct cache
slots, produce identical finite outputs on all four ranks, and complete the
production graph with strict fallback.  The final artifact's command array is
the exact invocation; representative shell form is:

```bash
env PYTHONPATH=build_Release \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  TT_METAL_DISABLE_FABRIC_TWO_ERISC=1 \
  timeout 600 python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --permute-pages \
  --trace-region-size 268435456 --prefill-warmup-replays 2 \
  --decode-trace-replays 100 --advancing-decode-steps 2 --minimum-pcc 0.995
```

## Stress, context, and runtime audits

- Final S=8192/max-context=1,048,576 layer-4 gate:
  3.849-second prefill, 7.477-ms decode, PCC
  0.997754938/0.998861489, positions 8193/8194, rank equality, strict
  fallback, and 1.419 GiB/rank after build
  (`stress/layer4_seq8192_context1m.{json,log}`).
- Final populated-cache position-1,048,575 layer-4 oracle: 1,524,154,368
  bytes/rank, independent attention PCC 0.999785988, reverse page tables,
  three deterministic replays, wrap/overwrite, adjacent distinct slot, and
  all-rank cache-write equality (`stress/full_context_layer4_1m.{json,log}`).
- Non-aligned public lengths are covered by S=5/33/129 and positions
  8193/8194/1,048,575.  Padding, masking, and slicing stay internal.
- KV BFP8_B dtype/layout, replicated residual, per-device cache memory, and
  supported prefill/decode context are unchanged.  The physical full-context
  result proves the existing maximum, so `doc/context_contract.json` is not
  modified.
- Watcher command adds `TT_METAL_WATCHER=10` and
  `TT_METAL_WATCHER_DISABLE_ETH=1` to the final gate with two trace replays.
  `watcher/final_layer4_seq33/` records clean PCC/advance/trace/close; a grep
  for assert/stall/error/fatal/hang/deadlock/timeout is empty.  ETH checks are
  disabled only for the isolated active-ETH lifecycle defect above.

## Final tt-perf-report

Capture command:

```bash
env PYTHONPATH=build_Release \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  TT_METAL_DISABLE_FABRIC_TWO_ERISC=1 \
  timeout 600 python_env/bin/python -m tracy -r --op-support-count=5000 \
  -o models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_multichip_decoder/tracy/final_layer4_seq33/capture \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --permute-pages \
  --trace-region-size 268435456 --minimum-pcc 0.995 \
  --prefill-warmup-replays 1 --decode-trace-replays 1 --skip-reference \
  --flush-device-profiler --artifact-json \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_multichip_decoder/tracy/final_layer4_seq33/runner_metrics.json
```

The raw operation CSV was compressed and split into repository-size-safe
`ops.csv.xz.part-*` files; reconstruct it with
`cat ops.csv.xz.part-* > ops.csv.xz`.  The oversized per-device prefill CSV/text
are retained as `.csv.xz`/`.txt.xz`; signposts and the remaining merged and
per-device report commands/outputs are adjacent.  There are 5,112 prefill rows
(1,278/rank) and 2,016 decode rows (504/rank), four detected devices, and no
dropped/missing-device marker.  Per-rank summed device prefill is 12,915.829 us
versus 13,045.013 us before; decode is 3,111.184 us versus 3,142.602 us.
Final CCL is 69.034 us/0.535% in prefill and 47.054 us/1.512% in decode.
`provenance.json` has source/checkpoint/artifact hashes and tool/runtime data.
The profiler's 8.4-GiB transient `capture/` tree contained duplicate raw logs;
after the compact ops CSV, all merged/per-device reports, signposts, runner
JSON, console log, and hashes were verified, that exact generated directory
was moved to the desktop trash.  It is recoverable there or reproducible with
the command above and is intentionally excluded from the stage checkpoint.

## Offline validation and final status

```bash
python_env/bin/python -m py_compile \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tt/multichip_decoder.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tt/optimized_decoder.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py
PYTHONPATH=build_Release python_env/bin/pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_multichip_decoder.py
git diff --check -- models/autoports/deepseek_ai_deepseek_v4_flash_0731
```

The targeted suite passes 20 tests.  The nanobind leak messages are existing
TTNN import-shutdown warnings, not test failures.  Independent stage review
ran in a fresh xhigh read-only context and returned `clean-pass` with no
required work or hard-check gap.  Its report is `STAGE_REVIEW.md`; it accepts
only the documented pre-decoder ETH lifecycle limitation and the honestly
reported modest decode win.  Stage-owned commit SHAs are recorded below.

## Commit record

No remote push is authorized or performed.

- Implementation, evidence, and clean review:
  `9550d0cdd56fc432f8d3b2a3fae9f86ca746ef70`
- A follow-up documentation commit records that immutable SHA and final
  provenance packaging.  Its own SHA cannot be self-recorded inside its tree;
  it is reported with the implementation SHA in the final handoff.
