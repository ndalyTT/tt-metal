# Multichip decoder work log

## 2026-08-22: stage start and hardware inventory

- Scope: `tt/multichip_decoder.py`, its model-local tests, this evidence directory,
  and `doc/context_contract.json`. Full-model and vLLM work are excluded.
- Baseline: optimized-decoder checkpoint `bbb5d3812c9633ac31e7c6c95ccfa30bde3e1691`
  (`OptimizedDecoder`, BFP4/LoFi dense and active-expert weights, BFP8 paged
  caches, traced decode).
- `timeout 60 tt-smi -ls --local` listed four Blackhole p300c ASICs: UMD IDs
  0--3. Hardware commands are serialized; watcher and profiler runs will be
  separate.
- Initial topology candidate was flattened TP=4 on a ring over the physical
  2x2 mesh. It was not frozen because the source-built `p150_x4` descriptor
  requests four Ethernet channels per edge while this QuietBox exposes two.

### Recoverable fabric-initialization failures

Three bounded mesh smokes failed before model code ran:

1. `p150_x4_mesh_graph_descriptor.textproto`, `FABRIC_1D_RING`, physical
   `MeshShape(2, 2)`: control-plane fatal, `Expected 4 eth links ...`, while
   every physical edge reported two channels.
2. The same descriptor with `FABRIC_2D`: identical four-versus-two-link fatal.
3. `p300_x2_mesh_graph_descriptor.textproto` (the correct two-link 2x2
   descriptor) with both native `FABRIC_2D`/`MeshShape(2, 2)` and a final
   `FABRIC_1D_RING`/`MeshShape(4, 1)` retry: fabric firmware initialized, then
   device 0 timed out at `LOCAL_HANDSHAKE_COMPLETE`; four router cores remained
   at `REMOTE_HANDSHAKE_COMPLETE`, with the runtime reporting that the master
   expected four routers.

After every failed multidevice attempt, the serialized bounded recovery was:

```text
timeout 60 tt-smi -ls --local
timeout 180 tt-smi -r
timeout 60 tt-smi -ls --local
```

Every recovery completed and the final list showed all four p300c ASICs. No
model, watcher, or profiler job was started while fabric health was unresolved.
Because the same setup-class failure recurred three times, `$autofix` was
entered and an xhigh `$autotriage` pass was requested before further hardware
trials or implementation edits.

## 2026-08-22: AutoTriage and first AutoFix hypothesis

`AUTOTRIAGE.md` localized the p300 failure to the four-router local NoC
notification barrier.  All four device-0 routers had completed their remote
Ethernet handshake, but the master had not observed/released the expected three
subordinate notifications.  The timeout omitted the decisive local sync-word
value, so source alone cannot distinguish a lost, stalled, or duplicate atomic.

The first isolated hypothesis is configuration drift from the maintained
QuietBox collective test.  Evidence: the failed manual calls used the bare
strict defaults, while that test uses `RELAXED_INIT`, dual ERISC, disabled
fabric Tensix/UDM, the default manager, a 14 KiB router payload, and
`l1_small_size=2048`.  Prediction: with descriptor auto-selection and logical
`MeshShape(4,1)`, the canonical configuration will open the full mesh and a
tiny exact collective will complete.  An xhigh AutoFix experiment owns one
bounded serialized A/B; no decoder or firmware change is accepted from this
hypothesis without that result.

Result: **refuted**.  Auto-discovery found the expected four-node degree-2
physical mesh and firmware reported fabric initialization on four devices, but
device 0 again timed out with master channel 2 and subordinates 4/8/9 all at
`REMOTE_HANDSHAKE_COMPLETE`.  No collective launched.  Teardown then detected
a stalled ERISC heartbeat, so the required list/reset/list recovery was run and
left all four ASICs visible.  Exact command, stdout/stderr, environment, and
recovery logs are under
`triage/canonical_quietbox_fabric_smoke_20260822.{md,log}`.

The second isolated hypothesis is topology-specific: the maintained QuietBox
gate also supports `FABRIC_2D_TORUS_XY`, whose router selection and local
notification fanout differ from the failed `FABRIC_1D_RING`.  Prediction: the
same relaxed 14 KiB/dual-ERISC configuration with a logical 4x1 mesh will open
and complete a tiny exact collective under the 2D torus setting.  A fresh xhigh
AutoFix experiment owns that single bounded hardware trial.

Result: **refuted**.  The bounded `FABRIC_2D_TORUS_XY` smoke used every
pre-registered canonical setting and auto-discovery, but device 0 stopped at
the identical local barrier.  Contrary to the router-selection prediction,
the observed router set was again master channel 2 with subordinate channels
4/8/9, and all four remained at `REMOTE_HANDSHAKE_COMPLETE`.  Mesh open never
returned, so topology resolution and the exact BF16 all-reduce did not run.
Teardown again reported a stalled device-0 Ethernet-core heartbeat; serialized
list/reset/list recovery exited successfully and left all four p300c ASICs
visible.  Exact command, stdout/stderr, reproducer, and recovery evidence are
under `triage/torus_xy_quietbox_fabric_smoke_20260822.{md,log}`.  No firmware or
model source was changed.  The next meaningful discriminator remains the
master and subordinate `edm_local_sync_address` values from `AUTOTRIAGE.md`.

## 2026-08-22: target strategy frozen before implementation

The pre-code strategy is recorded in `README.md`: four-way head/group and MoE
intermediate tensor parallelism on a 4x1 two-link ring, replicated layer
boundaries/router/single-KV-head cache, one attention all-reduce and one
combined routed-plus-shared MoE all-reduce.  Per-rank shapes, cache sizes,
precision, page-table contracts, and rejected EP/sequence/residual/cache
alternatives are calculated there.  The official backbone's ideal four-way TT
BFP4_B weight bound is 41.306 GB per ASIC before cache/runtime allocations,
above the physical 32 GB limit; the layer contract remains the official
256-expert model and no inaccurate BFP2 fallback is permitted.

## 2026-08-23: rank-local implementation remediation

The first fabric-disabled four-device tensor probe found that TTNN mesh tensors
expose rank-local shape: sharded Q-B produced width 8192, while the initial code
attempted the global `[1,1,64,512]` reshape.  The failed control is
`triage/fabric_disabled_tp_probe_20260822.json`.  The decoder now forms
`[1,1,S,16,512]` Q, two local output groups, 2048 local O-rank channels, and
512 local expert channels.  A static regression test locks those shapes.

The final MoE load layout packs `[gate_rank,up_rank]` for each contiguous rank
block before sharding.  Each rank therefore receives a 1024-wide packed
gate/up projection and slices it into two 512-wide activations; routed and
shared experts each retain the optimized baseline's single gate/up matmul.
`triage/fabric_disabled_tp_probe_packed_after_reset_20260822.json` passes with
four local Q tensors `[1,16,1,512]`, attention TP algebra PCC 0.984434023, and
packed active-expert TP algebra PCC 0.980462863.  Its reductions are explicitly
host-composed and provide no CCL or latency evidence.

The first real-weight CSA/hash diagnostic then failed before reduction:

```text
fullest-device chunk window [608, 608+32) exceeds T=544
(base=512, per-rank stride Sq=32)
```

`indexer_score_dsa` interprets an omitted sequence-axis list as a whole-mesh
sequence ring.  That is wrong for replicated indexer Q/K on TP axis 0.  An
independent AutoFix source check confirmed that `seq_shard_axes=[1]` names the
fixed mesh's extent-one axis, makes every device causal rank zero, and retains
the single-chip 32-row guard.  The failed control is
`triage/host_reduced_layer2_seq5_20260823.json`; the exact A/B after the fix is
`triage/host_reduced_layer2_seq5_axis_fix_20260823.json`, which passes at PCC
0.999170554.  A 128-row guard workaround was rejected because it encodes fake
TP sequence offsets and wastes 96 rows.

Host/static validation command:

```bash
./python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_multichip_decoder.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_optimized_decoder.py
```

Result after initial remediation: 20/20 tests passed (12 multichip plus 8 optimized
baseline tests).  `py_compile` and `git diff --check` also pass.

## 2026-08-23: real-checkpoint four-rank diagnostics

Production fabric never opened, so `triage/run_fabric_disabled_layer_diagnostic.py`
was used only to isolate local placement and kernel correctness.  It disables
fabric, replaces `_all_reduce_partial` with host composition, rejects profiler
use, and rewrites artifacts to mark CCL and latency invalid.  The representative
command shape was:

```bash
timeout 900 ./python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/triage/run_fabric_disabled_layer_diagnostic.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --minimum-pcc 0.995 \
  --permute-pages --advancing-decode-steps 2 \
  --diagnostic-untraced-decode \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/triage/host_reduced_decode_layer4_seq33_20260823.json
```

Layer-specific values were `0/33`, `2/5`, `3/129`, and `4/33`.  Every run used
reverse local/compressed page tables and the official checkpoint.  Results:

| layer | prefill PCC | decode PCC | advancing PCCs | per-device DRAM after build |
| ---: | ---: | ---: | --- | ---: |
| 0 | 0.995943056 | 0.996010256 | 0.995893493, 0.996965339 | 945,385,984 B |
| 2 | 0.999170554 | 0.998393589 | 0.999380747, 0.999108752 | 967,463,936 B |
| 3 | 0.997739315 | 0.998697772 | 0.999409825, 0.999142008 | 945,975,808 B |
| 4 | 0.998511698 | 0.999315076 | 0.999234165, 0.999139852 | 959,255,552 B |

All advancing writes used distinct reverse-mapped physical cache rows.  These
results validate the local tensors, paged-cache/page-table/current-position
contracts, non-aligned public lengths, and stacked layer input/output shape in
the absence of CCL.  They do **not** validate production collectives, trace,
latency, or profiler/watcher gates.

## 2026-08-23: initial AutoFix result and hard blocker, later narrowed

The third isolated AutoFix hypothesis, stale or inconsistent build products,
is refuted in `triage/runtime_provenance_audit_20260822.md`.  `build` resolves to
`build_Release`; the process maps `_ttnn`, `libtt_metal`, and UMD from that
tree; editable and build `_ttnn` files are byte-identical; relevant objects are
newer than their clean sources; Ninja reports no pending work; packaged router
sources hash-match the checkout; and the failed torus experiment used freshly
JIT-built current-source active/subordinate router ELFs.

At this point in the loop, configuration drift, topology choice, and stale-build
explanations had been refuted.  The first unresolved contract was the device-0
local NoC router barrier described in `AUTOTRIAGE.md`; the sync word was not yet
present in timeout diagnostics.  The production gate had therefore still been
stopped at mesh open, so no real all-reduce, production prefill/decode PCC,
warmed trace replay, multichip latency/speedup/efficiency, `tt-perf-report`,
watcher-clean model run, or clean stage review could honestly exist.  That
state is superseded by the later 2026-08-23 sync-word capture and single-ERISC
8 KiB layer-gate evidence below; the dual-ERISC root cause remains unresolved.

## 2026-08-23: stage-review remediation for stack cache and MoE CCL count

The first independent `$stage-review` verdict was `more-work-needed`.  In
addition to the production gates already blocked by fabric, it found two
fixable P1 defects:

1. Replicating every logical local/raw-history row would total approximately
   111.081 GB/device across 43 layers at the advertised decode context.
2. `_moe_forward` chunks prefill by 32 tokens, while the reduction was inside
   each chunk's `moe.forward`, causing 256 ring all-reduces at S=8192 instead
   of the documented one.

The cache now keeps the one-to-one compressed and CSA-index banks replicated,
but allocates local/raw histories as bounded page rings.  A non-aligned 128-row
window needs five physical 32-row pages; CSA's eight-row history needs two.
Writes use TTNN's device-side `cache_position_modulo`, while the inherited
full logical page table and row LUT preserve gather semantics.  Identity and
reverse periodic page permutations are supported, and non-periodic logical
permutations fail explicitly.  At 1,048,576 tokens the exact BFP8 payload plus
device page-table/row-LUT allocation is:

```text
2 sliding *   4,412,416 B
21 CSA    * 189,336,992 B
20 HCA    *  13,402,112 B
total       4,252,943,904 B/device/batch lane = 3.96086 GiB
```

An independent no-hardware audit exhaustively simulated aligned and
non-aligned contexts, live windows, prefill tails, advancing decode, and
identity/reverse cycles without a collision.  The first hardware diagnostic
then exposed an incorrect calculated CSA packed-history width (2304 versus the
real 2560); the second exposed stock paged-update validation without bounded
mode.  Each hypothesis was fixed in isolation.  After serialized reset, the
third layer-4 real-checkpoint run passed reverse-page prefill/decode and two
advancing writes:

```text
artifact: triage/host_reduced_decode_layer4_seq33_cyclic_cache_20260823.json
prefill PCC: 0.9985116979816215
decode PCC: 0.9993149932362577
positions 34/35: 0.99923242354399 / 0.9991358867539555
distinct physical cache slots: true
```

This is still fabric-disabled, host-composed, and untraced diagnostic evidence.
It does not close a production gate.  The final serialized reset and inventory
again listed all four p300c devices.

The remaining five-page ring kinds were also rerun at S=129/max-context 256:
layer 0 sliding/hash passed at prefill/decode PCC 0.995889860/0.996202485,
and layer 3 HCA/learned passed at 0.997739315/0.998696544.  Their two advancing
positions passed and wrote distinct reverse-mapped rows.  Artifacts are
`triage/host_reduced_decode_layer0_seq129_cyclic_cache_20260823.json` and
`triage/host_reduced_decode_layer3_seq129_cyclic_cache_20260823.json`.  Each
run was separated and followed by serialized reset/list recovery.

MoE now returns rank-local routed-plus-shared partials from every 32-token
chunk.  `MultichipDecoder._moe_forward` concatenates those partials through the
inherited chunk loop and calls `_all_reduce_partial` exactly once.  A behavioral
monkeypatch test verifies one reduction invocation independent of chunk count.
The multichip constructor is also locked to the evidence-backed `optimized`
profile so its BFP8 capacity proof and BFP4/LoFi baseline cannot drift through
an environment-selected experimental policy.

The same final diagnostic also validated adapted per-rank DRAM-sharded decode
weights for Q-B `[1024,8192]` and O-B `[2048,4096]`.  Grouped O-A's two local
groups and shared gate/up's 1024 output columns cannot legally reuse the
baseline's 64-bank programs; those variants remain interleaved and explicitly
unaccepted for performance until fabric permits profiler A/B evidence.

Host validation after these changes:

```bash
./python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_multichip_decoder.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_optimized_decoder.py
```

Result: 21/21 passed (13 multichip and 8 optimized-baseline tests).  At this
point in the timeline, production fabric and the then-unavailable downstream
acceptance gates remained blocked by the same AutoFix-exhausted local router
barrier.

## 2026-08-23: fresh stage re-review

A fresh xhigh `$stage-review` inspected the remediated code, tests, context,
capacity/performance tables, and diagnostic/fabric artifacts without edits or
hardware access.  It found no additional in-scope fixable defect.  At that
point the verdict remained **`more-work-needed`**, not `clean-pass`, because
production fabric still failed before mesh open.  The later single-ERISC/8 KiB
evidence below supersedes the broad fabric-open blocker; still later sections
close the direct-baseline, profiler, and scoped watcher evidence while leaving
fresh clean review and commit/handoff pending.  The verdict and exact remaining
work are recorded in `STAGE_REVIEW.md`.

## 2026-08-23: live sync-word capture and fabric runtime selection

A later AutoFix pass captured the missing router sync-word discriminator without
editing runtime or firmware.  The failing process was the same canonical
QuietBox fabric smoke family: `FABRIC_1D_RING`, `RELAXED_INIT`, Fabric Tensix
disabled, UDM disabled, default manager, 14 KiB router payload, logical 4x1
mesh, and `l1_small_size=2048`, with `TT_MESH_GRAPH_DESC_PATH`,
`TT_METAL_DISABLE_MULTI_AERISC`, and `TT_METAL_DISABLE_FABRIC_TWO_ERISC`
absent.  The 30 s timeout artifact is:

```text
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/triage/live_sync_capture_fabric_smoke_20260823.log
```

The timeout again reported device 0 master channel 2 and subordinate channels
4/8/9 all at `REMOTE_HANDSHAKE_COMPLETE`, expected
`LOCAL_HANDSHAKE_COMPLETE`, `edm_status_address=0x00015c10`, and expected
four routers.  The matching current-source JIT artifact for the observed
master has:

```text
/home/ttuser/.cache/tt-metal-cache/1141417705779835698/kernels/fabric_erisc_router/6598669829886012296/named_ct_arg_map_generated.h
MY_ETH_CHANNEL=2
IS_LOCAL_HANDSHAKE_MASTER=1
LOCAL_HANDSHAKE_MASTER_ETH_CHAN=2
NUM_LOCAL_EDMS=4
EDM_CHANNELS_MASK=788  # 0x314 => channels 2,4,8,9
EDM_LOCAL_SYNC_PTR_ADDR=89088  # 0x00015c00
EDM_STATUS_PTR_ADDR=89104      # 0x00015c10
```

This address assignment matches source: `edm_local_sync_address` is assigned as
`termination_signal_address + field_size`, and `edm_status_address` is the next
16-byte field in `tt_metal/fabric/erisc_datamover_builder.cpp:318-325`; those
addresses are emitted as named compile-time args in
`erisc_datamover_builder.cpp:1223-1227`.  Router creation, master choice,
router count, and channel mask come from `fabric_builder.cpp:118-123` and
`fabric_builder.cpp:273-287`; `compute_mesh_router_builder.cpp:965-969` passes
the same master/count/mask to every router kernel.

Live TTExaLens reads during the timeout were:

```text
read 0x15c00 1 --format hex32 -d 0 -l e0,2
read 0x15c10 1 --format hex32 -d 0 -l e0,2
read 0x15c00 1 --format hex32 -d 0 -l e0,4
read 0x15c10 1 --format hex32 -d 0 -l e0,4
read 0x15c00 1 --format hex32 -d 0 -l e0,8
read 0x15c10 1 --format hex32 -d 0 -l e0,8
read 0x15c00 1 --format hex32 -d 0 -l e0,9
read 0x15c10 1 --format hex32 -d 0 -l e0,9
```

Artifact:
`triage/live_sync_capture_words_20260823.log`.  Every router read
`0x00015c00 == 0x00000000` and `0x00015c10 == 0xa1b1c1d1`.  The zero sync word
rules out the `==3` master poll/cache-visibility hypothesis and the `>3`
duplicate-producer hypothesis for this dual-ERISC/14 KiB run.  The remaining
dual-ERISC uncertainty is narrower: no subordinate notification reached/landed
at the master's sync word before timeout, or all subordinates were stuck before
executing `notify_master_router`.

Routing-plane and ERISC-mode A/Bs then narrowed the usable production runtime:

- One explicit routing plane under dual ERISC opened the mesh but logged
  `Fabric initialized on 0 devices`; the first all-reduce failed with
  `0 ethernet channels available`.  Artifact:
  `triage/single_plane_quietbox_fabric_smoke_20260823.log`.
- Two explicit routing planes under dual ERISC failed in RISC firmware launch
  before fabric initialization.  Artifact:
  `triage/two_plane_quietbox_fabric_smoke_20260823.log`.
- Single-ERISC fabric (`TT_METAL_DISABLE_FABRIC_TWO_ERISC=1`) opened the full
  4x1 mesh and passed an exact four-rank BF16 all-reduce at both the original
  14 KiB payload and a 256 MiB trace reservation:
  `triage/single_erisc_quietbox_fabric_smoke_20260823.log` and
  `triage/single_erisc_trace256m_fabric_smoke_20260823.log`.
- The first 8 KiB/trace-reserved smoke hit a firmware-launch timeout after the
  prior failed state; the retry passed cleanly with `Fabric initialized on 4
  devices`, exact rank outputs `[4.0]`, clean mesh close, and fabric disabled.
  Artifacts:
  `triage/single_erisc_trace256m_payload8k_fabric_smoke_20260823.log` and
  `triage/single_erisc_trace256m_payload8k_fabric_smoke_20260823_retry.log`.

Replay command matching the final 8 KiB smoke artifact:

```bash
PYTHONPATH=build_Release timeout 180 env -u TT_MESH_GRAPH_DESC_PATH \
  -u TT_METAL_DISABLE_MULTI_AERISC \
  TT_METAL_DISABLE_FABRIC_TWO_ERISC=1 ROUTER_PAYLOAD_BYTES=8192 \
  TRACE_REGION_SIZE=268435456 PYTHONUNBUFFERED=1 \
  python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/triage/canonical_quietbox_fabric_smoke.py
```

This is an evidence-backed runtime workaround for model layer gates, not a
firmware root-cause fix for dual ERISC.

## 2026-08-23: production payload-8K layer gates

With the single-ERISC/8 KiB runtime, the production layer gate for layer 4
passed with real TTNN collectives/fabric, trace capture/replay, reverse
local/compressed page tables, two advancing decode positions, and
`throw_exception_on_fallback=true`.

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

Artifacts:

```text
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/production_layer4_seq33_payload8k_20260823.json
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/production_layer4_seq33_payload8k_20260823.log
```

Final evidence:

```text
materialize_seconds: 20.24346492101904
build_seconds: 21.16588641400449
dram_after_build: 968,151,040 B allocated; 32,942,144,512 B free
warmed_prefill_seconds: 0.023995918920263648
decode_trace_capture_seconds: 0.679687502910383
traced_decode_replays: 20
traced_decode_total_seconds: 0.06698154390323907
traced_decode_average_seconds: 0.0033490771951619537
traced_decode_deterministic: true
prefill_pcc: 0.9985101288739199
prefill_max_abs: 0.35791015625
decode_pcc: 0.9993135767102557
decode_max_abs: 0.1641845703125
advancing positions 34/35: 0.9992332765993489 / 0.9992293138391432
distinct_physical_cache_slots: true
runtime_fallback_audit: throw_exception_on_fallback=true, complete_production_graph_completed=true
fabric_runtime: disable_fabric_two_erisc=1, fabric_links_retained=true
```

An intermediate layer-4 single-ERISC production pass with the original 14 KiB
payload is retained as `production_layer4_seq33_20260823.json` and
`production_layer4_seq33_20260823_retry2.log`; it warned that 14 KiB is
suboptimal for 2048-byte CCL pages and captured decode trace in 20.624 s.  The
8 KiB rerun is the final promoted layer-4 artifact and captured decode trace in
0.680 s.

The same payload-8K production gate then passed for the remaining
representative layers.  Each artifact records the same command shape with its
own `--layer`, `--seq-len`, and `--artifact-json` values, real fabric enabled,
trace replay, reverse page tables, distinct advancing cache slots, and
`throw_exception_on_fallback=true`:

| layer | S | prefill PCC | decode PCC | advancing PCCs | warmed prefill | traced decode avg | artifact |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 0 | 33 | 0.9959424339588181 | 0.9960081593293664 | 0.9958913138895292, 0.9969628423852793 | 0.0195861819665879 s | 0.0022360426955856383 s | `production_layer0_seq33_payload8k_20260823.json` |
| 2 | 5 | 0.9991710392446287 | 0.9983887816367044 | 0.9993781512907643, 0.9991085635175785 | 0.011310462024994195 s | 0.003302066697506234 s | `production_layer2_seq5_payload8k_20260823.json` |
| 3 | 129 | 0.9977368176014509 | 0.9986942473726979 | 0.9994071235901876, 0.9991411118574204 | 0.05719018599484116 s | 0.0026039900025352837 s | `production_layer3_seq129_payload8k_20260823.json` |
| 4 | 33 | 0.9985101288739199 | 0.9993135767102557 | 0.9992332765993489, 0.9992293138391432 | 0.023995918920263648 s | 0.0033490771951619537 s | `production_layer4_seq33_payload8k_20260823.json` |

This closes the HF-oracle production layer-gate coverage for the representative
layers.  The follow-up direct-baseline, profiler, and scoped watcher evidence
below closes the non-capacity production evidence gaps that were still open at
this point in the timeline.  A fresh clean stage review and final commit/handoff
remain pending.

## 2026-08-23: direct single-chip `OptimizedDecoder` baseline comparison

The direct baseline sweep compared multichip `direct_output` tensors against
single-chip `OptimizedDecoder` `direct_output` tensors under:

```text
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/direct_baseline/20260823/
```

Each layer has three JSONs: `{layer}_optimized.json`,
`{layer}_multichip.json`, and `{layer}_compare.json`.  The exact runner argv
arrays are embedded in the optimized and multichip JSONs.  The common multichip
argv shape is:

```bash
/home/ttuser/deepseekv4flash/tt-metal/python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer {0,2,3,4} --seq-len {33,5,129,33} --max-context 256 \
  --permute-pages --trace-region-size 268435456 \
  --prefill-warmup-replays 1 --decode-trace-replays 1 \
  --advancing-decode-steps 2 --minimum-pcc 0.995 \
  --direct-output-dir /tmp/deepseek_v4_flash_multichip_direct_20260823 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/direct_baseline/20260823/layer{layer}_seq{seq}_multichip.json
```

The optimized single-chip command uses
`tests/run_optimized_decoder_gate.py` with the same checkpoint/layer/seq,
`--direct-output-dir /tmp/deepseek_v4_flash_multichip_direct_20260823`, and
the matching `layer{layer}_seq{seq}_optimized.json` artifact.

All five direct outputs passed for every representative layer:

| layer | S | compared outputs | PCCs in order: prefill, decode, repeat, adv1, adv2 | max abs in same order |
| ---: | ---: | --- | --- | --- |
| 0 | 33 | 5/5, no missing/extra | 0.999681553, 0.999807034, 0.999807034, 0.999848494, 0.999810878 | 0.242188, 0.121094, 0.121094, 0.119141, 0.121414 |
| 2 | 5 | 5/5, no missing/extra | 0.998880459, 0.998562677, 0.998562677, 0.999349479, 0.998845836 | 0.402344, 0.273438, 0.273438, 0.226562, 0.269043 |
| 3 | 129 | 5/5, no missing/extra | 0.998013313, 0.999273914, 0.999273914, 0.999651566, 0.999434148 | 0.788574, 0.167480, 0.167480, 0.132812, 0.187500 |
| 4 | 33 | 5/5, no missing/extra | 0.998190519, 0.999291672, 0.999291672, 0.999364524, 0.999135245 | 0.468750, 0.156250, 0.156250, 0.175537, 0.200928 |

The direct same-runner timing ratios were:

| layer | S | optimized prefill | multichip prefill | prefill speedup | optimized decode | multichip decode | decode speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 33 | 27.453 ms | 29.386 ms | 0.934x | 2.671 ms | 2.264 ms | 1.180x |
| 2 | 5 | 13.311 ms | 17.186 ms | 0.775x | 3.828 ms | 3.332 ms | 1.149x |
| 3 | 129 | 98.149 ms | 85.828 ms | 1.144x | 3.055 ms | 2.634 ms | 1.160x |
| 4 | 33 | 32.588 ms | 34.131 ms | 0.955x | 3.866 ms | 3.377 ms | 1.145x |

The layer-2 and layer-3 optimized single-chip captures first hit an
active-Ethernet firmware lifecycle failure after prior multidevice use:
`layer2_seq5_optimized.log` and `layer3_seq129_optimized.log` report timeouts
waiting for physical/active Ethernet cores on device 0.  The retry artifacts
`layer2_seq5_optimized_retry.log` and `layer3_seq129_optimized_retry.log`
passed and produced the accepted JSONs.  This lifecycle/reset limitation is
retained and should not be mistaken for a model-output mismatch.

## 2026-08-23: Tracy profiler sweep

Profiler evidence landed for all four representative layers under:

```text
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/tracy/20260823/layer0_seq33/
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/tracy/20260823/layer2_seq5/
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/tracy/20260823/layer3_seq129/
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/tracy/20260823/layer4_seq33/
```

Each directory contains `runner_metrics.json`, `provenance.json`,
`ops.csv.xz`, `signposts.txt`, and merged plus per-device
`prefill_perf_report`/`decode_perf_report` text and CSV outputs.  The exact
runner command in each `runner_metrics.json` is:

```bash
/home/ttuser/deepseekv4flash/tt-metal/python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer {0,2,3,4} --seq-len {33,5,129,33} --max-context 256 \
  --trace-region-size 268435456 --minimum-pcc 0.995 \
  --permute-pages --prefill-warmup-replays 1 \
  --decode-trace-replays 1 --skip-reference --flush-device-profiler \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/tracy/20260823/layer{layer}_seq{seq}/runner_metrics.json
```

`provenance.json` records git head `089f8661affe54fcd2e75f9fcf570f8dc6a0bb99`,
ttnn `0.75.0rc10.dev733`, `tt-perf-report` 1.2.8, source hashes, the raw
`ops_perf_results_*.csv` source path, and the exact post-processing commands.
The report commands use `PERF_PREFILL`/`PERF_PREFILL_END` and
`PERF_DECODE`/`PERF_DECODE_END` signpost windows with `--active-experts 6`,
`--no-host-ops`, `--no-summary`, and both merged and `--no-merge-devices`
variants.

Summary from the merged reports:

| layer | S | runner prefill / decode | prefill report | decode report | CCL rows / percent |
| ---: | ---: | --- | --- | --- | --- |
| 0 | 33 | 26.994 ms / 2.550 ms | 1086 ops, 10,701 us, 67 GB/s, 13.1% DRAM | 339 ops, 2,204 us, 24 GB/s, 4.7% DRAM | 4 / 0.49%; 4 / 1.94% |
| 2 | 5 | 17.089 ms / 3.699 ms | 577 ops, 3,896 us, 39 GB/s, 7.6% DRAM | 489 ops, 3,210 us, 20 GB/s, 3.9% DRAM | 4 / 2.09%; 4 / 1.39% |
| 3 | 129 | 74.665 ms / 2.978 ms | 3401 ops, 36,861 us, 74 GB/s, 14.4% DRAM | 414 ops, 2,564 us, 21 GB/s, 4.2% DRAM | 4 / 0.22%; 4 / 1.60% |
| 4 | 33 | 38.877 ms / 3.761 ms | 1278 ops, 13,038 us, 59 GB/s, 11.5% DRAM | 492 ops, 3,261 us, 20 GB/s, 3.8% DRAM | 4 / 0.34%; 4 / 1.35% |

Audit facts: every merged prefill/decode report contains exactly four CCL rows
for the layer region, matching two all-reduces lowered to reduce-scatter plus
all-gather.  There is no recurrence of the earlier per-32-token MoE all-reduce
bug.  The dominant costs are layout/eltwise in short prefill and
sparse-matmul/layout at S=129; reported CCL percentages are small.

Profiler caveat: the decode reports are operation-attribution evidence from one
traced replay bounded by signposts.  The accepted latency source remains the
production/direct JSON fields, because profiler flushing, one replay, and
post-processed device timestamps can shift absolute timings.  The
`signposts.txt` line saying no device operations were found after the last
signpost is from the signpost-listing command, not from the prefill/decode
phase reports.

## 2026-08-23: watcher run and scoped active-ETH limitation

Watcher was run separately from profiler for layer 4 S=33 under:

```text
models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/watcher/20260823/layer4_seq33/
```

First attempt:

```bash
TT_METAL_WATCHER=10 \
  /home/ttuser/deepseekv4flash/tt-metal/python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 \
  --trace-region-size 268435456 --minimum-pcc 0.995 \
  --permute-pages --prefill-warmup-replays 1 \
  --decode-trace-replays 2 --skip-reference \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/watcher/20260823/layer4_seq33/runner_metrics.json
```

Artifacts: `console.log`, `runner_metrics.json`, and
`failed_active_eth_watcher.log.xz`.  The graph and trace work completed:
`runtime_fallback_audit.complete_production_graph_completed=true`,
`traced_decode_deterministic=true`, two trace replays, prefill 158.998 ms, and
decode 34.036 ms/replay under watcher overhead.  Teardown then failed with:

```text
Device 0: Timed out while waiting for active ethernet core 29-25 to become active again
```

Scoped rerun:

```bash
TT_METAL_WATCHER=10 TT_METAL_WATCHER_DISABLE_ETH=1 \
  /home/ttuser/deepseekv4flash/tt-metal/python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 \
  --trace-region-size 268435456 --minimum-pcc 0.995 \
  --permute-pages --prefill-warmup-replays 1 \
  --decode-trace-replays 2 --skip-reference \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/watcher/20260823/layer4_seq33/runner_metrics_scoped.json
```

Artifacts: `console_scoped.log`, `runner_metrics_scoped.json`,
`watcher_scoped.log.xz`, and `post_list.log`.  The console reports disabled
features `ETH`, fabric initialized on four devices, clean
`PERF_PREFILL`/`PERF_DECODE` signposts, deterministic two-replay trace, watcher
thread stop, clean device close, and cluster destructor completion.  A string
audit of `watcher_scoped.log.xz` found no `ASSERT`, `TRIPPED`, `NOC STALL`,
`ERROR`, `FATAL`, `hang`, `deadlock`, or `timeout`.  `post_list.log` lists all
four p300c boards after the run.

The scoped watcher run is accepted as clean model/watcher evidence for layer 4
with active Ethernet watcher checks disabled.  It does not fix or cover the
active-ETH teardown lifecycle failure, and it is not an all-layer watcher sweep.

## 2026-08-23: TT-resident per-rank capacity audit

I performed a read-only source/artifact audit of the current
`MultichipDecoder` residency.  This corrects the stale planning shortcut that
divided checkpoint/logical bytes by four.  The delivered implementation uploads
resident routed experts as TT BFP4_B tiles, keeps TP-local Q-B/O-B in both
interleaved and DRAM-sharded layouts for the measured decode/prefill split, and
uploads one 1,048,576-row RoPE cos/sin table pair per layer.

Primary result, per device:

```text
routed MoE TP BFP4_B weights:                  38,956,695,552 B
shared MoE + non-MoE decoder weights, no RoPE:  2,668,173,824 B
current per-layer RoPE tables/transforms:      11,542,812,672 B
full 43-layer 1M cache, batch lane 1:           4,252,943,904 B
decode constants:                                  45,545,632 B
selected all-resident decoder total:           57,466,171,584 B
production usable DRAM/device:                 33,910,295,552 B
over budget:                                   23,555,876,032 B
```

The hard lower-bound failure is already visible before dense weights: routed
MoE TP BFP4_B weights plus the accepted full-context cache require
`43,209,639,456` B/device, which is `9,299,343,904` B over the production usable
DRAM total.  Duplicate interleaved copies are not the deciding factor: all
current interleaved+DRAM-sharded duplicates account for `1,080,115,200` B/device
(`405,798,912` B/device for Q-B/O-B only).  Removing them would require a new
measured multirow prefill path and still would not make the all-resident stack
fit.  Sharing or recomputing RoPE tables would save `11,542,812,672` B/device,
but the no-RoPE all-layer decoder plus cache/constants remains
`12,013,063,360` B over budget.  The final decode-only grouped O-A/shared
layouts account for `8,257,536` B/layer, or `355,074,048` B across 43 layers.

Largest feasible decoder-only prefix, with all 43 full-context caches already
resident and before runtime buffers, is 23 layers (`0..22`):

```text
used: 32,728,492,224 B
free:  1,181,803,328 B
```

The next prefix (`0..23`) uses `33,959,334,592` B and exceeds usable DRAM by
`49,039,040` B before runtime buffers.

This is only a decoder residency upper bound.  It excludes checkpoint
embedding, final norm, lm-head, activations, scratch, and allocator slack.  The
checkpoint embedding and lm-head are each BF16 `[129280,4096]`; even ideal TP4
placement is about `264,765,440` B/rank per table.  Adding ideal TP4 embedding,
ideal TP4 lm-head, and replicated final norm to the feasible 23-layer prefix
leaves `652,010,304` B before activations, scratch, and allocator slack.  The
next 24-layer prefix plus those tensors exceeds DRAM by `578,832,064` B, so an
all-resident full-model layer count must be `<=23` and must be measured by the
later full-model stage.  No full model was built or claimed here.

The logical decode capability remains 1,048,576 tokens.  The resolution is
explicit required layer/weight streaming while preserving the cache contract, or
more hardware / a separately qualified residency scheme; reducing context is
not the fix for this p300c DRAM limit.  Detailed rows are recorded in
`capacity_weights.csv`.

## 2026-08-23: final selected topology and acceptance reruns

The topology screen selected `grouped_o_a_split_shared_dram`.  Prefill retains
the optimized interleaved grouped O-A and shared-expert paths.  Decode uses two
DRAM width-sharded `[4096,1024]` grouped O-A weights, a DRAM width-sharded
`[4096,1024]` shared gate/up weight, and a DRAM width-sharded `[512,4096]`
shared down weight.  Exact shard geometry, collective bytes, residency, A/B
results, and rejected residual/MMRS/AGMM alternatives are frozen in
`topology_candidates.md`.

The final real-fabric representative-layer artifacts are
`final_selected_layer{0,2,3,4}_seq{33,5,129,33}_20260823.{json,log}`.  Every
run used strict fallback throw, reverse tables, two advancing positions,
rank-equal finite outputs/cache observations, and 100 deterministic warmed
trace replays.  Against HF, prefill/decode PCC was respectively:

| layer / kind | S | prefill PCC | decode PCC | optimized / TP4 prefill | speedup / efficiency | optimized / TP4 decode | speedup / efficiency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 sliding/hash | 33 | 0.995942434 | 0.996004679 | 21.690 / 19.206 ms | 1.1293 / 0.2823 | 2.647 / 2.150 ms | 1.2313 / 0.3078 |
| 2 CSA/hash | 5 | 0.999171039 | 0.998348498 | 9.384 / 11.442 ms | 0.8202 / 0.2050 | 3.794 / 3.174 ms | 1.1953 / 0.2988 |
| 3 HCA/learned | 129 | 0.997736818 | 0.998691779 | 74.029 / 58.240 ms | 1.2711 / 0.3178 | 3.038 / 2.475 ms | 1.2274 / 0.3068 |
| 4 CSA/learned | 33 | 0.998510129 | 0.999299612 | 25.314 / 23.312 ms | 1.0859 / 0.2715 | 3.845 / 3.226 ms | 1.1920 / 0.2980 |

The direct TTNN-to-TTNN recaptures under
`direct_baseline/final_selected_20260823` compare `MultichipDecoder` to the
still-present single-chip `OptimizedDecoder` tensors for prefill, decode,
repeat decode, and two advancing decode steps.  All shapes match, no tensor is
missing or extra, and the minimum PCCs are 0.999681553, 0.998478721,
0.998013313, and 0.998190519 for layers 0/2/3/4.

## 2026-08-23: advertised-context target-mesh gates

Layer 4 was run at S=8192 with a logical 1,048,576-row cache using the same
selected path:

```text
artifact: final_selected_layer4_seq8192_1m_20260823.{json,log}
HF prefill/decode PCC: 0.997754938 / 0.998861961
direct OptimizedDecoder PCC: 0.999557576 / 0.999400797
advancing direct PCC: 0.999591253 / 0.999773724
single-chip / TP4 warmed prefill: 6.322008 / 11.495864 s
single-chip / TP4 traced decode: 32.8683 / 7.4865 ms
prefill speedup / efficiency: 0.549938 / 0.137484
decode speedup / efficiency: 4.390367 / 1.097592
physical rows for positions 8192/8193/8194: 32 / 33 / 34
```

The production command used the normal layer gate with `--layer 4
--seq-len 8192 --max-context 1048576 --permute-pages`, one prefill warmup,
ten trace replays, two advancing steps, trace region 256 MiB, and strict
fallback throw.  The matching single-chip gate used the same model inputs and
positions, then `direct_output_capture.py compare` performed the final tensor
comparison.

Populated-cache oracles at current position 1,048,575 passed on four devices
for sliding layer 0, CSA layer 4, and HCA layer 3 in
`final_selected_full_context_layer{0,4,3}_1m_20260823.json`.  Independent
gathered-attention PCCs were 0.999695079, 0.999785988, and 0.999924936.  These
gates validate reverse periodic mappings, cyclic wrap/overwrite, adjacent and
final slots, all-rank writes, CSA indexer geometry, HCA's exact chunked gather,
and three deterministic warmed trace replays.  S=5, 33, 129, and 8192 plus
positions 8193/8194/1,048,575 preserve the non-aligned public contract.

## 2026-08-23: final selected profiler, watcher, and host tests

The first exact-source profiler attempt used the default 1,000-operation
support count (48,000 bytes/RISC) and emitted 60 dropped-marker warnings after
the model graph itself passed.  `$autofix` isolated the buffer as the only
changed variable.  The accepted rerun used:

```bash
env -u TT_MESH_GRAPH_DESC_PATH -u DSV4_MULTICHIP_TOPOLOGY_EXPERIMENT \
  PYTHONPATH=build_Release \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  TT_METAL_DISABLE_FABRIC_TWO_ERISC=1 \
  python_env/bin/python -m tracy -r --op-support-count=5000 \
  -o models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/tracy/20260823/final_selected_layer4_seq33/capture \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --permute-pages \
  --trace-region-size 268435456 --minimum-pcc 0.995 \
  --prefill-warmup-replays 1 --decode-trace-replays 1 \
  --skip-reference --flush-device-profiler \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/tracy/20260823/final_selected_layer4_seq33/runner_metrics.json
```

The compact accepted directory contains `ops.csv.xz`, merged and per-device
human/CSV reports, runner metrics, console, signposts, and `provenance.json`.
There are no dropped markers or missing device rows.  Prefill totals 1,278 ops
and 13,045.013 us/device-summed; decode totals 504 ops and 3,142.602 us.
Prefill/decode CCL is 68.509 us (0.53%) / 44.756 us (1.42%).  The selected
decode projections fall from 185.208 to 43.951 us (4.214x), reducing complete
decode device time 3.64% while prefill changes +0.057%.  Data/layout/cache is
the largest decode category (42.95%); DRAM is 20.12 GB/s (3.93%).  One 268-ms
host timeline gap corrupts report `Total %`, so accepted percentages use
complete per-device rows and summed device durations.

Watcher was rerun separately on the exact selected source under
`watcher/20260823/final_selected_layer4_seq33` with `TT_METAL_WATCHER=10` and
`TT_METAL_WATCHER_DISABLE_ETH=1`.  The graph, strict fallback audit, fabric,
two deterministic trace replays, and clean close passed; the compressed log has
no assert/stall/error/fatal/hang/deadlock/timeout signature.  Active-ETH watcher
teardown remains a documented firmware-lifecycle limitation.

Final stage-owned host tests:

```bash
PYTHONPATH=build_Release python_env/bin/pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_multichip_decoder.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_direct_output_capture.py
```

Result before final review: 22 passed.  The nanobind instance-leak diagnostics
are an existing binding shutdown warning; pytest exits zero.  Fresh
`$stage-review` and local commit/handoff remain the only open stage actions.

The fresh reviewer found that comma-containing shapes in `capacity_weights.csv`
were not quoted, so 11 rows parsed wider than the seven-column header.  The
shape/formula fields were quoted and the entire compact CSV evidence set was
then checked with Python's `csv.reader`: 23 files, including capacity,
performance, and every merged/per-device profiler report, are rectangular;
`capacity_weights.csv` has 52 rows and exactly seven columns throughout.

## 2026-08-23: final independent stage review

A fresh xhigh `$stage-review` independently inspected the source, tests,
strategy and capacity calculations, every final selected short/long/full-cache
gate, direct `OptimizedDecoder` comparisons, profiler rows/provenance, watcher
log, context contract, and scope.  It used no hardware.  After the CSV repair
above was independently re-read and verified, the final verdict was
**`clean-pass`** with no required in-scope work before the local checkpoint
commit.  The complete findings, anomaly ledger, hard-check gaps, commands, and
residual risks are recorded in `STAGE_REVIEW.md`.

Final pre-commit audits pass: 81 JSON files parse, all 23 compact CSVs are
rectangular, all eight selected target-mesh artifacts have passing status,
strict fallback and the selected topology, all five direct TTNN comparisons
pass with matching/missing/extra checks, 16 final profiler artifact hashes
match provenance, both accepted XZ artifacts pass integrity checks, watcher
signature audit is clean, `git diff --check` is clean, and the two stage-owned
host test files pass 22/22.

## 2026-08-23: local checkpoint

The stage-owned implementation, tests, docs, and compact evidence were
committed locally as:

```text
706afc6b2b8f9ac0260656702f5d970bcd6f8776
```

The commit contains 280 allowlisted paths and excludes raw Tracy `capture/`
scratch, `.agents/`, and unrelated model-local `tools/` work.  All applicable
source-format and repository validation hooks passed; only the hooks that
rewrite byte-exact generated logs/text and reject intentionally retained
profiler artifacts over 500 KiB were skipped.  Nothing was pushed.
