# AUTOTRIAGE

## Diagnosis

- There are two distinct setup failures. The `p150_x4` trials have a confirmed descriptor/physical-topology mismatch: the descriptor requires four links per 2x2 edge, while this p300c QuietBox exposes two. With the correct `p300_x2` descriptor, Ethernet peer handshakes complete, but device 0's intra-device router barrier does not: the master never advances from `REMOTE_HANDSHAKE_COMPLETE` to `LOCAL_HANDSHAKE_COMPLETE`.
- For the current p300 failure, the first plausible broken contract is the local NoC notification barrier, not the model, mesh-open shape, remote Ethernet handshake, or the reported router count. Four routers were created and four router statuses were read. Therefore one master should consume exactly three subordinate increments, then broadcast value four to all routers. The observed all-four-at-remote state means that broadcast never occurred. The original missing discriminator was the master's `edm_local_sync_address` value; the 2026-08-23 addendum below captures it as zero for the failing dual-ERISC/14 KiB path, narrowing the failure to missing/stalled/misdirected subordinate notification rather than a `==3` poll defect or `>3` duplicate producer.

## 2026-08-23 AutoFix Addendum

- The failing dual-ERISC/14 KiB canonical `FABRIC_1D_RING` smoke was rerun with a 30 s timeout and live TTExaLens reads.  The smoke artifact is `triage/live_sync_capture_fabric_smoke_20260823.log`; it again reports device 0 master channel 2 and subordinate channels 4/8/9 stuck at `REMOTE_HANDSHAKE_COMPLETE`, expected `LOCAL_HANDSHAKE_COMPLETE`, and `edm_status_address=0x00015c10`.
- The relevant current-source JIT artifact is `/home/ttuser/.cache/tt-metal-cache/1141417705779835698/kernels/fabric_erisc_router/6598669829886012296/named_ct_arg_map_generated.h`.  It records `MY_ETH_CHANNEL=2`, `IS_LOCAL_HANDSHAKE_MASTER=1`, `LOCAL_HANDSHAKE_MASTER_ETH_CHAN=2`, `NUM_LOCAL_EDMS=4`, `EDM_CHANNELS_MASK=788` (`0x314`, channels 2/4/8/9), `EDM_LOCAL_SYNC_PTR_ADDR=89088` (`0x00015c00`), and `EDM_STATUS_PTR_ADDR=89104` (`0x00015c10`).
- The address assignment is consistent with source: `FabricEriscDatamoverConfig::field_size` is 16 bytes (`tt_metal/fabric/erisc_datamover_builder.hpp:258`), `edm_local_sync_address = termination_signal_address + field_size` and `edm_status_address = edm_local_sync_address + field_size` (`tt_metal/fabric/erisc_datamover_builder.cpp:318-325`), and both addresses are emitted to the router kernel as named compile-time args (`erisc_datamover_builder.cpp:1223-1227`).  The same builder path records router count/master/mask (`tt_metal/fabric/fabric_builder.cpp:118-123`, `fabric_builder.cpp:273-287`) and passes them into every router kernel (`tt_metal/fabric/compute_mesh_router_builder.cpp:965-969`).
- Exact read commands in `triage/live_sync_capture_words_20260823.log` were:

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

  Every router read `0x00015c00 == 0x00000000` and `0x00015c10 == 0xa1b1c1d1`.
- Consequence: the `==3` and `>3` branches in the original proposed-fix decision tree are refuted for this run.  The remaining dual-ERISC uncertainty is whether the subordinate routers never executed `notify_master_router`, or the NoC atomic increment path wrote nowhere/was lost before reaching the master's `0x15c00` word.  The live read does not by itself distinguish those subcases.
- A production runtime workaround was validated without editing fabric firmware: `TT_METAL_DISABLE_FABRIC_TWO_ERISC=1` plus an 8 KiB router payload opened the full 4x1 mesh, passed an exact four-rank BF16 all-reduce (`triage/single_erisc_trace256m_payload8k_fabric_smoke_20260823_retry.log`), and passed representative production layer gates 0/2/3/4 with real collectives/trace/fallback audit (`production_layer{0,2,3,4}_*_payload8k_20260823.{json,log}`).  This is not a root-cause fix for the dual-ERISC notification defect.

## Triage Evidence

- No currently live hung process exists. Earlier mesh opens reached their bounded firmware timeout, threw, and exited; subsequent bounded resets left all four ASICs visible. The 2026-08-23 rerun captured the local sync word live during timeout, but did not capture firmware call stacks or NoC issued/acked counters. Treating the recorded timeout's per-router dump plus the live TTExaLens sync/status reads as the stop-site evidence is the only honest static triage path; a post-exit capture would manufacture certainty.
- The `p150_x4` failure occurs in control-plane topology validation before mesh open. Its `channels.count` is 4, whereas `p300_x2` declares 2 (`tt_metal/fabric/mesh_graph_descriptors/{p150_x4,p300_x2}_mesh_graph_descriptor.textproto:8`). In strict initialization, `ControlPlane` explicitly fatals when discovered links are fewer than the descriptor edge count (`tt_metal/fabric/control_plane.cpp:1165-1174`).
- In the p300 trials, all four device-0 router cores report `REMOTE_HANDSHAKE_COMPLETE` while the host expects `LOCAL_HANDSHAKE_COMPLETE`. The firmware writes the former only after its Ethernet sender/receiver handshake returns (`fabric_erisc_router.cpp:3578-3595`). Thus, for those four links, the remote Ethernet peer phase completed; generic link-training failure and the earlier descriptor mismatch are upstream hypotheses contradicted by this stop site.
- Device 0 is the first reported victim because the host polls devices sequentially and throws on the first timeout (`fabric_firmware_initializer.cpp:456-490`). The state of devices 1-3 at the same instant is unknown, not proof that only device 0 is affected.

## Source Evidence

- Router-count producer: `FabricBuilder::create_routers()` creates one router per selected Ethernet channel, stores `routers_.size()`, and chooses one member as master (`tt_metal/fabric/fabric_builder.cpp:95-123`). `create_kernels()` derives both `num_local_fabric_routers` and the channel bitmask from that same container (`fabric_builder.cpp:273-287`). `ComputeMeshRouterBuilder` passes the same master channel, count, and mask to every local router kernel (`tt_metal/fabric/compute_mesh_router_builder.cpp:950-969`). There is no independent count source in this path.
- Local-barrier ledger for the observed count of four (`tt_metal/fabric/impl/kernels/edm_fabric/fabric_erisc_router.cpp:3594-3612`):

  | Participant | Produces | Consumes | Expected value |
  | --- | --- | --- | ---: |
  | 3 subordinate routers | one NoC atomic increment each to the master's local sync address | then wait for master's broadcast | 4 |
  | 1 master router | after consuming subordinate notifications, writes the release value to every channel in the mask | waits on its local sync word | 3 |

- `notify_master_router()` forms the destination from `eth_chan_to_noc_xy[noc_index][master_eth_chan]` and issues the atomic increment; `wait_for_notification()` waits for exact equality, not `>=` (`tt_metal/fabric/hw/inc/tt_fabric_utils.h:72-106`). The master broadcast iterates the passed channel mask (`tt_fabric_utils.h:109-125`). These are the first source operations capable of producing exactly the reported fanout.
- Host initialization does clear `edm_local_sync_address` before launch (`tt_metal/fabric/fabric_builder_context.cpp:195-208`), so "add initial clearing" is not a valid proposed fix; that behavior is already present. Likewise, changing the master count from four is not supported by current evidence: both the builder and the timeout report agree on four router cores.
- The timeout reporter reads each router's status word but does **not** read any router's local sync word (`tt_metal/impl/device/firmware/fabric_firmware_initializer.cpp:145-230`). The local sync word was therefore observed externally with TTExaLens, not by the runtime reporter. No source test directly exercises or asserts the local handshake's notification count/mask contract; searches for `NUM_LOCAL_EDMS`, `EDM_CHANNELS_MASK`, and `notify_master_router` find only the implementation/default-argument emission.
- The closest maintained QuietBox path is materially different from the manual calls: the high-bandwidth all-gather test explicitly requests `RELAXED_INIT`, a 14 KiB router payload, and `l1_small_size=2048` (`tests/ttnn/unit_tests/operations/experimental/test_high_bw_all_gather.py:20-33`), then opens the complete four-device 4x1 mesh for `FABRIC_1D_RING` (and a 2D torus variant) (`test_high_bw_all_gather.py:707-745`). Bare `ttnn.set_fabric_config(config)` defaults to strict mode, as does the pytest fixture when reliability is omitted (`conftest.py:487-529`). This is a configuration contrast worth isolating, but it does not by itself explain a lost local notification once the p300 strict topology check has passed.
- Blackhole fabric normally assumes the dual-ERISC path. The repository troubleshooting guide says `TT_METAL_DISABLE_MULTI_AERISC=1` makes fabric workloads hang immediately and recommends dual ERISC (`tools/scaleout/exabox/TROUBLESHOOTING.md:1065-1073`). That recommendation is contradicted by this QuietBox's 2026-08-23 evidence for the model-layer gate: dual ERISC times out with sync word zero, while the supported `TT_METAL_DISABLE_FABRIC_TWO_ERISC=1` path retains fabric links and passes exact CCL plus layer-4 production evidence. Treat this as a box/path-specific workaround, not a general fabric policy change.

## Downstream Effects

- The host's wait for `LOCAL_HANDSHAKE_COMPLETE`, the thrown mesh-open exception, teardown/recovery, and inability to start decoder/model code are downstream of the local barrier failure.
- The four `REMOTE_HANDSHAKE_COMPLETE` statuses are not four independent Ethernet failures. Subordinates write that status before sending their local notification and then remain at it while waiting for the master release; the master remains there while waiting for three notifications. One failed barrier producer/consumer contract therefore explains the full four-core fanout.
- Four chips remaining visible after reset establishes recoverability at device-enumeration level. It does not prove every Ethernet link is trained after reset, although completion of all four device-0 remote handshakes is stronger evidence for the links used in that attempt.

## Proposed Fix

- Do not use `p150_x4` on this box. Prefer the auto-selected p300c descriptor, or explicitly use the source/build-identical `p300_x2` descriptor.
- Before changing firmware, use the validated production workaround for model gates: `TT_METAL_DISABLE_FABRIC_TWO_ERISC=1`, `FABRIC_1D_RING`, `RELAXED_INIT`, disabled Fabric Tensix/UDM, default manager, 8 KiB router payload, full 4x1 mesh, `trace_region_size=268435456`, and `l1_small_size=2048`.
- For a dual-ERISC firmware repair, focus on the `<3` branch now proven as exactly zero in the live capture: repair the failing subordinate atomic delivery/address/NoC-mode path in `notify_master_router`, or prove that subordinates are stuck before notify. Validate every selected channel-to-master route and add an atomic completion barrier only if issued-versus-acked evidence requires it. The `==3` and `>3` branches should not be pursued for this run unless a new capture produces different sync values.
- Add a focused four-router Blackhole initialization test that asserts the count/mask ledger in both default dual-ERISC and supported reliability configurations. Preserve the existing host clear; do not propose it again.

## Uncertainty

- The decisive local sync-counter value was captured for one canonical dual-ERISC/14 KiB run and was zero on master/subordinate channels 2/4/8/9. ERISC firmware call stacks, NoC issued/acked counters, and a per-instruction proof of the failing subordinate path were not captured. Therefore this report now rules out poll visibility at count three and duplicate notification for that run, but cannot distinguish a subordinate stuck before notify from an issued-but-lost/misdirected atomic.
- Only device 0's per-router status was recorded before the host threw. Device 1-3 status and channel-level identities are unavailable.
- `TT_METAL_DISABLE_FABRIC_TWO_ERISC=1` plus 8 KiB payload is validated for the four-rank smoke and layer-4 gate on this box. It is not a general proof that dual ERISC is broken everywhere, nor a firmware root-cause repair.
