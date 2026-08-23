# AUTOTRIAGE

## Diagnosis

- The current blocker is a Blackhole active-Ethernet application-firmware bringup failure on device 0, before fabric-router firmware and before decoder/model code. Base firmware accepts the launch request for the correct active-ERISC image on all four selected Ethernet cores, but the application `active_erisc` path never completes the transition that deasserts ERISC1 and publishes `RUN_MSG_DONE`. All four cores remain with ERISC1 reset (`RISC soft reset = 0x47000`) until the host's 10 s firmware-init timeout.
- The first unresolved source-side stuck interval is inside or immediately before early `active_erisc` initialization, after `ETH_MSG_RELEASE_CORE` is consumed and before `deassert_all_reset()` at `active_erisc.cc:242`. The capture does not yet distinguish failure to enter the image at `0x3330` from a stall in local-memory/NoC initialization at `active_erisc.cc:204-239`.
- This is distinct from the historical dual-fabric-router local barrier failure. The current logs never reach `FabricFirmwareInitializer` or print `Initializing Fabric`, so the earlier `edm_local_sync_address == 0` diagnosis is not the current stop site.

## Triage Evidence

- Exact failing command (the retry differs only in the artifact filename):

  ```text
  /home/ttuser/deepseekv4flash/tt-metal/python_env/bin/python models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_multichip_decoder_gate.py --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 --layer 4 --seq-len 33 --max-context 256 --permute-pages --trace-region-size 268435456 --prefill-warmup-replays 2 --decode-trace-replays 100 --advancing-decode-steps 2 --minimum-pcc 0.995 --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_multichip_decoder/baseline/layer4_seq33.json
  ```

- Both `baseline/layer4_seq33.log` and `baseline/layer4_seq33_retry.log` fail identically in `RiscFirmwareInitializer::initialize_and_launch_firmware` while `open_mesh_device` is constructing device 0. The only remaining cores are active Ethernet physical cores `29-25`, `28-25`, `24-25`, and `22-25`; workers and inactive Ethernet cores have already completed their init mailbox.
- Every failing core reports `port_status=1`, `rx_link_up=1`, `train_status=2`, `PCS status=1`, `retrain_count=0`, and postcode `0xc0dea000` (`POSTCODE_ETH_INIT_PASS`). This proves link/base-FW Ethernet initialization succeeded and refutes link training, topology discovery, and descriptor mismatch as the current cause.
- Every failing core reports `RISC soft reset = 0x47000`. On Blackhole this is `NCRISC/ERISC1 (0x40000) + TRISCs (0x07000)` with no BRISC/ERISC0 reset bit. ERISC1 therefore never became runnable at the observed timeout. Reset PCs are consistently populated (`ERISC0=0x3560`, `ERISC1=0x9330`), so the failure is not an omitted reset-PC write.
- The permitted post-failure capture is in `triage/device0-postfailure-registers.txt`. Logical Ethernet channels 2/4/8/9 all still read `soft_reset=0x47000`; their base mailboxes all read `cede0002 00003330 00000000 00000000`. `0x3330` is the current `MEM_AERISC_FIRMWARE_BASE`, exactly the host's release argument. No mailbox remains in the `0xCA11....` CALL state. This refutes a release request that was never consumed, while leaving entry-versus-early-init as the remaining discriminator.
- `triage/device0-postfailure.txt` reports a healthy device-0 ARC heartbeat (~10 Hz), and `check_eth_status` reports no link/retrain/pending-CALL error. This is post-exit evidence, not a live call stack. In particular, that check's heartbeat implementation returns true on the first nonzero word and does not prove a changing base-ERISC heartbeat; the 20 s teardown timeout in both primary logs is stronger evidence that core `29-25` did not resume base-firmware heartbeat then.
- Historical contrast is genuinely intermittent at this same stop site: `multichip_decoder/triage/single_erisc_trace256m_payload8k_fabric_smoke_20260823.log` failed with the identical four cores and `0x47000`, while its immediate retry opened fabric and passed exact four-rank BF16 all-reduce. Later layer/watcher/Tracy artifacts also passed with the same 8 KiB single-fabric-router policy. Thus the model configuration and router payload are not sufficient causes.
- The reset/list/non-fabric mesh-smoke recovery does not exercise this contract. `initialize_firmware()` returns early for ACTIVE_ETH when the fabric manager lacks `INIT_FABRIC` (`risc_firmware_initializer.cpp:1201-1205`); the fabric-enabled retry is the first command that must launch active-Ethernet application firmware.

### Route and state ledger

| Stage / owner | Produced state | Consumer / expected transition | Observed state |
| --- | --- | --- | --- |
| Gate host (`run_multichip_decoder_gate.py:146-155`) | `FABRIC_1D_RING`, relaxed init, 8 KiB router payload, full 4x1 open | Metal device/firmware initialization | Configuration accepted; no model object exists yet |
| Control plane | Device-0 active ring channels 2/4/8/9, physical cores 29/28/24/22-25 | Base Ethernet firmware | Four links trained, zero retrains, init-pass postcode |
| `RiscFirmwareInitializer` | Both active-ERISC images, GO=`RUN_MSG_INIT`, cleared `ncrisc_halt`, release command with entry `0x3330` (`risc_firmware_initializer.cpp:1215-1260`) | Base FW releases active ERISC0 | Release no longer pending; correct entry retained in all four mailboxes |
| `active_erisc` ERISC0 | Early local/NoC init, then `deassert_all_reset()` (`active_erisc.cc:203-245`) | ERISC1 starts subordinate image | ERISC1 remains reset (`0x47000`) on all four cores |
| `subordinate_erisc` ERISC1 | `subordinate_sync.dm1 = RUN_SYNC_MSG_DONE` (`subordinate_erisc.cc:101-115`) | ERISC0's `wait_subordinate_eriscs()` | Cannot execute while ERISC1 is reset |
| `active_erisc` ERISC0 | GO=`RUN_MSG_DONE` after subordinate init (`active_erisc.cc:247-250`) | Host `wait_until_cores_done()` | Never produced; four cores remain in host not-done set |
| Fabric firmware initializer | Router binaries/remote and local handshakes | Fabric host poll | Never entered in either current attempt |

## Source Evidence

- `RiscFirmwareInitializer::run_launch_phase()` launches devices sequentially (`risc_firmware_initializer.cpp:215-239`), so device 0 is the first true failure rather than an arbitrary teardown victim from a parallel launch.
- On noncooperative Blackhole active Ethernet with global two-ERISC runtime enabled, `initialize_firmware()` writes firmware/launch/GO state and calls `send_msg_to_eth_mailbox(... ETH_MSG_RELEASE_CORE, ..., false)` (`risc_firmware_initializer.cpp:1201-1260`). The final `false` means the host does not wait for a release acknowledgment before moving on. `send_msg_to_eth_mailbox()` does barrier the arguments and command writes (`llrt.cpp:510-530`), so adding those same barriers is not a valid proposed fix.
- The host inserts each active Ethernet core into the same `not_done_cores` set and waits for GO to change from `RUN_MSG_INIT` to `RUN_MSG_DONE` (`risc_firmware_initializer.cpp:1430-1446,1500-1530`). At timeout only the four active cores remain, directly isolating this producer/consumer edge.
- In current dual-runtime firmware, `active_erisc` initializes local memory and NoC state, sets the subordinate state to INIT, executes `deassert_all_reset()`, then waits for subordinate completion and finally writes GO DONE (`active_erisc.cc:203-250`). `subordinate_erisc` publishes completion at `subordinate_erisc.cc:101-115`. The reset register proves execution did not get beyond the deassert boundary.
- `TT_METAL_DISABLE_FABRIC_TWO_ERISC=1` only changes fabric-router builder policy (`erisc_datamover_builder.cpp:89-110`); it does not clear global `enable_2_erisc_mode` (`rtoptions.cpp:739-755`). Therefore the earlier successful “single-ERISC fabric” artifacts and the current failures share this same two-ERISC base application-firmware startup.
- The current gate already delays fabric configuration until immediately before device open (`run_multichip_decoder_gate.py:142-155`), matching the passing final artifacts. Moving configuration later is not an absent fix.

## Downstream Effects

- `Device 0 init: failed to initialize FW`, mesh-open failure, and the absence of a baseline metric are consequences of missing active-ERISC `RUN_MSG_DONE`; they say nothing about decoder correctness or performance.
- The later teardown failure at `return_to_base_firmware_and_wait_for_heartbeat()` is downstream. Teardown asks the already-stuck application ERISC to return to base firmware, then reports only core `29-25` because it processes active cores serially and throws on the first 20 s timeout. It is not evidence that core `29-25` caused the original four-core fanout.
- The historical dual-router `REMOTE_HANDSHAKE_COMPLETE`/local-sync-zero failure is a later independent defect. No router status or route credit exists yet in the current attempt.

## Proposed Fix

- Do not change decoder code, the 8 KiB payload, or the fabric router handshake for this failure. Repair the active-Ethernet application-firmware launch contract between base release and `active_erisc.cc:242`.
- First make the launch observable and synchronous: for a minimal fabric-open-only diagnostic, wait for/log the `ETH_MSG_RELEASE_CORE` acknowledgment per core and snapshot, in order, the release mailbox, GO signal, ERISC0/1 reset PCs, soft-reset register, active/subordinate waypoints, and `subordinate_sync.dm1`. This instrumentation must run before timeout/teardown changes state.
- If the release ACK is accepted but no ERISC0 waypoint is written, fix the base-FW release/entry transition (including host/base mailbox-version compatibility). If waypoint `I` appears but ERISC1 remains reset, add temporary waypoints after `risc_init`, `dynamic_noc_local_state_init`, `noc_init`, and `ncrisc_noc_full_sync`; repair the first early-init operation that does not retire. If ERISC1 deasserts and `dm1` stays INIT, then the repair moves to subordinate image load/reset/start instead.
- Once the exact branch is proven, retain the smallest source fix and validate it with a fabric-only 4x1 open/close loop before rerunning the decoder. A passing plain mesh open is not an adequate verification because it skips active-Ethernet application-firmware initialization.

### Focused AutoFix experiments

1. **Release/entry discriminator (highest priority):** instrument one bounded 4x1 `FABRIC_1D_RING` smoke, no model, to capture the per-core fields above live at 10-100 ms cadence. Verify whether all four base mailboxes acknowledge release and whether ERISC0 reaches waypoint `I`. This separates base release from early application init without conflating the 10 s host timeout.
2. **Early-init bisection:** if waypoint `I` is reached, add five monotonic waypoints around `active_erisc.cc:216-242`. The expected ledger is `I -> post-risc-init -> post-dynamic-NoC-init -> post-NoC-full-sync -> ERISC1 reset cleared`. Reproduce twice from a reset state and once immediately after a successful fabric open/close to expose stale-state sensitivity.
3. **Global runtime isolation:** on a fabric-only smoke, compare the default global two-ERISC runtime with `TT_METAL_DISABLE_MULTI_AERISC=1` while retaining `TT_METAL_DISABLE_FABRIC_TWO_ERISC=1`. A pass only with the global override confirms the failure belongs to the base-release/two-runtime-ERISC startup. Treat this only as a discriminator: repository guidance warns the global override can make fabric hang, so it is not yet a production workaround.
4. **ACK/API compatibility check:** compare the live mailbox completion signature (`0xCEDE....` in this capture) with the host's configured DONE signature (`0xD0E5....` in `eth_fw_api.h:10-15`) during a live launch. If the base FW uses `0xCEDE` while host wait-for-ACK expects `0xD0E5`, align the firmware/host protocol before enabling a mandatory ACK wait. Do not infer incompatibility solely from the post-exit word.

## Uncertainty

- No live Inspector/call-stack data survived because both attempts threw and aborted. The first generic `tt-triage` run correctly reported that Metal was no longer running; the focused post-failure run can establish registers/link/ARC state but cannot reconstruct the exact ERISC0 PC.
- The capture proves the release is no longer pending and the launch argument is correct, but it cannot prove whether ERISC0 entered `0x3330`. The early-init waypoint experiment is required before choosing between base-release repair and a NoC/local-init repair.
- The mailbox completion word observed after exit has a different high-half signature from the checked-in host constant. That is a strong compatibility discriminator, not yet a root-cause proof, because the capture occurred after failed teardown.
- Device 1-3 active-ERISC state is unknown: sequential launch fails on device 0 first. No conclusion should be drawn about whether the defect is device-0-specific until device 0 completes initialization.
