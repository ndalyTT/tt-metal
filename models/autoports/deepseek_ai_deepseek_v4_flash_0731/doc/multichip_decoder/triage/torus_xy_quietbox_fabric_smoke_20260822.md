# 2D Torus-XY QuietBox Fabric Smoke (2026-08-22)

## Starting Evidence

- Source: `doc/multichip_decoder/AUTOTRIAGE.md` and `triage/canonical_quietbox_fabric_smoke_20260822.md`.
- The canonical `FABRIC_1D_RING` experiment was refuted: the requested `RELAXED_INIT`, dual-ERISC, disabled Fabric Tensix/UDM, default-manager, 14 KiB payload, `l1_small_size=2048`, auto-discovered p300c, logical 4x1 configuration still left device 0's four router cores at `REMOTE_HANDSHAKE_COMPLETE` instead of `LOCAL_HANDSHAKE_COMPLETE`.
- That failed process was recovered with a successful list/reset/list sequence, leaving all four p300c devices visible.
- The maintained QuietBox test also covers `FABRIC_2D_TORUS_XY` on `MeshShape(4, 1)`. This mode selects a 2D torus fabric and can therefore change the router set and local fanout relative to `FABRIC_1D_RING` while every other canonical setting remains fixed.

## Pre-registered Hypothesis and Prediction

- Hypothesis: the local router-handshake failure is specific to the router selection/fanout produced by `FABRIC_1D_RING`; `FABRIC_2D_TORUS_XY` will select a viable router set on this QuietBox.
- Prediction if verified: with descriptor auto-selection and both single-ERISC override variables absent, `FABRIC_2D_TORUS_XY` will open the complete logical `MeshShape(4, 1)`, resolve the supported CCL topology for cluster axis 0, execute and synchronize one replicated BF16 all-reduce, match exact value `4.0` on all four ranks, close the mesh, and disable fabric within 180 seconds.
- Prediction if refuted: the one-shot command will fail or time out during fabric/mesh initialization at the same local-handshake boundary, or it will open but fail exact collective execution. No firmware or model source change will be made on that evidence alone.

## Experiment Contract

- Exactly one serialized Python hardware smoke after `timeout 60 tt-smi -ls --local`.
- Invocation unsets `TT_MESH_GRAPH_DESC_PATH`, verifies the two single-ERISC override variables are absent, uses `PYTHONPATH=build_Release python_env/bin/python`, and is bounded by `timeout 180`.
- Fixed settings: `FABRIC_2D_TORUS_XY`, `RELAXED_INIT`, Fabric Tensix disabled, UDM disabled, default manager, 14336-byte router payload, logical 4x1 mesh, and `l1_small_size=2048`.
- Script: `triage/torus_xy_quietbox_fabric_smoke.py`.
- Full combined stdout/stderr: `triage/torus_xy_quietbox_fabric_smoke_20260822.log`.
- On failure: serialized `tt-smi` list/reset/list recovery. On success: close cleanly, disable fabric, then list devices.

## Result

- Final status: **FAIL / HYPOTHESIS REFUTED**.
- Preflight `timeout 60 tt-smi -ls --local` exited 0 and listed all four p300c devices (UMD chip IDs 0-3).
- `TT_MESH_GRAPH_DESC_PATH`, `TT_METAL_DISABLE_MULTI_AERISC`, and `TT_METAL_DISABLE_FABRIC_TWO_ERISC` were all confirmed absent before the smoke and recorded absent inside the smoke.
- Exact smoke command (exit 134 after teardown abort):

  ```bash
  PYTHONPATH=build_Release timeout 180 env -u TT_MESH_GRAPH_DESC_PATH \
    -u TT_METAL_DISABLE_MULTI_AERISC -u TT_METAL_DISABLE_FABRIC_TWO_ERISC \
    PYTHONUNBUFFERED=1 python_env/bin/python \
    models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/triage/torus_xy_quietbox_fabric_smoke.py
  ```

- Auto-discovery was used and reported the same four-node logical and physical mesh with degree histogram `{2:4}`.
- The requested settings were active: `FABRIC_2D_TORUS_XY`, `RELAXED_INIT`, Fabric Tensix disabled, UDM disabled, default manager, 14336-byte router payload, logical 4x1 mesh, and `l1_small_size=2048`.
- Firmware reported `Fabric initialized on 4 devices`, then mesh open failed after the 10-second router-sync timeout at the same boundary as `FABRIC_1D_RING`.
- `FABRIC_2D_TORUS_XY` selected the same observed device-0 router set and fanout: master channel 2 and subordinate channels 4, 8, and 9. All four remained at `REMOTE_HANDSHAKE_COMPLETE`; the host expected `LOCAL_HANDSHAKE_COMPLETE` and reported an expected count of four routers.
- Because mesh open failed, neither usable CCL topology resolution nor the BF16 all-reduce could run. This directly refutes the prediction that the local-handshake failure was specific to the `FABRIC_1D_RING` router selection.
- The Python `finally` path set global fabric configuration to `DISABLED`. No `MeshDevice` object was returned by the failed open, so there was no mesh handle to close.
- During process teardown, device 0 active Ethernet core `29-25` again did not resume heartbeat and requested a board reset; the process then aborted. This is downstream recovery evidence, not a collective result.

## Recovery

- Post-failure `timeout 60 tt-smi -ls --local`: exit 0; all four p300c devices visible.
- `timeout 180 tt-smi -r`: exit 0; reset device IDs `[0, 1, 2, 3]`.
- Final `timeout 60 tt-smi -ls --local`: exit 0; all four p300c devices visible. No second reset was needed.
- Per the one-smoke authorization, no post-reset mesh-open retry was run.

## Verdict and Follow-up

- Verdict: **refuted**. The two maintained QuietBox configurations, `FABRIC_1D_RING` and `FABRIC_2D_TORUS_XY`, select the same observed device-0 routers and reproduce the same local-handshake failure.
- The unresolved discriminator remains the master/subordinate `edm_local_sync_address` values described in `AUTOTRIAGE.md`. No firmware or model source was changed.

## Evidence Artifacts

- Full combined Python stdout/stderr: `torus_xy_quietbox_fabric_smoke_20260822.log` (126 lines).
- Preflight list: `torus_xy_quietbox_fabric_smoke_20260822_pre_list.log`.
- Post-failure list: `torus_xy_quietbox_fabric_smoke_20260822_failure_list.log`.
- Reset: `torus_xy_quietbox_fabric_smoke_20260822_reset.log`.
- Final list: `torus_xy_quietbox_fabric_smoke_20260822_post_list.log`.
- Reproducer: `torus_xy_quietbox_fabric_smoke.py`.
