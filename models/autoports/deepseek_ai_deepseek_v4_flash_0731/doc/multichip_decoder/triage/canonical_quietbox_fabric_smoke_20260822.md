# Canonical QuietBox Fabric Smoke (2026-08-22)

## Starting Evidence

- Source: `doc/multichip_decoder/AUTOTRIAGE.md`.
- Prior `p150_x4` setup is invalid for this QuietBox because it asks for four links per edge while the physical p300c box exposes two.
- With `p300_x2`, all four device-0 routers previously reached `REMOTE_HANDSHAKE_COMPLETE` but not `LOCAL_HANDSHAKE_COMPLETE`, localizing the observed timeout to the intra-device router barrier.
- The maintained QuietBox high-bandwidth all-gather path differs from the failing manual setup: it uses `RELAXED_INIT`, the default dual-ERISC path, disabled Fabric Tensix and UDM, default fabric manager, a 14 KiB router payload, `l1_small_size=2048`, and the full logical `MeshShape(4, 1)`.

## Pre-registered Hypothesis and Prediction

- Hypothesis: the prior p300_x2 local-handshake timeout was caused by the manual fabric setup diverging from the maintained canonical QuietBox configuration, rather than by a firmware local-notification defect.
- Prediction if verified: with descriptor auto-selection and both single-ERISC override variables absent, the canonical configuration will open the four-chip 4x1 mesh, execute and synchronize one replicated BF16 all-reduce, match the exact value `4.0` on all four ranks, close the mesh, and disable fabric within 180 seconds.
- Prediction if refuted: the one-shot command will fail or time out during fabric/mesh initialization at the same local-handshake boundary, or it will open but fail exact collective execution. No firmware/model source change will be made on that evidence alone.

## Experiment Contract

- Exactly one serialized Python hardware smoke after `timeout 60 tt-smi -ls --local`.
- Invocation unsets `TT_MESH_GRAPH_DESC_PATH`, uses `PYTHONPATH=build_Release python_env/bin/python`, and is bounded by `timeout 180`.
- Script: `triage/canonical_quietbox_fabric_smoke.py`.
- Full combined stdout/stderr: `triage/canonical_quietbox_fabric_smoke_20260822.log`.
- On failure: serialized `tt-smi` list/reset/list recovery. On success: close cleanly, disable fabric, then list devices.

## Result

- Final status: **FAIL / HYPOTHESIS REFUTED**.
- Preflight `timeout 60 tt-smi -ls --local` exited 0 and listed all four p300c devices (UMD chip IDs 0-3).
- `TT_METAL_DISABLE_MULTI_AERISC` and `TT_METAL_DISABLE_FABRIC_TWO_ERISC` were both confirmed absent before the smoke. The smoke itself also recorded those variables and `TT_MESH_GRAPH_DESC_PATH` as absent.
- Exact smoke command (exit 134 after teardown abort):

  ```bash
  PYTHONPATH=build_Release timeout 180 env -u TT_MESH_GRAPH_DESC_PATH PYTHONUNBUFFERED=1 \
    python_env/bin/python \
    models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/multichip_decoder/triage/canonical_quietbox_fabric_smoke.py
  ```

- Auto-discovery was used: the log says `Using auto discovery to generate mesh graph` and reports a four-node logical and physical mesh with degree histogram `{2:4}`.
- The requested canonical fabric options were active: `FABRIC_1D_RING`, `RELAXED_INIT`, Fabric Tensix disabled, UDM disabled, default manager, 14336-byte router payload, logical 4x1 mesh, and `l1_small_size=2048`.
- Firmware first reported `Fabric initialized on 4 devices`, then mesh open failed at the same prior boundary after 10 seconds. On device 0, master channel 2 and subordinate channels 4, 8, and 9 all remained at `REMOTE_HANDSHAKE_COMPLETE`; the host expected `LOCAL_HANDSHAKE_COMPLETE` and reported an expected router count of four.
- Because mesh open failed, no collective was launched and exact BF16 output validation could not run. This directly refutes the prediction that canonical setup alone would clear the local handshake.
- The Python `finally` path set global fabric configuration to `DISABLED`. No `MeshDevice` object was returned by the failed open, so there was no mesh handle to close.
- During process teardown, device 0 active Ethernet core `29-25` did not resume heartbeat and requested a board reset; the process then aborted. This teardown fault is downstream evidence from the failed initialization, not a collective result.

## Recovery

- Post-failure `timeout 60 tt-smi -ls --local`: exit 0; all four p300c devices visible.
- `timeout 180 tt-smi -r`: exit 0; reset device IDs `[0, 1, 2, 3]`.
- Final `timeout 60 tt-smi -ls --local`: exit 0; all four p300c devices visible. No second reset was needed.
- Per the one-smoke authorization, no post-reset mesh-open retry was run.

## Verdict and Follow-up

- Verdict: **refuted**. Divergence from the canonical QuietBox settings does not explain the observed p300c local-handshake timeout; the canonical setup reproduces it with the same four-router status fanout.
- The unresolved discriminator remains the master/subordinate `edm_local_sync_address` values described in `AUTOTRIAGE.md`. A future separately authorized experiment should instrument that counter, expected count, master channel, and channel mask while preserving the failing process long enough for focused triage. No firmware or model code was changed in this experiment.

## Evidence Artifacts

- Full combined Python stdout/stderr: `canonical_quietbox_fabric_smoke_20260822.log` (126 lines).
- Preflight list: `canonical_quietbox_fabric_smoke_20260822_pre_list.log`.
- Post-failure list: `canonical_quietbox_fabric_smoke_20260822_failure_list.log`.
- Reset: `canonical_quietbox_fabric_smoke_20260822_reset.log`.
- Final list: `canonical_quietbox_fabric_smoke_20260822_post_list.log`.
- Reproducer: `canonical_quietbox_fabric_smoke.py`.
