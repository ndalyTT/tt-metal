# Runtime and `build_Release` Fabric Provenance Audit (2026-08-22)

## Bounded hypothesis

The repeated p300c QuietBox device-0 timeout at
`REMOTE_HANDSHAKE_COMPLETE -> LOCAL_HANDSHAKE_COMPLETE` is caused by stale or
inconsistent host-runtime, firmware, or JIT-kernel artifacts relative to the
current checkout.

## Verdict

**REFUTED.** The active runtime is internally consistent with the current
checkout. A rebuild without a source/configuration change is expected to be a
no-op and has no evidence-backed mechanism to change this failure.

## Evidence

- Checkout HEAD is `089f8661affe54fcd2e75f9fcf570f8dc6a0bb99`. The fabric,
  firmware-initializer, JIT-build, LLRT, and CCL source trees have no tracked
  diff. `git log --since=2026-08-21T20:15:31Z` reports zero changes in those
  trees after their checkout timestamp.
- `build` is not an independent build: it is a symlink to `build_Release`.
  `readlink -f build` and `readlink -f build_Release` both resolve to
  `/home/ttuser/deepseekv4flash/tt-metal/build_Release`.
- `CMakeCache.txt` records a Release build, Clang 20, and
  `CMAKE_HOME_DIRECTORY=/home/ttuser/deepseekv4flash/tt-metal`.
- The editable Python import resolves to
  `ttnn/ttnn/_ttnn.so`. That file is byte-identical to
  `build_Release/lib/_ttnn.so` (SHA-256
  `d88735c3723e57f759dce0a8cf620de9c87659ff78f2448ad46bafc4aa7e9908`).
  A `/proc/self/maps` audit after import shows `_ttnncpp.so`,
  `libtt_metal.so`, and `libtt-umd.so.0.78.0` all loaded from
  `build_Release/lib`; no second TT runtime is mapped.
- The apparent `build/lib` paths from static `ldd` output are aliases through
  the `build -> build_Release` symlink. Corresponding `libtt_metal.so` and
  `_ttnncpp.so` files compare byte-for-byte equal.
- Host fabric dependencies predate their built objects and library:

  | Source / output | UTC timestamp |
  | --- | --- |
  | `fabric_builder.cpp` | 2026-08-21 20:15:31 |
  | containing unity object | 2026-08-21 20:43:44 |
  | `compute_mesh_router_builder.cpp` | 2026-08-21 20:15:31 |
  | containing unity object | 2026-08-21 20:44:30 |
  | `fabric_firmware_initializer.cpp` | 2026-08-21 20:15:31 |
  | containing unity object | 2026-08-21 20:43:44 |
  | `libtt_metal.so` | 2026-08-21 20:44:30 |

- Both `ninja -C build_Release -n tt_metal` and
  `ninja -C build_Release -n precompile-fw` list only Ninja's glob/CMake
  recheck; they list no C++ compilation, link, firmware precompile, or copy
  action. The more focused dry run of `tt_metal/libtt_metal.so` and
  `ttnn/_ttnn.so` has the same result.
- The two local-barrier kernel sources used by the diagnosis are identical in
  the checkout and packaged runtime source tree:
  `fabric_erisc_router.cpp` SHA-256
  `a9a00cc34bebbaf44bfee2a0ec0b6d8193aefa35c61e30b9f1ee2809ed4af746`;
  `tt_fabric_utils.h` SHA-256
  `e60150dab09964c4dfb34b87b1d0cb88e18b4570e5406c9e02f46b7cc8c7f6f4`.
- Editable `ttnn` calls `SetRootDir()` with the checkout root. The JIT
  dependency ledger for the failing fabric router names absolute paths under
  the current checkout, including
  `tt_metal/hw/firmware/src/tt-1xx/active_erisck.cc` and its headers. The base
  precompiled Blackhole firmware named in that ledger is byte-identical in
  `tt_metal/pre-compiled` and `build_Release/libexec/tt-metalium`.
- Most decisively, the torus failure did not merely reuse an old router ELF.
  The failing run at 23:42 logged only 3/38 JIT cache hits, and its
  `~/.cache/tt-metal-cache/1141417705779835698/kernels/fabric_erisc_router/...`
  active/subordinate ERISC objects and ELFs were created between
  23:42:29 and 23:42:32 from dependency paths in this checkout. It then failed
  at the same local handshake. Rebuilding the host library cannot make that
  freshly compiled device kernel newer.

## Commands and interpretation

Read-only build-consistency checks:

```bash
ninja -C build_Release -n -d explain tt_metal/libtt_metal.so ttnn/_ttnn.so
ninja -C build_Release -n tt_metal
ninja -C build_Release -n precompile-fw
```

All were compile/link no-ops at audit time. If an independent rebuild is still
required as a control, the narrow commands are:

```bash
cmake --build build_Release --target tt_metal --parallel
cmake --build build_Release --target precompile-fw --parallel
```

No `_ttnn.so` rebuild is needed for a fabric-host-only change because it
dynamically links `libtt_metal.so`; rebuilding the full Python binding would
add cost without isolating this hypothesis. A post-build `ninja -n` should be
a no-op and the loaded-library `/proc/self/maps` audit should still resolve to
`build_Release/lib`.

## Meaning of a future A/B

- If those no-op commands unexpectedly rebuild a relevant object or emit
  different `libtt_metal.so`/precompiled firmware bits, the audit assumption
  has been invalidated; record the dirty dependency and rerun exactly one
  bounded canonical fabric smoke.
- If the commands remain no-ops (the observed state), another hardware smoke
  would repeat an already-refuted experiment and is not justified.
- If a forced clean rebuild changes the failure, that would indicate an
  untracked dependency defect in the build graph rather than ordinary
  staleness. Prove it with before/after hashes and identify the missing Ninja
  edge before accepting the result.
- If the same handshake failure remains, continue with the unresolved
  `edm_local_sync_address` instrumentation from `AUTOTRIAGE.md`; do not spend
  further stage time on build provenance.

No tracked runtime, firmware, model, or test source was edited, no build was
performed, and no hardware was opened during this audit.
