# Optimized decoder work log

## 2026-08-22: stage start and audit

- Read `.agents/skills/optimize/SKILL.md`,
  `.agents/skills/tt-device-usage/SKILL.md`, the fused decoder source/tests/docs,
  `tech_reports/LLMs/llms.md` section 4, common attention/MLP/RMSNorm examples,
  and GPT-OSS indexed sparse-matmul code/tests.
- Scope is single-chip optimized decoder only.  Existing untracked `.agents/`
  and capacity-analysis files are unrelated user state and will not be touched
  or committed.
- The operation-topology audit is in `README.md`.  The measured fused bottlenecks
  are routed sparse expert matmuls, mHC Sinkhorn/binary/padding work, interleaved
  norms, and large dense attention projections.  There are no single-chip CCL
  rows, no graph-level host fallback, and no generic reshard row in the fused
  filtered reports.
- Baseline evidence inspected:
  `../fused_decoder/tracy/layer{0,2,3,4}/decode_perf_report.csv`, matching prefill
  CSVs, runner metrics, and fused final PCC artifacts.  The fused reports use
  real shapes and real checkpoint weights.  Dominant expert rows are BFP8/HiFi4
  with `in0_block_w=1` and 1x1 output subblocks, so BFP4/LoFi crossed with
  geometry is mandatory.

### Hardware recovery

- `timeout 60 tt-smi -ls --local` initially listed all four Blackhole p300c
  devices.
- The first 2x2 open/close smoke failed during firmware start:
  `Device 0: Timeout (10000 ms) waiting for physical cores to finish:
  29-25, 28-25, 24-25, 22-25` followed by `failed to initialize FW`.
- Recovery commands, serialized as required:
  `timeout 60 tt-smi -ls --local`; `timeout 180 tt-smi -r` (exit 0, all PCI
  devices 0--3 reset); `timeout 60 tt-smi -ls --local` (all four visible).
- The repeated source-backed 2x2 mesh open/close passed with `MESH_SMOKE_OK`.
  No profiler, watcher, or model job was started while the board was unhealthy.

## Candidate ledger

| Candidate | Contract varied | Correctness | Warm prefill | Traced decode | Decision / evidence |
|---|---|---:|---:|---:|---|
| Fused final source | starting control | four kinds >=0.995 | 17.447--202.382 ms | 6.109--7.330 ms | strongest pre-stage correct baseline; fused artifacts |

## Commands

The complete command templates, final commands, and artifact mapping are below.

## 2026-08-22: AutoFix reshape program-cache hypothesis

- Starting evidence: `triage/bfp8_cache_hang_tt-triage.txt` showed op 2180,
  `ReshapeViewDeviceOperation`, running on one device with normalized tiled BF16
  L1-interleaved input shape `[6,1,4096]` immediately after sparse matmul.
- Hypothesis: the exact reshape hangs when its cached program is reused with
  changed L1 input/output addresses.
- Source check: `[1,6,1,4096] -> [6,1,4096]` is a zero-cost view (same last two
  dimensions), while the material reshape corresponding to the triage input is
  `[6,1,4096] -> [1,1,6,4096]` (internally `[6,1,4096] -> [1,6,4096]`).
- Experiment: a bounded 120-second inline Python probe opened the source-backed
  2x2 parent and one 1x1 submesh, used tiled BF16 L1-interleaved tensors, and
  checked exact Torch equality. The named view aliased its input at `0x17c800`
  and added no cache entry. Four material reshapes used distinct inputs
  `0x179000`, `0x174800`, `0x170000`, `0x16b800` and distinct outputs
  `0x178000`, `0x173800`, `0x16f000`, `0x16a800`; the program cache changed
  `0 -> 1` once and remained at one entry for all three changed-address hits.
  Two cache-disabled invocations and two `TileReshapeMapMode.RECREATE`
  invocations also passed bit-exactly; RECREATE likewise reused one entry on its
  second changed-address invocation.
- Verdict: refuted in the smallest exact-shape standalone experiment. Program
  cache reuse at changed addresses did not hang or corrupt this reshape. This
  does not refute an interaction with the preceding sparse matmul or the full
  model's long command stream.
- Device recovery: no timeout or hang occurred, the parent mesh closed cleanly,
  and final `timeout 60 tt-smi -ls --local` listed all four p300c chips. No reset,
  watcher, profiler, or fresh tt-triage run was needed.

## 2026-08-22: AutoFix exact-dtype BFP8 paged-fill verification

- Hypothesis: the original `cumulative_bfp8_cache` second-prefill hang came from
  giving raw `paged_fill_cache` a BF16 value tensor for a BFP8 cache.  The model
  fix casts every prefill fill site to the exact cache dtype while leaving
  decode updates BF16.  The earlier exact-shape experiment had already refuted
  the standalone cached-reshape hypothesis.
- Both real-weight gates used `PYTHONPATH=build_Release`,
  `TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}'`, the p150 x4
  mesh descriptor, `DSV4_OPT_PROFILE=cumulative_bfp8_cache`, layer 0, sequence
  33, max context 256, reverse page tables, and a bounded 600-second timeout.
- Exact original gate (`--prefill-warmup-replays 1
  --decode-trace-replays 50`) completed: prefill PCC `0.9961293484`, decode PCC
  `0.9961256236`, warmed prefill `0.023577010 s`, traced decode
  `0.003262873 s/token`, and two validation replays were bit-deterministic.
  Evidence: `artifacts/autofix_fixed_cumulative_bfp8_cache_original_layer0_seq33.json`.
- Stronger reuse gate (`--prefill-warmup-replays 3
  --decode-trace-replays 10`) also completed: prefill PCC `0.9961293484`, decode
  PCC `0.9961256236`, warmed prefill `0.023287558 s`, traced decode
  `0.003265794 s/token`, and bit-deterministic validation replays.  Evidence:
  `artifacts/autofix_fixed_cumulative_bfp8_cache_warmup3_layer0_seq33.json`.
- Verdict: verified with high confidence.  The exact formerly hanging L1-MoE
  profile and a stronger repeated-prefill run now both complete above the
  `0.995` floor, so the raw-copy dtype mismatch explains the failure better
  than the refuted reshape-cache theory.  The no-L1 control was not needed.
- Infrastructure note: two launch attempts failed before model construction at
  device-0 Ethernet firmware initialization on cores 29-25, 28-25, 24-25, and
  22-25.  They are not model results.  Bounded list/reset/list recovery was
  used; a 2x2 mesh smoke passed, and each successful gate followed a fresh
  reset.  No live model hang remained, so no fresh tt-triage was captured.
  The final bounded device list showed all four p300c chips visible after both
  meshes closed cleanly.

## 2026-08-22: optimization sweep and final selection

### Serialized hardware command contract

Every hardware run used the source-backed build, p150 x4 descriptor, a 2x2
parent mesh with a single 1x1 model submesh, and one active process. The common
strict candidate command was:

```bash
timeout --signal=TERM --kill-after=30s 600s env \
  PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  DSV4_OPT_PROFILE="$profile" \
  python_env/bin/python -u \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 0 --seq-len 33 --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 50 \
  --artifact-json "$artifact"
```

The profile and artifact names make each cumulative A/B reproducible. They
include `sinkhorn_{1,12}`, `moe_bfp8_hifi4_g64_b16_s2`,
`moe_bfp4_lofi_g{64,32,16}_*`, `cumulative_sinkhorn_{10,11}_moe_g32`,
`cumulative_*` sharded-norm/DRAM/L1/BF16-Sinkhorn/BFP8-cache policies,
`cumulative_bfp8_cache_dense_lofi_c{32,16,8}`, and
`cumulative_attention_bfp4_lofi_c16`. Each result is stored as the matching
`artifacts/candidate_*.json`; every JSON embeds its expanded argv, checkpoint,
shape, PCC, timing, determinism, page-table hash, and strict TTNN config.

The candidate ledger and decisions are in `README.md`. Important cumulative
results were: fused 6.109 ms; correct Sinkhorn 12 at 5.251; BFP4/LoFi expert
geometry winner at 5.177; Sinkhorn 11 at 4.208; initial sharded norms 3.833;
all eligible residual norms sharded at 3.777;
DRAM-sharded dense 3.708; L1 MoE 3.665; BF16 Sinkhorn 3.282; BFP8 dense 3.266;
BFP8 dense LoFi/cache 3.198; 16-core DRAM cap 3.159; and real-weight BFP4/LoFi
attention 3.141 ms. Sinkhorn 10 failed at 0.994011/0.994392 PCC. The initially
invalid 8-core DRAM form was retried with legal block 1 and ran at 3.294 ms.

### Topology A/B controls

Packed attention was compared to a scale-folded, explicitly split real-weight
BFP4/LoFi/16-core path using:

```bash
timeout --signal=TERM --kill-after=30s 600s env PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  DSV4_OPT_PROFILE=cumulative_split_attention_bfp4_lofi_c16 \
  python_env/bin/python -u models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 2 --seq-len 5 --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 50 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/candidate_split_attention_bfp4_lofi_c16_layer2_seq5.json
```

Split passed at PCC 0.998611/0.998207 but took 4.549 ms versus packed
4.234 ms. The first split build exposed a packed compressor-cache guard. It was
fixed by producing the separate compressor/indexer projections and rerun; the
first API error was not used as a rejection.

Packed expert gate/up was compared to separate gate/up with identical
BFP4/LoFi, 8x4, block-16, L1 decode policy:

```bash
timeout --signal=TERM --kill-after=30s 600s env PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  DSV4_OPT_PROFILE=cumulative_split_moe_bfp4_lofi_c16 \
  python_env/bin/python -u models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 0 --seq-len 33 --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 50 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/candidate_split_moe_bfp4_lofi_c16_layer0_seq33.json
```

Split passed at PCC 0.995814/0.995991 but took 3.228 ms versus packed
3.141 ms. The first construction incorrectly assumed layer 0 had compressor
weights; the model-kind guard was fixed and the valid candidate was rerun.

### Final default gates

`DSV4_OPT_PROFILE` was absent for the final runs. Layer 0 used the following
strong repeated-run command:

```bash
timeout --signal=TERM --kill-after=30s 900s env PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  python_env/bin/python -u models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 0 --seq-len 33 --max-context 256 --permute-pages \
  --prefill-warmup-replays 3 --decode-trace-replays 100 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/final_default_layer0_seq33.json
```

It passed at PCC 0.995819/0.995991, 23.297 ms warmed prefill, and
3.139188 ms/token, with bit-deterministic trace replay. The same command form
with layer/sequence `2/5`, `3/129`, and `4/33`, warmup 1, replay 50 produced
`final_default_layer{2,3,4}_*.json` and passed at 4.232, 3.538, and 4.283 ms.
Layer 4 also used `--advancing-decode-steps 3`; logical positions 33--36 wrote
four distinct physical rows and all outputs passed.

Batch 32 used:

```bash
timeout --signal=TERM --kill-after=30s 1200s env PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  python_env/bin/python -u models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 0 --seq-len 1 --max-context 256 --batch-size 32 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 10 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/final_default_layer0_batch32.json
```

The adaptive 12-iteration batch policy passed at 0.996647/0.996147 PCC,
185.842 ms prefill, 102.833 ms decode, deterministic. Batch Sinkhorn 11 had
failed PCC, so the adaptive iteration is required rather than a performance
exception hidden in the harness.

## 2026-08-22: context and non-aligned gates

Each representative full-context oracle used this exact command form with
`layer` in 0, 2, 3, and 4:

```bash
timeout --signal=TERM --kill-after=30s 900s env PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  python_env/bin/python -u models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_full_context_oracle.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer "$layer" --max-context 1048576 --trace-replays 3 \
  --artifact-json "models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/full_context_oracle_layer${layer}.json"
```

All decode at position 1,048,575, use reverse page tables, verify exact
quantized physical cache samples, and are deterministic. Independent gathered
attention PCC is 0.999993, 0.999993, 0.999873, and 0.999777 respectively. HCA
validates 8,320 selected rows with a 1,024-row internal gather chunk.

The final long non-aligned prefill used:

```bash
timeout --signal=TERM --kill-after=30s 1200s env PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  python_env/bin/python -u models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_long_context_oracle.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 8161 --max-context 8192 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/long_context_oracle_layer4_seq8161.json
```

It completed in 19.794 seconds with nonzero deterministic BF16 input, reverse
page tables, 0.999930 last-chunk attention PCC, and exact local, compressed,
and indexer physical samples. The aligned 8,192 capacity run completed in
22.043 seconds. `doc/context_contract.json` now records this optimized policy,
BFP8 cache, 8,192 measured prefill, million-token decode, and all exact
artifacts. The 16,384 probe reached its 900-second host graph-preparation bound;
live triage found idle healthy devices and no running/stalled op, so it is not
misreported as a device-capacity failure.

## 2026-08-22: final profiler, advice, and watcher

For each layer, the exact profiler command and all hashes are in
`tracy/layer{0,2,3,4}/provenance.json`. The layer-0 inner command was:

```bash
TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
PYTHONPATH=build_Release python_env/bin/python -m tracy -r -p -v \
--check-exit-code --dump-device-data-mid-run --disable-device-data-push-to-tracy \
--op-support-count 4000 -o "$PROF_DIR" \
models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
--checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
--layer 0 --seq-len 33 --max-context 256 --prefill-warmup-replays 1 \
--decode-trace-replays 1 --skip-reference --flush-device-profiler
```

Layers 2, 3, and 4 used the identical command with the layer number changed and
without `-v`. Each phase report used:

```bash
python_env/bin/tt-perf-report ops.csv --start-signpost PHASE \
  --end-signpost PHASE_END --active-experts 6 --no-host-ops --no-summary \
  --no-color --csv PHASE_perf_report.csv
```

`PHASE` was replaced by `PERF_PREFILL` and `PERF_DECODE`. Final BFP4 profiler
device times are 3.075, 4.109, 3.475, and 4.156 ms. The non-profiled final
default numbers are used for end-to-end headlines because profiler overhead
raises host timings. The CSV rows prove the selected BFP4/LoFi expert and
attention policy, active 6/256 execution, block/subblock geometry, L1 input,
DRAM-sharded projections, SDPA, and lack of host fallback or generic reshard.
All actionable advice and measured dispositions are summarized in `README.md`.

Watcher was deliberately a separate run:

```bash
timeout --signal=TERM --kill-after=30s 900s env PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  TT_METAL_WATCHER=10 TT_METAL_WATCHER_APPEND=0 \
  python_env/bin/python -u models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 2 --skip-reference \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/watcher_layer4.json
```

The 3,296-line log has no assert/error/warning/NoC-stall/hang/deadlock/sanitizer
signature. Devices 0--3 detached at 51.406 seconds; final
`timeout 60 tt-smi -ls --local` listed all four p300c devices. Raw temporary
profiler directories were moved with `gio trash` only after the compact CSV,
text, compressed raw ops, runner metrics, and provenance were retained; this
cleanup is recoverable.

Two superseded pre-BFP4 artifacts with `final_default` names were also moved to
the desktop trash after the BFP4 default reruns. The context contract now
points to `artifacts/final_default_layer4_seq33.json`, whose recorded command
includes three advancing decode steps, and the final batch-32 artifact is
`artifacts/final_default_layer0_batch32.json`. This cleanup is recoverable and
prevents stale policy evidence from masquerading as the delivered default.

## Pre-remediation handoff records (superseded)

- Checkout base: `9817c76d18633d402f72f580eddee481c40daf08`.
- Completed fused-decoder checkpoint: `c2a825d4e3`.
- Final local verification command:

  ```bash
  env DEEPSEEK_V4_FLASH_CHECKPOINT=/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
    python_env/bin/python -m pytest -q \
    models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests
  ```

  Result: 42 passed, 3 skipped in 9.14 seconds. The skips are the inherited
  `RUN_DEEPSEEK_V4_FLASH_DEVICE_TESTS=1` primitive opt-in; real-weight optimized
  device gates, oracles, Tracy, repeats, and watcher were executed separately
  and are not skipped. `compileall`, JSON parsing for the context/provenance
  files, and `git diff --check` also passed.
- Ruff is not installed in the checkout (`python_env/bin/python -m ruff`
  returned `No module named ruff`; no `ruff` executable exists), so Ruff was
  not reported as a pass. Available compile/test/diff gates were used instead.
- No commit was made at this checkpoint. The first independent stage review
  returned `more-work-needed`; the remediation and frozen evidence follow.

## 2026-08-22: stage-review remediation and frozen final source

The first independent stage review returned `more-work-needed`. Its concrete
findings were: precision-lock the BFP4 dense geometry sweep; tune the dominant
grouped O-A and shared-expert rows; add a layer-0 pack-two control; try
large-prefill and persistent-shard candidates; make Sinkhorn depend on active
batch rather than capacity; regenerate valid human-readable reports and
same-run accounting; and bind every artifact to the final source. All earlier
`final_default_*` and profiler claims above are therefore chronological
pre-remediation evidence, not the delivered result.

### Remediation candidate command

Candidates were serialized after a bounded `tt-smi -r` and
`tt-smi -ls --local`. The common command was:

```bash
timeout --signal=TERM --kill-after=30s 900s env \
  PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  DSV4_OPT_PROFILE="$profile" \
  python_env/bin/python -u \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer "$layer" --seq-len "$seq" --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 50 \
  --artifact-json "$artifact"
```

Completed profiles and evidence:

| Profile or exact candidate | Warm prefill | Traced decode | Action |
|---|---:|---:|---|
| `cumulative_attention_bfp4_lofi_c32` | 23.432 ms | 3.181857 ms | reject |
| `cumulative_attention_bfp4_lofi_c8_b16` | 23.622 ms | 3.137870 ms | BFP4 geometry winner |
| `cumulative_attention_bfp4_lofi_c8_b8` | 23.490 ms | 3.142296 ms | reject |
| `cumulative_attention_bfp4_lofi_c8_b1` | 23.525 ms | 3.291814 ms | reject legal retry |
| `cumulative_bfp4_grouped_dram_b16` | 23.545 ms | 2.756459 ms | retain |
| grouped block32 | 23.979 ms before compile | failed | exact L1 CB 2,077,696 > 1,572,864 B; block64/128 monotonic-infeasible |
| `cumulative_bfp4_c8_grouped_b16` | 23.443 ms | 2.754120 ms | tuned split attention control |
| `..._pack2` | 23.992 ms | 2.704225 ms | retain layer-0 Q-A/KV pack |
| `..._qcarry` | 23.391 ms | 2.702068 ms | retain phase-local local/HCA Q carry |
| `..._prefill_moe_l1` | 22.099 ms | 2.700050 ms | retain L1 prefill MoE |
| `..._shared_dram` | 21.997 ms | 2.649028 ms | retain shared DRAM sharding |
| explicit prefill 2D legal block2 retry | 23.689 ms | 2.701677 ms | reject versus matched 23.391 ms prefill |
| broad L1 carry | 23.740 ms | 3.257172 ms | reject |
| final-policy mHC L1 | 22.300 ms | 3.151800 ms | reject versus 2.647 ms |
| final-policy FFN/router L1 | 22.096 ms | 2.696395 ms | reject |
| layer-3 N=2,560 interleaved control | 23.792 ms | 3.152116 ms | control |
| layer-3 N=2,560 DRAM-sharded | 23.794 ms | 3.094560 ms | retain |

The first explicit large-prefill Q-B form used block16 and exceeded per-core
L1 (about 2.80 MiB versus 1.50 MiB). It was adapted to block2 and completed;
the valid whole-layer result lost. CSA's first c8/block16 and phase-local Q
carry forms also exposed full-grid circular-buffer conflicts. They were not
rejected on first errors: c16/block8 and non-retained-Q forms were rerun and
passed. Layer-2 final PCC is 0.998591/0.998248. These retries close the
large-prefill/config and first-error requirements.

Shared expert DRAM sharding initially reached an invalid prefill default-linear
contract with a sharded weight. The candidate was adapted to the L1 prefill
composite and then completed at 2.649028 ms. Grouped O-A fell from 460.578 us
to 62.923 us; layer-0 split ingress from about 115.1 to 66.316 us; shared
expert from about 110.3 to 52.829 us; and layer-3 ingress from 82.811 to
22.156 us in the frozen final profiler.

The active-batch bug was fixed by selecting Sinkhorn iterations from the active
logical batch on each call. The added `--max-batch-capacity` runner control
constructed capacity 32 with active batch 1 and passed at PCC
0.995822/0.996002, 2.647718 ms, and deterministic replay. Batch 32 remains on
12 iterations and passes at 0.996640/0.996127 and 86.811063 ms.

The indexed sparse invariant was closed without an invalid timing trial:
`sparse_matmul_device_operation.cpp:263-268` fatal-rejects `indices` plus
`nnz`, and the indexed factory line 292 uses `num_active`. The exact UINT16
top-6 stick therefore executes six iterations; implementation comments and a
static test record this contract.

### Frozen final correctness and context commands

Final representative gates omitted `DSV4_OPT_PROFILE` and used three warmups
and 100 traced replays. The layer-0 command was:

```bash
timeout --signal=TERM --kill-after=30s 900s env \
  PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  python_env/bin/python -u \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 0 --seq-len 33 --max-context 256 --permute-pages \
  --prefill-warmup-replays 3 --decode-trace-replays 100 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/final_remediated_layer0_seq33.json
```

Layers 0/2/3/4 passed at PCC 0.995822/0.996002,
0.998591/0.998248, 0.997093/0.998525, and 0.997808/0.999096. Warm
prefill/traced decode were 21.690/2.647417, 9.384/3.793984,
74.029/3.038155, and 25.314/3.844774 ms. Layer 4 used three advancing
decode steps and verified distinct reverse-mapped cache rows.

All four final-source full-context commands used:

```bash
timeout --signal=TERM --kill-after=30s 1200s env \
  PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  python_env/bin/python -u \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_full_context_oracle.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer "$layer" --max-context 1048576 --trace-replays 10 \
  --artifact-json "models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/final_remediated_full_context_layer${layer}.json"
```

They passed at attention PCC 0.999992414, 0.999993481, 0.999878953,
and 0.999777110, with exact physical cache samples and deterministic replay.
The final non-aligned S=8,161 oracle completed in 17.378 s at PCC 0.999930083.
The final aligned S=8,192 capacity gate used the optimized runner with
`--skip-reference --device-zero-input` and completed in 17.109 s. The public
8,192-prefill/1,048,576-decode contract is unchanged and now points only at
final-source evidence.

### Frozen final profiler and reports

Source SHA-256 is
`ed9583f6ebaaa72cc19e9c00820014f6a09cbef75f4fd3d1364241b4738c171c`;
runner SHA-256 is
`f50f4c1e0c2515ae27c29cd9e4d5ac9c819ddfa0c8386337e883a47ef5f02091`.
Each layer used the exact command in its `provenance.json`; the layer-0 form
was:

```bash
PYTHONPATH=build_Release \
TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
python_env/bin/python -m tracy -r -p -v --check-exit-code \
  --dump-device-data-mid-run --disable-device-data-push-to-tracy \
  --op-support-count 5000 -o "$PROF_DIR" \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 0 --seq-len 33 --max-context 256 --prefill-warmup-replays 1 \
  --decode-trace-replays 1 --skip-reference --flush-device-profiler \
  --artifact-json "$PROF_DIR/runner_metrics.json"
```

Human tables and CSVs were generated separately, with advice enabled:

```bash
python_env/bin/tt-perf-report <(xzcat ops.csv.xz) \
  --start-signpost PERF_DECODE --end-signpost PERF_DECODE_END \
  --active-experts 6 --no-host-ops --no-summary --no-color \
  > decode_perf_report.txt

python_env/bin/tt-perf-report <(xzcat ops.csv.xz) \
  --start-signpost PERF_DECODE --end-signpost PERF_DECODE_END \
  --active-experts 6 --no-host-ops --no-summary --no-color \
  --csv decode_perf_report.csv > decode_perf_report.console.log
```

Prefill replaces `DECODE` with `PREFILL`. The final component accounting is:

| Layer | Prefill kernel/gap/window/e2e/residual ms | Decode kernel/gap/window/e2e/residual ms |
|---|---:|---:|
| 0 | 19.293/3.495/22.788/23.134/0.347 | 2.593/0.311/2.904/2.965/0.061 |
| 2 | 21.688/6.056/27.745/28.150/0.406 | 3.671/0.462/4.132/4.181/0.048 |
| 3 | 19.391/3.764/23.155/23.481/0.325 | 2.963/0.382/3.345/3.404/0.059 |
| 4 | 21.818/5.851/27.669/28.021/0.353 | 3.724/0.462/4.186/4.242/0.056 |

Compared with the prior correct captures, final prefill kernel sums improve
7.23/6.47/7.27/6.21 percent and decode improves
15.68/10.67/14.72/10.38 percent. Raw files contain only device ops plus four
signposts, no host/fallback/CCL/reshard rows. Remaining I2S/S2I and
tilize/untilize rows are itemized and dispositioned in `README.md`.

The temporary multi-gigabyte profiler directories were moved with `gio trash`
only after `ops.csv.xz`, both human tables, both CSVs/console logs,
`runner_metrics.json`, and exact provenance hashes were retained. Cleanup is
recoverable.

### Frozen final watcher and verification

Watcher was separate from profiler:

```bash
timeout --signal=TERM --kill-after=30s 900s env \
  PYTHONPATH=build_Release \
  TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
  TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
  TT_METAL_WATCHER=10 TT_METAL_WATCHER_APPEND=0 \
  python_env/bin/python -u \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_optimized_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 2 --skip-reference \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/optimized_decoder/artifacts/final_remediated_watcher_layer4.json
```

The 6,592-line compressed watcher log has zero suspicious signatures; output
is deterministic and the mesh closes. Final device listing shows all four
p300c boards. `watcher/layer4/provenance.json` binds the log, console, runner,
artifact, and source hashes. The superseded 3,296-line watcher/inspector
subtree from the pre-remediation source was moved with `gio trash`; this
recoverable cleanup prevents it from being mistaken for final evidence.

Static optimized-path tests passed 8/8. `compileall`, JSON parsing, and
`git diff --check` passed. The broader model tests passed 44 with three
inherited hardware-opt-in skips; device correctness, profiler, context,
repeated-run, and watcher gates were run explicitly rather than counted as
those skips. Ruff is unavailable and is not reported as a pass.

## 2026-08-22: independent final stage review

A fresh xhigh, read-only `$stage-review` rereview inspected the original goal,
all optimize/device-usage requirements, final source/tests/docs, real-weight
candidate artifacts, four representative profiler captures and hashes,
context oracles, and the separate watcher evidence. Verdict: `clean-pass`.
Required work: none. Hard-check gaps: none. The reviewer confirmed that the
remaining superseded `final_default_*` files are historical only and that all
closure references consistently select `final_remediated_*` artifacts.

## 2026-08-22: local checkpoints

- Repository starting point: `9817c76d18`.
- Completed fused-decoder checkpoint: `c2a825d4e3`.
- Optimized-decoder implementation, tests, contract, and frozen evidence:
  `bbb5d3812c9633ac31e7c6c95ccfa30bde3e1691`.
- No commits were pushed.
