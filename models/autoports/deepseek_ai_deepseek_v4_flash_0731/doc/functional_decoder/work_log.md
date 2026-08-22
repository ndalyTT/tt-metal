# Functional-decoder work log

## 2026-08-21–22: architecture and implementation

- Validated the official checkpoint config rather than constructing a toy config: H=4096, 43 backbone layers, 64/1 Q/KV heads, D=512, RoPE=64, mHC=4 with 20 Sinkhorn iterations, 256 top-6 routed experts plus one shared expert, layers 0–2 hash-routed, and the exact `0,0,4,128,...,4` attention schedule.
- Added strict FP8/FP4 checkpoint dequantization and a reference-state adapter to the repository HF-compatible V4 decoder. DSpARK/MTP tensors outside the 43-layer backbone remain excluded.
- Implemented `FunctionalDecoder` with one-time weight conversion, YaRN RoPE, FP32 mHC internal math, paged local/compressed/indexer caches, tensor current positions, ratio-4/128 compressor state, attention sinks, exact grouped output projection, hash/learned routing, and active-expert `ttnn.sparse_matmul` MoE.
- Replaced fused SDPA in the final runtime with explicit gathered QK, sink-aware softmax, and PV matmuls after fused-kernel PCC was insufficient. Fixed CSA guard-index sanitization and a full-context index-mask bug by using rank-4 ordinal/count broadcasting rather than materializing a 32×context repeat that exceeded L1.
- Added shared-weight, private-cache batch lanes. Batch-2 learned-CSA and batch-32 traced sliding/hash later passed against HF.

## Correctness gates

Real checkpoint commands used `tools/run_real_layer_gate.py` with representative layers 0, 2, 3, and 4. Final artifacts:

| Artifact | Result |
|---|---|
| `artifacts/real_layer0_seq33.json` | prefill 0.999551; decode 0.999908; 20 deterministic replays |
| `artifacts/real_layer2_seq5.json` | prefill 0.999732; decode 0.998817; 20 deterministic replays |
| `artifacts/real_layer3_seq129.json` | prefill 0.999139; decode 0.999326; crosses the 128-token window boundary |
| `artifacts/real_layer4_permuted_advancing_seq33.json` | reverse-paged prefill 0.998804; decode 0.999872; positions 34–37 all pass (minimum 0.996832) with distinct physical writes |
| `artifacts/real_layer4_batch2_seq5.json` | batched prefill 0.998647; batched decode 0.998342 |
| `artifacts/real_layer0_batch32_seq1.json` | batch-32 prefill 0.999574; decode 0.999620; one captured trace |
| `artifacts/real_layer0_seq32.json` | exact page boundary: prefill 0.999551; decode 0.999932; reverse page map |
| `artifacts/real_layer0_seq128.json` | exact window boundary: prefill 0.999681; decode 0.999833; reverse page map |

Every measured PCC exceeds 0.995. Real tensor statistics are in `artifacts/real_weight_stats.json` (24/34/28/34 uploaded tensors for representative layers 0/2/3/4).

The final host suite command passed 24/24. The final hardware primitive suite command, with `RUN_DEEPSEEK_V4_FLASH_DEVICE_TESTS=1`, passed 3/3: permuted paged gather plus tensor-position update, sink-aware attention/determinism, and active-expert sparse MoE/determinism.

## Context capacity

Full-context decoder construction, populated-cache oracle, and last-position traced replay passed for every representative layer kind:

| Layer | Resident DRAM after build | Gathered attention rows | Oracle PCC |
|---:|---:|---:|---:|
| 0 | 8,514,039,808 B | 128 | 0.999998246 |
| 2 | 14,580,401,152 B | 640 | 0.999996381 |
| 3 | 10,807,648,256 B | 8,320 | 0.999996977 |
| 4 | 14,572,192,768 B | 640 | 0.999996342 |

Artifacts are `full_context_oracle_layer{0,2,3,4}.json`; all used `max_context=1_048_576`, device position 1,048,575, reverse local/compressed page maps, deterministic populated caches, exact physical samples, an independent Torch gathered-attention oracle, and three deterministic trace replays. The older `full_context_layer*.json` files are retained only as construction diagnostics.

The 6,561-token learned-CSA long run was repeated with nonzero deterministic input, full-context caches, and reverse page maps. `long_context_oracle_layer4_seq6561.json` records finite output, attention PCC 0.999997223, and exact local/compressed/indexer cache samples.

For prefill, the advertised logical BF16 `[1, 1_048_576, 4, 4096]` input is 34,359,738,368 B. The tested 256 MiB trace-region device exposes 33,910,295,552 usable bytes, so the input alone is already 449,442,816 B too large. A full learned-CSA layer with full advertised caches was then capacity-probed through the complete decoder. Runs at 4,097, 6,145, 6,337, 6,497, 6,561, and 6,592 completed. The immediately adjacent 6,593 run failed at the second mHC reduction with an allocator TT_FATAL: 432,078,848 B required per bank versus a 431,741,696 B largest free block. This makes 6,592 the largest actual full prefill for the recorded construction, not an estimate. Intermediate larger failures were diagnostic only; the durable boundary pair is `long_prefill_layer4_seq6592.json` and `long_prefill_layer4_seq6593.json`.

One diagnostic `trace_region_size=0` run at 7,041 also failed because the changed allocator map left a smaller contiguous block. The supported contract therefore fixes the measured 256 MiB reservation used by batch-32 trace capture.

## HCA AutoFix

- The first full-context HCA attempt exposed non-finite decode output. AutoDebug plus isolated hardware probes separated two defects.
- The primary corruption was upstream of softmax: `_cache_rows` issued an 8,192-index row-major page-table gather that selected `RmSingleRowMultiCore` on Blackhole. The monolithic result was finite but had 1,550 wrong rows. Eight 1,024-row lookups followed by TTNN concat were bit-exact. Production now uses the bounded strategy only for the HCA full compressed bank.
- Chunking restored finiteness but the unpersisted intermediate full-output PCC was 0.993365. An identical-logit width-8,321 probe showed default stable softmax PCC 0.998727 and probability row sums 0.920–1.090. Passing the decoder HiFi4/no-approx/FP32-destination compute config raised probability PCC to 0.9999972 and row sums to 0.998–1.001. Production now passes this config explicitly.
- The final layer-3 full-context oracle passes at PCC 0.999996977 with a finite 8,320-row bank. `AUTODEBUG.md` contains the final source/artifact diagnosis; failed distinguishing artifacts remain under `artifacts/autofix_hca_*.json`.

## Profiling

- Installed `tt-perf-report==1.2.8` in `python_env`; no repository dependency file changed.
- The first attempt changed a submesh workload's profiler read to the 2×2 parent and hung before the prefill signpost. AutoTriage captured healthy ARC, watcher, CB, L1, and initial NoC-location checks with call stacks in `cq_realtime_profiler`, profiler push, and dispatch waits. The exact process required scoped termination and a full reset.
- Source inspection showed two harness errors: `ReadMeshDeviceProfilerResults` expands over every device in the passed mesh, and the `MeshDevice` binding requires `quiesce_devices()` before closing a carved parent. The runner now reads the active 1×1 submesh and releases the trace, quiesces the parent, then closes it. `AUTOTRIAGE.md` preserves the diagnosis and live evidence links.
- Fresh combined Tracy runs then exited zero for layers 0, 2, 3, and 4. Host trace tracking and ordinary device profiling ran in the same process, so traced replay rows are correctly ordered between `PERF_DECODE` signposts.

| Layer | Prefill ops | Prefill device us | Decode ops | Decode device us |
|---:|---:|---:|---:|---:|
| 0 | 1,446 | 136,931.157 | 573 | 12,125.745 |
| 2 | 1,699 | 141,878.690 | 825 | 14,728.368 |
| 3 | 1,463 | 137,492.113 | 683 | 13,074.533 |
| 4 | 1,704 | 142,033.802 | 828 | 14,806.960 |

- `tracy/layer{0,2,3,4}` retains the merged signposted raw operations CSV losslessly as `ops.csv.xz`, filtered reports, runner metrics, and exact provenance. Duplicate multi-gigabyte profiler runtime copies were moved to recoverable trash after successful post-processing. SparseMatmul rows use `--active-experts 6` and filtered reports use `--no-host-ops`.

## Safety gates and device notes

- The runtime AST call-graph test is clean. `artifacts/fallback_audit_layer4.json` additionally passed with `throw_exception_on_fallback=true` for prefill and a traced decode.
- The final-source watcher run was deliberately separate from profiling: `TT_METAL_WATCHER=10`, unique `TT_METAL_LOGS_PATH`, layer-4 prefill, and two trace replays. `artifacts/watcher_layer4.json` passed and the refreshed 3,296-line watcher log has clean detaches and no suspicious fault pattern.
- Hardware commands were serialized. The true local 2×2 p300c parent was opened using the p150-x4 descriptor, and a 1×1 submesh was created. No `TT_VISIBLE_DEVICES=0` shortcut or single-p150 descriptor was used.
- `tt-smi -r all` was run between main processes because repeated open/close sometimes leaves local Ethernet state stale. Two chips frequently reported AICLK clamped to 800 MHz by max-arbiter index 5; correctness was unaffected, but performance numbers carry that qualification.
- One early full-context CSA run failed because a repeated ordinal mask required an 8.5 MiB L1 circular buffer. The rank-4 broadcast fix eliminated that allocation, after which all four full-context decode gates passed.

## Final verification commands

```bash
DEEPSEEK_V4_FLASH_CHECKPOINT=/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
PYTHONPATH=build_Release python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_config_and_checkpoint.py
# 24 passed

RUN_DEEPSEEK_V4_FLASH_DEVICE_TESTS=1 \
TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
PYTHONPATH=build_Release python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_device_primitives.py
# 3 passed
```

The fresh independent stage review returned `clean-pass` with no required work. The implementation, tests, and evidence tools are committed locally as `91ff2840c7`; the documentation/evidence commit SHA is reported in the final handoff because a commit cannot record its own identity.
