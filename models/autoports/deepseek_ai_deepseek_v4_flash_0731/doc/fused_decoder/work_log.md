# Fused decoder work log

## Scope and starting point

- Date: 2026-08-22 UTC.
- Model: `deepseek-ai/DeepSeek-V4-Flash-0731`.
- Starting repository commit: `7f01175b8174604ab8905ea2bc93558a672a39dc`.
- Base tt-metal commit: `faed88c379101717ce16b9f0ca3acbcf1597b285`.
- Functional decoder commit: `91ff2840c7`.
- Functional evidence commit: `7f01175b81`.
- Checkpoint: `/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731`.
- Hardware: local 2×2 p300c parent, carved 1×1 submesh, Blackhole, 110 worker cores on the measured chip.
- Scope was limited to `tt/fused_decoder.py`, its tests/runners, and fused/context documentation. No optimized-decoder, multichip, full-model, vLLM, or serving files were started.

The selected graph-fusing skill was followed in its required order: dedicated ops, structural graph rewrites, then adjacent-op folding; after every keep/reject decision the graph and candidate list were rescanned. The tt-device-usage skill governed health checks, reset/recovery, watcher/profiler separation, serialization, and teardown.

## Device handling

Before every fresh hardware process:

```bash
timeout 180 tt-smi -r all
timeout 60 tt-smi -ls --local
```

All hardware processes were serialized. Each runner releases traces, quiesces the 2×2 parent, and closes it. The first resumed-stage open hit a recoverable ERISC initialization timeout after prior functional work; resetting all four devices restored discovery. No later gate hung. Final telemetry reported all four local devices healthy and AICLK 800 MHz.

Watcher and Tracy were never enabled together. The watcher-only final command was:

```bash
TT_METAL_WATCHER=10 \
TT_METAL_LOGS_PATH=models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/watcher/layer4 \
TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
PYTHONPATH=build_Release \
python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 \
  --prefill-warmup-replays 1 --decode-trace-replays 2 \
  --skip-reference \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/artifacts/watcher_layer4.json
```

It exited zero. The 6,638-line log has clean device 0–3 detaches and no suspicious fault signature. It is losslessly retained at `watcher/layer4/generated/watcher/watcher.log.xz`.

## Baseline graph and measurements

The functional runtime graph was enumerated from its source and sequence-33 `tt-perf-report` reports. Its dominant repeated subgraphs were:

1. device page arithmetic before every cache embedding;
2. explicit gathered decode attention and interleaved RoPE math;
3. independent linears sharing attention/compressor inputs;
4. duplicate compressor projections during cache fill;
5. separate compressor KV/score histories and separate CSA attention/index histories;
6. mHC scale/add/sigmoid/reduction and post transpose/multiply/add chains;
7. routed and shared MoE gate/up as separate projections;
8. standalone SwiGLU activation and routed multiply-plus-sum.

Functional sequence-33 profiler baselines were:

| Layer | Prefill ops / device us | Decode ops / device us | Warmed prefill | Traced decode |
|---:|---:|---:|---:|---:|
| 0 | 1,446 / 136,931.157 | 573 / 12,125.745 | 141.469 ms | 13.133 ms |
| 2 | 1,699 / 141,878.690 | 825 / 14,728.368 | 146.748 ms | 16.152 ms |
| 3 | 1,463 / 137,492.113 | 683 / 13,074.533 | 141.834 ms | 14.271 ms |
| 4 | 1,704 / 142,033.802 | 828 / 14,806.960 | 146.836 ms | 16.251 ms |

## Candidate iteration

Every real-device candidate used the checkpoint above, warmed prefill, captured/replayed decode, and PCC validation. The artifacts preserve exact commands and raw values.

### Dedicated ops and structural layout

- Exact int32 logical-row LUT gather: `candidate_row_lut_layer0_seq33.json`, 12.260 ms decode, kept.
- Sink-aware dedicated decode SDPA: `candidate_sdpa_layer0_seq33.json`, 12.223 ms, kept.
- Interleaved Llama RoPE: `candidate_rope_layer0_seq33.json`, 11.859 ms, kept.
- Prefill concatenate/decode concat heads: `candidate_concat_heads_layer0_seq33.json`, 12.008 ms, rejected.
- Grouped rank-5 permute rewrite: `candidate_group_permute_layer0_seq33.json`, 11.864 ms, rejected as slower than 11.859 ms.
- Decode create-Q-heads: `candidate_create_q_heads_layer0_seq33.json`, 12.442 ms, rejected.

### Shared-LHS projections and cache state

- Compressor projection reuse: `candidate_projection_reuse_layer2_seq33.json`, 14.437 ms, kept.
- Packed attention/compressor/index projections: `candidate_shared_lhs_layer2_seq33.json`; the first 720 ms prefill exposed device allocation fragmentation, not graph time.
- Deallocated superseded source weights: `candidate_shared_lhs_deallocated_layer2_seq33.json`, prefill returned to 144.903 ms and decode 14.052 ms, kept.
- Packed CSA Q-B/index-Q: `candidate_csa_packed_qr_layer2_seq33.json`, 14.010 ms, kept.
- Packed attention compressor history: `candidate_packed_compressor_cache_layer2_seq33.json`, 7.478 ms, kept.
- Single packed CSA attention/index history: `candidate_csa_single_history_layer2_seq33.json`, 7.391 ms, kept.

### mHC and MoE

- mHC post placement/residual `addcmul`: `candidate_mhc_addcmul_layer0_seq33.json`, 7.129 ms, kept.
- Routed/shared gate-up packing: `candidate_moe_gate_up_layer0_seq33.json`, 6.239 ms, kept.
- Direct host packing to avoid temporary device fragmentation: `candidate_moe_direct_packed_layer0_seq33.json`, 6.242 ms, kept for memory stability.
- SiLU folded into binary multiply: `candidate_swiglu_binary_layer0_seq33.json`, 6.232 ms, kept.
- mHC stream collapse via matmul: `candidate_hc_collapse_matmul_layer0_seq33.json`, apparently passed layer 0 at 6.198 ms.
- Cross-kind validation disproved that collapse: layer 2, sequence 5 decode PCC was 0.988779955, below 0.995, with max absolute error 0.8125. `artifacts/rejected_hc_collapse_layer2_seq5.json` records the command and source-log event. Exact FP32 `mul` plus `sum` was restored.
- Sigmoid consumer fusion, post transpose fold, routed top-k matmul contraction, static mHC scale/bias folding, and CSA index-scale folding were kept after the restored exact collapse passed every final layer-kind gate. Their candidate artifacts are `candidate_hc_sigmoid_fold*`, `candidate_hc_transpose_fold*`, `candidate_routed_reduce_matmul*`, `candidate_hc_linear_scale_bias_fold*`, and `candidate_csa_index_scale_fold*`.
- `candidate_prefill_singleton_permute_fold_layer0_seq33.json` measured 56.652 ms prefill versus an immediate 56.378 ms control, so it was reverted.

The apparent near-8K successes and the 8,040 matmul failure were measured while the invalid collapse was active. After exact reduction was restored, a coarse 8,039 probe also failed and only motivated the downward search. They are retained as diagnostics, not contract evidence. A fresh adjacent search on the exact final graph found the authoritative boundary at 6,616 pass and 6,617 fail.

The final source beats the best prior correct candidate at identical shapes:

- layer 0 final: 6.109 ms versus the valid pre-collapse 6.232 ms SwiGLU candidate;
- layer 2 sequence 33 final: 7.277 ms (`final_layer2_permuted_seq33.json`) versus the valid 7.391 ms single-history candidate.

## Final correctness gates

All final real-layer gates used:

```bash
TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
PYTHONPATH=build_Release \
python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer L --seq-len S --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays N \
  --artifact-json ARTIFACT
```

| Layer / shape | Prefill PCC | Decode PCC | Warmed prefill | Traced decode | Replay evidence | Artifact |
|---|---:|---:|---:|---:|---|---|
| 0, B1 S33 | 0.999326 | 0.999767 | 56.474 ms | 6.109 ms | 100 deterministic | `final_layer0_permuted_seq33.json` |
| 2, B1 S5 | 0.999261 | 0.997466 | 17.447 ms | 7.275 ms | 20 deterministic | `final_layer2_permuted_seq5.json` |
| 2, B1 S33 | 0.998795 | 0.999496 | 60.312 ms | 7.277 ms | 20 deterministic | `final_layer2_permuted_seq33.json` |
| 3, B1 S129 | 0.998911 | 0.999160 | 202.382 ms | 6.504 ms | 50 deterministic | `final_layer3_permuted_seq129.json` |
| 4, B1 S33 | 0.998589 | 0.999726 | 60.267 ms | 7.330 ms | 100 deterministic plus positions 34–37 | `final_layer4_permuted_advancing_seq33.json` |
| 4, B2 S5 | 0.998474 | 0.996922 | 29.389 ms | 14.664 ms | 20 deterministic | `final_layer4_batch2_seq5.json` |
| 0, B32 S1 | 0.998777 | 0.998463 | 225.679 ms | 195.328 ms | 10 deterministic | `final_layer0_batch32_seq1.json` |

Functional-to-fused PCC deltas and explanations are in `README.md`. The largest delta, -0.001351 for layer-2 sequence-5 decode, remains above the acceptance bar and is covered by full-context and repeated-run evidence.

## Context contract

Full-context commands used the fused-only wrapper:

```bash
PYTHONPATH=build_Release python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_full_context_oracle.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer L --max-context 1048576 --trace-replays 3 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/artifacts/full_context_oracle_layerL.json
```

Layers 0/2/3/4 passed at attention PCC 0.999992427 / 0.999962785 / 0.999858640 / 0.999758054. Every oracle populated the rows consumed at position 1,048,575 through reverse page tables, verified exact physical samples, produced finite output, and replayed deterministically three times.

The first full-context fused attempt exposed TTNN gather circular-buffer sizing: a one-million-row LUT requested 4.31 MiB on one 1.5 MiB-L1 core. The fix uses row-LUT gather through 262,144 rows and exact device page-table arithmetic for larger caches. Refreshed oracles all passed; there is no host fallback.

The long non-aligned command was:

```bash
PYTHONPATH=build_Release python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_long_context_oracle.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 6561 --max-context 1048576 \
  --artifact-json models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/artifacts/long_context_oracle_layer4_seq6561.json
```

It passed a nonzero deterministic BF16 input, exact reverse-paged local/compressed/index samples, finite output, and last-chunk attention PCC 0.999940919 in 21.178 s.

Final capacity search used device-zero input, full caches, and exact final source. `final_capacity_probe_layer4_seq6616.json` fits and completes in 31.339 s; it is capacity evidence rather than a PCC/reference run. Nonzero long-context correctness is established separately at 6,561. `final_capacity_layer4_seq6617.json` fails in the exact mHC reduction because it needs 433,651,712 bytes per bank while the largest contiguous block is 424,201,600 bytes. `doc/context_contract.json` was updated from functional prefill 6,592 to fused prefill 6,616; decode stays 1,048,576.

## Final profiler evidence

For each layer 0, 2, 3, and 4, after a fresh reset:

```bash
TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto \
PYTHONPATH=build_Release \
python_env/bin/python -m tracy -r -p -v --check-exit-code \
  --dump-device-data-mid-run --disable-device-data-push-to-tracy \
  --op-support-count 4000 -o TRACE_DIR \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer L --seq-len 33 --max-context 256 \
  --prefill-warmup-replays 1 --decode-trace-replays 1 \
  --skip-reference --flush-device-profiler --artifact-json TRACE_DIR/runner_metrics.json
```

The merged operations CSV was compared byte-for-byte with the generated report, compressed losslessly as `ops.csv.xz`, and tested with `xz -t`. Duplicate multi-gigabyte runtime copies were moved to recoverable trash only after reports succeeded.

`tt-perf-report==1.2.8` commands:

```bash
python_env/bin/tt-perf-report ops.csv \
  --start-signpost PERF_PREFILL --end-signpost PERF_PREFILL_END \
  --active-experts 6 --no-host-ops --no-summary --no-color \
  --csv prefill_perf_report.csv

python_env/bin/tt-perf-report ops.csv \
  --start-signpost PERF_DECODE --end-signpost PERF_DECODE_END \
  --active-experts 6 --no-host-ops --no-summary --no-color \
  --csv decode_perf_report.csv
```

| Layer | Fused prefill ops / us | Fused decode ops / us | Prefill layout ops | Decode layout ops | Required decode interleaved→sharded | Host/fallback/generic reshard |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,208 / 53,738.479 | 457 / 6,046.900 | 275 | 15 | 1 | 0 |
| 2 | 1,394 / 56,108.139 | 605 / 7,154.836 | 305 | 44 | 4 | 0 |
| 3 | 1,225 / 53,790.991 | 531 / 6,440.294 | 275 | 24 | 3 | 0 |
| 4 | 1,399 / 56,209.586 | 608 / 7,215.445 | 303 | 43 | 4 | 0 |

The remaining layout rows are TTNN-internal sparse dispatch, embedding/gather, slice, and typecast contracts. The interleaved-to-sharded rows are the mandatory L1 height-sharded input to `paged_update_cache`. Head/layout candidates were slower. No graph-level avoidable round-trip remains.

The profiler also records a mixed compute policy. Packed attention/Q and remaining dense projections that do not pass an explicit configuration use TTNN's default HiFi2 BF16×BF16 matmul policy: prefill/decode counts are 5/5 for layer 0, 7/6 for layer 2, 4/4 for layer 3, and 7/6 for layer 4, consuming 1,039.872/932.137 us, 1,240.539/1,066.178 us, 974.702/898.868 us, and 1,235.643/1,063.063 us respectively. Explicit fused calls use the measured HiFi4 BF16×BF16 dense, BF16×BFP8 dense and sparse, and FP32×FP32 dense families. This corrects the earlier broad description of the runtime as uniformly HiFi4; per-family counts and device times are recorded in each `provenance.json`.

Exact reports and provenance are in `tracy/layer{0,2,3,4}/`.

## Static validation

```bash
PYTHONPATH=build_Release python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_fused_decoder.py
```

Result: 12 passed in 2.02 s. Nanobind printed known binding shutdown leak diagnostics after pytest completed; exit status was zero and no test failed. The final test version walks the complete inherited-plus-overridden runtime call graph from both public entrypoints and the fused MoE.

Additional final validation includes JSON parsing, `py_compile`, `git diff --check`, lossless archive tests, artifact/contract cross-checks, and stage review. The final review verdict and local commit SHA(s) are appended below after review.

## Limitations and decisions left for later stages

- Exact single-chip prefill is physically limited to 6,616 tokens by DRAM scratch allocation. It is not reduced from the functional contract; fusion increases it by 24 tokens.
- Full 1,048,576-token decode is preserved.
- Batch lanes remain serialized to preserve the functional cache-isolation contract.
- HCA retains verified 1,024-row gather chunks because Blackhole's 8,192-index row-major multi-core gather corrupts rows.
- No work from optimized-decoder, multichip-decoder, full-model, or vLLM has been pulled into this stage.

## Review and commits

- Stage review: `clean-pass`; see `stage_review.md` for the independent rereview and remediation verification.
- Local fused-stage implementation/evidence commit: `c2a825d4e323bd2b2130857cc6faac4c17d115ec`; never pushed.
