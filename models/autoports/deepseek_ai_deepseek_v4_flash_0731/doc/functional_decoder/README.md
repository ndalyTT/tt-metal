# DeepSeek-V4-Flash-0731 functional decoder

This directory records the correctness-first, single-chip TTNN decoder-layer stage for `deepseek-ai/DeepSeek-V4-Flash-0731`. The implementation is in `tt/functional_decoder.py`; it covers all four meaningful backbone layer kinds, real checkpoint loading, paged prefill/decode, tensor current positions, permuted page tables, batch 1–32, and captured/replayed decode.

## Exact model contract

The implementation rejects reduced toy configs. It uses hidden width 4096, four mHC streams, 43 backbone layers, 64 query heads, one KV head, head width 512 (448 NoPE + 64 RoPE), q/o LoRA rank 1024, eight output groups, 256 routed experts, top-6 routing, one shared expert, MoE width 2048, sqrt-softplus routing, route scale 1.5, and clamped SwiGLU limit 10. Layers 0–2 use hash routing; layers 3–42 use learned routing with selection-only bias. The attention schedule is layers 0–1 sliding, layer 2 ratio-4 CSA, then alternating ratio-128 HCA and ratio-4 CSA through layer 42.

Representative correctness gates are layer 0 (sliding/hash), layer 2 (CSA/hash), layer 3 (HCA/learned), and layer 4 (CSA/learned). DSpARK/MTP slots after the 43-layer backbone are deliberately outside this decoder contract.

## Public API

```python
decoder = FunctionalDecoder.from_state_dict(
    state_dict,
    hf_config=hf_config,
    layer_idx=layer_idx,
    mesh_device=device_1x1,
    max_context=1_048_576,
    max_batch_size=32,
)
plan = decoder.prepare_prefill(seq_len, input_ids, query_chunk_size=32)
prefill_output = decoder.prefill_forward(hidden_streams, plan)
decode_output = decoder.decode_forward(hidden_streams, input_ids, current_pos)
trace = decoder.capture_decode_trace(hidden_streams, input_ids, current_pos)
trace.execute(device_1x1, blocking=True)
trace.release(device_1x1)
```

`from_checkpoint(...)` is the equivalent real-checkpoint boundary. Setup converts weights and uploads RoPE, cache tables, indices, and constants. Runtime `prefill_forward` and `decode_forward` take only TTNN tensors and perform no Torch conversion or host fallback.

Hidden streams use logical `[batch, sequence, 4, 4096]`; decode uses sequence length one. `prepare_prefill` accepts `[batch, sequence]` input IDs and returns independent per-user plans when `max_batch_size > 1`. Each batch lane has private physical paged cache storage while immutable weights are uploaded once and shared. The lane loop is TTNN-only and is captured into one trace.

The cache page size is 32. Prefill uses `paged_fill_cache`; decode uses `paged_update_cache` with tensor current positions. Local, compressed, compressor-history, and CSA indexer state are stored in physical page order and addressed through device page tables. Arbitrary logical lengths are accepted through internal padding and masking.

## Correctness and performance

All results below use real dequantized 0731 weights and real model dimensions. The acceptance threshold is PCC 0.995.

| Layer | Kind | Prompt | Prefill PCC | Decode PCC | Warmed prefill wall | Traced decode wall |
|---:|---|---:|---:|---:|---:|---:|
| 0 | sliding / hash | 33 | 0.999551 | 0.999908 | 140.945 ms | 12.341 ms |
| 2 | CSA / hash | 5 | 0.999732 | 0.998817 | 32.713 ms | 15.092 ms |
| 3 | HCA / learned | 129 | 0.999139 | 0.999326 | 521.753 ms | 13.355 ms |
| 4 | CSA / learned, reverse pages | 33 | 0.998804 | 0.999872 | 145.451 ms | 15.183 ms |

The corresponding JSONs are `artifacts/real_layer0_seq33.json`, `real_layer2_seq5.json`, `real_layer3_seq129.json`, and `real_layer4_permuted_advancing_seq33.json`. Each decode value comes from replay output and repeated replays were bitwise deterministic. The layer-4 gate advances the same trace through positions 34–37 with new device input IDs and current-position tensors; all four outputs pass (minimum PCC 0.996832) and land in distinct reverse-mapped physical cache rows. Real tensor shape/dtype/mean/std statistics for every uploaded tensor are in `artifacts/real_weight_stats.json`.

Exact page/window boundary artifacts are `real_layer0_seq32.json` (0.999551 prefill, 0.999932 decode) and `real_layer0_seq128.json` (0.999681 prefill, 0.999833 decode). Both use a non-identity reverse local page table. Layer 3 crosses the window at 129 tokens and exercises the ratio-128 HCA compressor.

Batch-2 learned-CSA passed at prefill PCC 0.998647 and decode PCC 0.998342 (`artifacts/real_layer4_batch2_seq5.json`). Batch 32 sliding/hash passed at prefill PCC 0.999572 and decode PCC 0.999617 in one captured trace using a 256 MiB trace region (`artifacts/real_layer0_batch32_seq1.json`).

Fresh combined Tracy and `tt-perf-report` evidence covers all four meaningful layer kinds at batch 1, prompt 33, position 33. Every capture used a warmed prefill, a captured/replayed decode, profiler reads on the active 1×1 submesh, and quiesced the carved parent before close.

| Layer | Kind | Prefill ops / device time | Decode ops / device time |
|---:|---|---:|---:|
| 0 | sliding / hash | 1,446 / 136,931.157 us | 573 / 12,125.745 us |
| 2 | CSA / hash | 1,699 / 141,878.690 us | 825 / 14,728.368 us |
| 3 | HCA / learned | 1,463 / 137,492.113 us | 683 / 13,074.533 us |
| 4 | CSA / learned | 1,704 / 142,033.802 us | 828 / 14,806.960 us |

Evidence is under `tracy/layer{0,2,3,4}/`. Each directory retains the merged signposted raw operations CSV losslessly as `ops.csv.xz`, plus filtered prefill/decode CSVs, concise human-readable logs, runner metrics, and `provenance.json` with exact commands, tool version, units, exit status, and the 800 MHz AICLK qualification. The profiler sums are kernel time; the runner JSON wall values include dispatch and synchronization.

## Context capability

The HF config advertises 1,048,576 tokens. Decode retains that full capability. Every representative kind built fully sized physical caches, populated the rows consumed at position 1,048,575 through reverse page tables, checked exact physical cache samples, compared the first synchronized eager gathered-attention result against an independent Torch oracle, and replayed the captured trace three times deterministically.

| Layer | Gathered rows | Attention PCC | Finite output |
|---:|---:|---:|---:|
| 0 | 128 | 0.999998246 | yes |
| 2 | 640 | 0.999996381 | yes |
| 3 | 8,320 | 0.999996977 | yes |
| 4 | 640 | 0.999996342 | yes |

Evidence is `artifacts/full_context_oracle_layer{0,2,3,4}.json`. The earlier `full_context_layer*.json` files are construction diagnostics, not the correctness oracle.

Single-chip prefill is physically limited to 6,592 tokens in the tested 256 MiB trace-region configuration. The complete worst-case learned-CSA layer passed at 6,592 (`artifacts/long_prefill_layer4_seq6592.json`, 41.695 s). The immediately adjacent 6,593-token run failed in the second mHC reduction: it needed 432,078,848 bytes per DRAM bank while the largest free block was 431,741,696 bytes (`artifacts/long_prefill_layer4_seq6593.json`). This is not a runtime/tractability reduction. The advertised logical BF16 input alone is 34,359,738,368 bytes, 449,442,816 bytes larger than usable device DRAM with the trace reservation, before weights, caches, output, or scratch. `../context_contract.json` contains the machine-readable contract and byte evidence.

The complete learned-CSA layer also ran a nonzero 6,561-token input with full 1,048,576-token caches and reverse local/compressed paging. Its last attention chunk passed an independent Torch oracle at PCC 0.999997223, its output was finite, and local/compressed/indexer cache samples were exact (`artifacts/long_context_oracle_layer4_seq6561.json`). Boundary coverage therefore includes 1 and 5, exact tile/page 32 and 33, exact window 128 and 129, long non-divisible 6,561, largest supported 6,592, first rejected 6,593, and full-context decode at the advertised last position.

HCA required two device-path fixes, both preserved with distinguishing evidence. A monolithic 8,192-index row-major page-table gather returned 1,550 wrong rows; eight 1,024-row gathers plus device concat were bit-exact. Separately, the logical-width-8,321 softmax had probability row sums from 0.920 to 1.090 under the default config (PCC 0.998727), while the decoder HiFi4/FP32-destination configuration tightened them to 0.998–1.001 (PCC 0.9999972). The production path uses bounded cache gathers and the explicit decoder compute configuration. See `AUTODEBUG.md`, `artifacts/autofix_hca_gather_probe.json`, and `artifacts/hca_softmax_probe_width8321.json`.

## Safety and fallback gates

`artifacts/fallback_audit_layer4.json` was refreshed on the final source with `TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}'`; both prefill and traced decode passed. `test_runtime_call_graph_has_no_host_fallback` also walks the runtime call graph and rejects Torch, `ttnn.from_torch`, `ttnn.to_torch`, or `ttnn.as_tensor` calls.

The final-source watcher-only run used `TT_METAL_WATCHER=10`, separate from profiling. It passed prefill and two deterministic trace replays (`artifacts/watcher_layer4.json`). The 3,296-line log is retained losslessly as `watcher/layer4/generated/watcher/watcher.log.xz`; it contains normal dump/stack-free summaries and clean detach lines, with no watcher fatal, assert, sanitizer, stack overflow, L1, NoC, CB, or stuck-waypoint match.

## Reproduction

All hardware commands use the true local 2x2 parent mesh and a 1x1 submesh:

```bash
export TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto
tt-smi -r all
PYTHONPATH=build_Release python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tools/run_real_layer_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 5 --max-context 256 \
  --prefill-warmup-replays 1 --decode-trace-replays 20
```

Host and device gates:

```bash
DEEPSEEK_V4_FLASH_CHECKPOINT=/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
PYTHONPATH=build_Release python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_config_and_checkpoint.py
# 24 passed

RUN_DEEPSEEK_V4_FLASH_DEVICE_TESTS=1 \
TT_MESH_GRAPH_DESC_PATH="$TT_MESH_GRAPH_DESC_PATH" \
PYTHONPATH=build_Release python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_device_primitives.py
# 3 passed
```

The current functional path is intentionally unoptimized and serializes batch lanes. Optimization, multichip, full-model assembly, and serving integration are later stages.
