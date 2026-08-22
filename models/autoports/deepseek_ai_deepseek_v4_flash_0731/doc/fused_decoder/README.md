# DeepSeek-V4-Flash-0731 fused decoder

## Result

`tt/fused_decoder.py` is the graph-fused single-chip decoder for the four representative DeepSeek-V4-Flash layer kinds. It preserves the functional decoder's public prefill/decode and paged-cache contract while changing the executed TTNN graph. The final graph passes the 0.995 PCC bar, reverse/permuted paging, advancing traced decode, repeated replay, batch 2 and batch 32, a nonzero 6,561-token prefill, and populated 1,048,576-token decode-cache oracles.

The final non-profiler measurements improve representative warmed prefill by 46.7–61.2% and traced decode by 50.5–51.8%. The common sequence-33 profiler captures reduce device time by 60.4–60.9% in prefill and 50.1–51.4% in decode.

This directory is only the fused-decoder stage. It does not contain optimized-decoder, multichip, full-model, vLLM, or serving work.

## Fused path and contract

`FusedDecoder` inherits stable construction and public orchestration from `FunctionalDecoder`; Python dynamic dispatch routes all performance-critical work into overrides in `fused_decoder.py`. There is no runtime choice between fused and functional implementations. Each hardware runner replaces the gate module's decoder class with `FusedDecoder` and asserts object identity before construction. `tests/test_fused_decoder.py` additionally proves that cache allocation/gather, attention, RoPE, mHC, projection packing, compressor state, and MoE dispatch resolve to the fused module.

Torch and `ttnn.from_torch` are used only while materializing and packing checkpoint weights. Measured `prefill_forward` and `decode_forward` perform no Torch conversion, `from_torch`, `to_torch`, `as_tensor`, or host fallback. All final correctness gates set `throw_exception_on_fallback=true`.

The public logical-length contract remains unrestricted by tile, page, window, or compressor alignment. Internal padding/chunking is invisible to callers. Tested lengths include 1, 5, 33, 129, 6,561, and the new exact capacity boundary 6,616/6,617.

## Final graph

| Stage | Functional graph | Final fused graph | Data movement conclusion |
|---|---|---|---|
| Paged lookup | divide → page-table gather → remainder → multiply → add → embedding | one exact int32 row-LUT gather → embedding for caches up to 262,144 rows | no host mapping; full-context caches use exact inline device page arithmetic because TTNN sizes gather CBs from the full LUT |
| Decode attention | explicit gathered SDPA math | sink-aware `ttnn.transformer.scaled_dot_product_attention` | no head-layout conversion retained around the dedicated op |
| RoPE | primitive interleaved rotations | `ttnn.experimental.rotary_embedding_llama` | no host or row-major round-trip |
| Attention projections | independent shared-LHS linears | packed attention projection plus slices; CSA also packs Q-B and index-Q | packed source tensors replace duplicate matmuls; originals are deallocated |
| Compressor projections | recomputed during cache fill | reuse attention projection output | no duplicate projection dispatch |
| Compressor history | separate KV/score and CSA attention/index histories | packed paged histories with one update and one gather | exact slices recover each logical field |
| mHC pre | linear → scale → add base; explicit sigmoids; weighted stream reduction | static scale folded into FP32 weights, base passed as linear bias, sigmoid folded into binary consumers, exact FP32 mul+sum retained | dedicated matmul collapse was rejected for cross-kind PCC |
| mHC post | transpose/permute → matmul; placement multiply → residual add | `transpose_a=True` matmul plus `ttnn.addcmul` | removes explicit transpose and residual placement op |
| Routed MoE gate/up | two sparse matmuls | host-packed gate/up weights and one sparse matmul | direct host packing avoids temporary device fragmentation |
| Shared MoE gate/up | two linears | one packed linear | shared-LHS graph merge |
| SwiGLU | SiLU op → multiply | SiLU as `input_tensor_a_activations` on multiply | one binary consumer dispatch |
| Routed expert reduction | multiply by top-k weights → sum | batched matmul contraction | exact final all-kind PCC gate passes |
| CSA index normalization | runtime scalar multiply | scale folded into index projection weight | no runtime scale dispatch |

The measured compute policy is deliberately mixed. Explicit fused mHC, attention, and MoE calls that pass a compute-kernel configuration use Blackhole HiFi4 with `math_approx_mode=False`, FP32 destination accumulation, and L1 accumulator packing where supported. Packed attention/Q and other dense projection calls that retain TTNN's default configuration appear in the profiler as HiFi2 BF16×BF16 matmuls. The final reports therefore contain HiFi2 BF16×BF16 dense rows alongside HiFi4 BF16×BF16 dense, BF16×BFP8 dense and sparse, and FP32×FP32 dense rows; this stage optimizes graph topology rather than imposing one datatype/configuration on every projection. KV caches remain BF16 in DRAM and page size remains 32.

## Exhaustive graph-fusing assessment

Every pattern named by the graph-fusing skill was assessed against this decoder and the current TTNN implementation.

### Dedicated fused operations

| Skill pattern | Assessment and result |
|---|---|
| Elementwise activation recognition | The graph has sigmoid modulation and SwiGLU, not primitive ReLU/ReLU6/hardsigmoid/mish/GELU spellings. Standalone mHC sigmoid and MoE SiLU dispatches were eliminated by binary-input activation fusion. |
| Softmax | Compression, Sinkhorn initialization, gathered attention, and router normalization already use `ttnn.softmax`; there is no `exp/sum(exp)` spelling to replace. |
| RMSNorm | All decoder norms already use `ttnn.rms_norm`; no primitive square/mean/rsqrt sequence remains. |
| Distributed RMSNorm | Not applicable to this single-chip fused stage; there is no collective or mesh-sharded norm. |
| SDPA | Dedicated sink-aware SDPA is retained for decode. Prefill has a distinct key bank per query while TTNN's `attention_sink` path requires batch 1; its exact explicit formulation is retained. A singleton structural rewrite was measured and rejected as slower. |
| Split QKV and split heads | The architecture uses low-rank Q and latent KV with unequal downstream consumers, not a conventional contiguous QKV tensor. Shared-LHS projection packing is the valid equivalent rewrite. |
| Create QKV heads decode | Tried on the compatible Q reshape (`candidate_create_q_heads_layer0_seq33.json`); 12.442 ms decode was slower than the surrounding 11.859 ms graph and was reverted. |
| Concat heads decode | Tried (`candidate_concat_heads_layer0_seq33.json`); 12.008 ms was slower and was reverted. |
| Concatenate heads prefill | Tried with the head topology candidate; it added layout work and was slower. The final grouped projection consumes the existing layout. |
| RoPE | Replaced with interleaved `rotary_embedding_llama`; `candidate_rope_layer0_seq33.json` passed at 11.859 ms and is retained. |
| TopK | Learned routing and CSA indexing already use `ttnn.topk`; hash routing uses the required embedding lookup. There is no sort-plus-slice spelling. |

Repository exploration included `ttnn/cpp/ttnn/operations`, transformer bindings/tests, `models/common/modules`, GPT-OSS sparse MoE, and DeepSeek-V3/B1 attention and micro-op implementations. Candidate contracts were checked against the target BF16/FP32 shapes before device A/Bs.

### Structural graph rewrites

| Skill pattern | Assessment and result |
|---|---|
| RepVGG conv-sum | Not applicable: the decoder has no convolution. |
| Shared-LHS matmul | Applied to attention/compressor/index projections, CSA Q-B/index-Q, routed gate/up, and shared gate/up. Projection reuse and packed-cache artifacts cover each step. |
| Spatial mean | Not present. Decoder reductions are mHC stream collapse, Sinkhorn normalization, compressor pooling, or expert weighting, none of which are spatial means. |
| Permute-reshape-permute | Grouped-rank-5 and head-layout candidates were tried (`candidate_group_permute_layer0_seq33.json`, concat/create-head artifacts). None removed an identity ordering cheaply enough to beat the final layout; all were reverted. |

### Adjacent-op merging

| Skill pattern | Assessment and result |
|---|---|
| Conv+bias, conv+scale, conv+activation | Not applicable: no convolution. |
| Matmul/linear+activation | Direct gate/up linear activation cannot be used because SwiGLU requires splitting and multiplying two halves; its activation was instead folded into the binary multiply. |
| Input activation → binary | Applied to both mHC sigmoid consumers and both routed/shared SwiGLU multiplies. |
| Matmul+bias | Applied to the mHC function linear using the static base vector. |
| Permute/transpose+matmul | Applied to mHC post mixing with `transpose_a=True`. |
| Slice after matmul | All slices of packed projections are live outputs. Narrowing operands would restore the duplicate shared-LHS matmuls; no dead slice remains. |
| BatchNorm+conv | Not applicable. |
| Pad+pool/conv | Not applicable. Decode index padding is a correctness constraint of the indexer-score kernel and has no padding attribute consumer. |
| Numeric-stable softmax | There is no explicit max-subtract sequence. Gathered prefill attention calls `ttnn.softmax(..., numeric_stable=True)` and the decoder's configured attention path retains its verified policy; the other existing TTNN softmax calls retain their functional defaults. |
| Reduction+reshape | mHC stream reduction must move the reduced stream axis into the public `[1,1,S,H]` layout; `keepdim` cannot express that axis placement. The alternative matmul contraction failed PCC and was reverted. |
| Scaled sum→mean | No reduction uses a constant reciprocal of its reduced extent. Sinkhorn denominators and routing normalizers are data dependent. |
| RoPE decode/decode reshape | The interleaved Llama kernel is retained. Decode-mode head-layout variants were tried through the create/concat-head candidates and were slower. |

The final perf reports were rescanned after the last source change. No additional applicable dedicated op, structural identity, shared-LHS peer, foldable scalar/bias/transpose, or removable graph-level layout transfer remains.

## Candidate decisions

All candidate JSONs are under `artifacts/`. Times below are warmed wall times; candidate runs used the real checkpoint and the same 0.995 bar.

| Candidate group | Key evidence | Decision |
|---|---|---|
| Exact row LUT, decode SDPA, dedicated RoPE | `candidate_row_lut_layer0_seq33.json` 12.260 ms; `candidate_sdpa_layer0_seq33.json` 12.223 ms; `candidate_rope_layer0_seq33.json` 11.859 ms | Kept cumulatively. |
| Head/layout kernels | `candidate_concat_heads_layer0_seq33.json` 12.008 ms; `candidate_group_permute_layer0_seq33.json` 11.864 ms; `candidate_create_q_heads_layer0_seq33.json` 12.442 ms | Rejected; none beat the then-current 11.859 ms decode. |
| Projection reuse and packing | `candidate_projection_reuse_layer2_seq33.json` 14.437 ms; `candidate_shared_lhs_deallocated_layer2_seq33.json` 14.052 ms; `candidate_csa_packed_qr_layer2_seq33.json` 14.010 ms | Kept. The first shared-LHS run's 720 ms prefill was allocator fragmentation; deallocating superseded tensors restored 145 ms. |
| mHC post/residual | `candidate_mhc_addcmul_layer0_seq33.json` 7.129 ms | Kept. |
| MoE gate/up and SwiGLU | `candidate_moe_gate_up_layer0_seq33.json` 6.239 ms; `candidate_moe_direct_packed_layer0_seq33.json` 6.242 ms; `candidate_swiglu_binary_layer0_seq33.json` 6.232 ms | Kept; direct host packing restored DRAM contiguity. |
| Packed compressor histories | `candidate_packed_compressor_cache_layer2_seq33.json` 7.478 ms; `candidate_csa_single_history_layer2_seq33.json` 7.391 ms | Kept. |
| mHC stream-collapse matmul | Layer 0 appeared valid at 6.198 ms (`candidate_hc_collapse_matmul_layer0_seq33.json`), but layer 2 sequence 5 decode fell to PCC 0.988779955 (`rejected_hc_collapse_layer2_seq5.json`). | Rejected globally; restored exact FP32 multiply plus sum. |
| Sigmoid, transpose, routed-weight reduction, static mHC scale/bias, CSA index scale | Candidate artifacts show the individual dispatch wins. Some late timings, including the 6.069 ms scale-fold run, were captured while the invalid collapse candidate was present. | Each independent rewrite was retained only after restoring exact collapse and rerunning every final layer-kind PCC gate. The invalid combined candidate is not a performance baseline. |
| Prefill singleton permute fold | `candidate_prefill_singleton_permute_fold_layer0_seq33.json` was 56.652 ms versus an immediate 56.378 ms control. | Rejected as slower. |

The best earlier globally correct layer-0 candidate was the 6.232 ms SwiGLU graph; final source is 6.109 ms. The best earlier globally correct layer-2 sequence-33 candidate was the 7.391 ms single-history graph; final source is 7.277 ms (`final_layer2_permuted_seq33.json`). Thus the delivered source beats the best correct traced-decode candidates, not merely the functional baseline.

The apparent near-8K successes (`capacity_probe_*` and `capacity_boundary_*`) and the matmul-side 8,040 failure were captured while the now-rejected mHC collapse was active. After exact reduction was restored, a coarse 8,039 probe also failed and only motivated the downward search. These remain diagnostics, not contract evidence. The final exact graph's only authoritative adjacent-boundary artifacts are a 6,616 capacity fit/run and an adjacent 6,617 allocation failure.

## Correctness

### Functional before versus fused after

| Layer | Kind / test length | Functional prefill PCC | Fused prefill PCC | Functional decode PCC | Fused decode PCC |
|---:|---|---:|---:|---:|---:|
| 0 | sliding/hash, 33 | 0.999551 | 0.999326 | 0.999908 | 0.999767 |
| 2 | CSA/hash, 5 | 0.999732 | 0.999261 | 0.998817 | 0.997466 |
| 3 | HCA/learned, 129 | 0.999139 | 0.998911 | 0.999326 | 0.999160 |
| 4 | CSA/learned, reverse pages, 33 | 0.998804 | 0.998589 | 0.999872 | 0.999726 |

The largest PCC change is -0.001351 in layer-2 decode. It comes from packed BFP8-B MoE/projection evaluation order, remains above 0.995, and is covered by repeated trace replay plus the full-context oracle. No representative kind has a material acceptance regression.

Final evidence is `final_layer0_permuted_seq33.json`, `final_layer2_permuted_seq5.json`, `final_layer3_permuted_seq129.json`, and `final_layer4_permuted_advancing_seq33.json`. Every file records `throw_exception_on_fallback=true`, reverse/permuted page tables where applicable, and deterministic repeated replay. Layer 4 advances one captured trace through positions 34–37; every output passes (minimum PCC 0.996641) and each update lands in a distinct physical row.

Batch coverage is `final_layer4_batch2_seq5.json` (prefill 0.998474, decode 0.996922, 20 deterministic replays) and `final_layer0_batch32_seq1.json` (prefill 0.998777, decode 0.998463, 10 deterministic replays).

### Full and long context

| Layer | Gathered rows | Full-context attention PCC | Finite decode output | Trace replays |
|---:|---:|---:|---|---:|
| 0 | 128 | 0.999992427 | yes | 3 |
| 2 | 640 | 0.999962785 | yes | 3 |
| 3 | 8,320 | 0.999858640 | yes | 3 |
| 4 | 640 | 0.999758054 | yes | 3 |

`full_context_oracle_layer{0,2,3,4}.json` builds physical caches for 1,048,576 tokens, seeds all rows needed at position 1,048,575 through reverse page tables, verifies exact physical samples, compares the first synchronized gathered-attention output with independent Torch math, and replays decode three times deterministically.

An int32 row LUT for 1,048,576 rows makes TTNN gather request a 4.31 MiB single-core circular buffer, above Blackhole's 1.5 MiB L1. The final cache path therefore uses one row-LUT gather through 262,144 rows and exact device-side page division/gather/remainder arithmetic above it. This is not a host fallback. All refreshed full-context oracles pass on that conditional path.

`long_context_oracle_layer4_seq6561.json` uses deterministic nonzero BF16 input, full 1,048,576-token caches, reverse local/compressed paging, exact cache samples, finite output, and an independent last-chunk attention oracle at PCC 0.999940919. Its complete prefill takes 21.178 s.

The final exact graph fits and completes the worst-case learned-CSA layer at non-aligned length 6,616 with device-zero input (`final_capacity_probe_layer4_seq6616.json`, 31.339 s). This artifact establishes capacity, not PCC; nonzero long-context correctness is established separately at 6,561. The immediately adjacent 6,617 run fails in the exact mHC reduction: 3,469,213,696 bytes total, 433,651,712 bytes per bank, versus a 424,201,600-byte largest contiguous free block (`final_capacity_layer4_seq6617.json`). Fusing therefore increases supported prefill from 6,592 to 6,616 while preserving the advertised 1,048,576-token decode cache. `../context_contract.json` records the machine-readable contract.

## Performance

### Comparable non-profiler wall time

| Layer | Length | Functional warmed prefill | Fused warmed prefill | Change | Functional traced decode | Fused traced decode | Change |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 33 | 140.945 ms | 56.474 ms | -59.9% | 12.341 ms | 6.109 ms | -50.5% |
| 2 | 5 | 32.713 ms | 17.447 ms | -46.7% | 15.092 ms | 7.275 ms | -51.8% |
| 3 | 129 | 521.753 ms | 202.382 ms | -61.2% | 13.355 ms | 6.504 ms | -51.3% |
| 4 | 33 | 145.451 ms | 60.267 ms | -58.6% | 15.183 ms | 7.330 ms | -51.7% |

Before values come from the corresponding functional real-layer artifacts. After values come from the final fused artifacts listed above; decode averages use 20–100 captured-trace replays.

### Fresh sequence-33 Tracy / tt-perf-report

All four captures use batch 1, prompt 33, position 33, one warmed prefill, one captured/replayed decode, the active 1×1 profiler scope, and `--active-experts 6 --no-host-ops`. All local chips reported 800 MHz, matching the functional capture qualification.

| Layer | Kind | Functional prefill ops / device us | Fused prefill ops / device us | Functional decode ops / device us | Fused decode ops / device us |
|---:|---|---:|---:|---:|---:|
| 0 | sliding/hash | 1,446 / 136,931.157 | 1,208 / 53,738.479 | 573 / 12,125.745 | 457 / 6,046.900 |
| 2 | CSA/hash | 1,699 / 141,878.690 | 1,394 / 56,108.139 | 825 / 14,728.368 | 605 / 7,154.836 |
| 3 | HCA/learned | 1,463 / 137,492.113 | 1,225 / 53,790.991 | 683 / 13,074.533 | 531 / 6,440.294 |
| 4 | CSA/learned | 1,704 / 142,033.802 | 1,399 / 56,209.586 | 828 / 14,806.960 | 608 / 7,215.445 |

Each `tracy/layer{0,2,3,4}/` directory contains lossless `ops.csv.xz`, prefill/decode CSV and text reports, runner wall metrics, and `provenance.json` with exact commands, units, versions, exit status, and layout audit. The reported device-time reduction is 60.4–60.9% for prefill and 50.1–51.4% for decode.

The filtered reports contain zero `from_torch`, `to_torch`, host fallback, or generic Reshard operations. No prefill sharding conversion remains. Decode has 1/4/3/4 `InterleavedToShardedDeviceOperation` rows for layers 0/2/3/4 respectively; these are the required one-core L1 height-sharded input contract for each `paged_update_cache`, not avoidable reshards. Remaining tilize/untilize rows are emitted inside TTNN sparse-matmul index, embedding/gather, slice, and typecast contracts. The fused Python graph adds no layout round-trip around them; candidate head/layout rewrites increased latency and were rejected.

The same reports verify the mixed compute policy rather than a uniform HiFi4 policy:

| Layer | Prefill HiFi2 BF16×BF16 dense matmuls / us | Decode HiFi2 BF16×BF16 dense matmuls / us |
|---:|---:|---:|
| 0 | 5 / 1,039.872 | 5 / 932.137 |
| 2 | 7 / 1,240.539 | 6 / 1,066.178 |
| 3 | 4 / 974.702 | 4 / 898.868 |
| 4 | 7 / 1,235.643 | 6 / 1,063.063 |

These HiFi2 rows are the packed attention/Q and remaining dense projection calls that do not pass an explicit compute configuration. Explicit fused calls account for the measured HiFi4 BF16×BF16 dense, BF16×BFP8 dense and sparse, and FP32×FP32 dense families. Each `provenance.json` records the complete per-family operation counts and device time for both signposted regions.

## Reliability and device safety

Every fresh hardware process was preceded by `tt-smi -r all`, completion polling, and `tt-smi -ls --local`. Hardware jobs were serialized. An early post-functional open encountered a recoverable ERISC initialization timeout; a full reset restored all four local p300c devices, and no subsequent correctness/profiler process hung.

The final watcher-only gate was deliberately separate from profiling. With `TT_METAL_WATCHER=10` it passed layer-4 prefill and two deterministic trace replays (`artifacts/watcher_layer4.json`). The 6,638-line log is retained losslessly as `watcher/layer4/generated/watcher/watcher.log.xz`; it has clean detach lines for devices 0–3 and no fatal, assert, sanitizer, stack overflow, L1, NoC, CB, kernel panic, or stuck-waypoint match.

## Reproduction

Set the common environment and reset before each fresh device process:

```bash
export TT_MESH_GRAPH_DESC_PATH=build_Release/libexec/tt-metalium/tt_metal/fabric/mesh_graph_descriptors/p150_x4_mesh_graph_descriptor.textproto
export PYTHONPATH=build_Release
timeout 180 tt-smi -r all
timeout 60 tt-smi -ls --local
```

Representative fused correctness and repeated trace gate:

```bash
TTNN_CONFIG_OVERRIDES='{"throw_exception_on_fallback":true}' \
python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 --permute-pages \
  --prefill-warmup-replays 1 --decode-trace-replays 100 \
  --advancing-decode-steps 4
```

Full-context and long-context oracles:

```bash
python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_full_context_oracle.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --max-context 1048576 --trace-replays 3

python_env/bin/python \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_long_context_oracle.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 6561 --max-context 1048576
```

Profiler capture and filtered reports (substitute layer 0, 2, 3, or 4):

```bash
python_env/bin/python -m tracy -r -p -v --check-exit-code \
  --dump-device-data-mid-run --disable-device-data-push-to-tracy \
  --op-support-count 4000 \
  -o models/autoports/deepseek_ai_deepseek_v4_flash_0731/doc/fused_decoder/tracy/layer4 \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_fused_decoder_gate.py \
  --checkpoint /home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731 \
  --layer 4 --seq-len 33 --max-context 256 \
  --prefill-warmup-replays 1 --decode-trace-replays 1 \
  --skip-reference --flush-device-profiler

python_env/bin/tt-perf-report ops.csv \
  --start-signpost PERF_PREFILL --end-signpost PERF_PREFILL_END \
  --active-experts 6 --no-host-ops --no-summary --no-color \
  --csv prefill_perf_report.csv

python_env/bin/tt-perf-report ops.csv \
  --start-signpost PERF_DECODE --end-signpost PERF_DECODE_END \
  --active-experts 6 --no-host-ops --no-summary --no-color \
  --csv decode_perf_report.csv
```

Host/static fused-path gate:

```bash
PYTHONPATH=build_Release python_env/bin/python -m pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_fused_decoder.py
```

## Artifacts and limitations

- Final real-layer PCC/performance: `artifacts/final_layer*.json`.
- Full-context decode: `artifacts/full_context_oracle_layer{0,2,3,4}.json`.
- Long non-aligned prefill: `artifacts/long_context_oracle_layer4_seq6561.json`.
- Exact final capacity: `artifacts/final_capacity_probe_layer4_seq6616.json` and `artifacts/final_capacity_layer4_seq6617.json`.
- Watcher: `artifacts/watcher_layer4.json` and `watcher/layer4/generated/watcher/watcher.log.xz`.
- Profiling: `tracy/layer{0,2,3,4}/`.
- Candidate and rejection history: `artifacts/candidate_*.json` and `artifacts/rejected_hc_collapse_layer2_seq5.json`.

The hard remaining single-chip limitation is exact mHC prefill DRAM at 6,616 tokens. Decode retains the Hugging Face 1,048,576-token capacity. The inherited public batch contract serializes independent cache lanes. HCA retains the functional, verified 1,024-row gather chunks because the Blackhole 8,192-index row-major multi-core gather corrupts physical selections. These are correctness/device constraints, not unexplored fusion opportunities.
