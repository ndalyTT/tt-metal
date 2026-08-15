# Functional decoder work log — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 01 (functional-decoder) of the autoport pipeline. Hardware: QuietBox2, 4× Blackhole p300c
(this stage uses a 1×1 mesh on chip 0). tt-metal branch `agentic-research/hous/multigoal-claude`,
source build, `python_env` (torch 2.11.0+cpu, transformers 5.10.2).

## Architecture summary (from installed HF modeling code)

`nemotron_h` / NemotronHForCausalLM, 52 blocks: 23 mamba / 23 moe / 6 attention
(`layers_block_type`). Every block is `residual + mixer(rms_norm(x))` (single pre-norm,
eps 1e-5). MTP layers (`mtp_layers_block_type`) are ignored on load by HF
(`_keys_to_ignore_on_load_unexpected = [r"mtp.*"]`) and are out of scope.

- attention: NoPE (no rotary anywhere in `NemotronHAttention.forward`), GQA 32 Q / 2 KV heads,
  head_dim 128, scale 128^-0.5, causal.
- mamba (Mamba2): hidden 2688 → in_proj 10304 = gate 4096 | xBC 6144 | dt 64;
  depthwise causal conv k=4 over conv_dim 6144; SSD with 64 heads × head_dim 64,
  8 groups, state 128, chunk 128; dt = clamp(softplus(dt+bias), min=1e-3);
  gated group RMSNorm (silu(gate) multiplied *before* the group RMS stats, 8 groups of 512);
  out_proj 4096→2688. HF cache: conv_states (B,6144,4), recurrent fp32 (B,64,64,128).
- moe: fp32 sigmoid router + e_score_correction_bias, top-6 of 128 (n_group=1 → group
  routing degenerates), weights = sigmoid gathered at indices, normalized (+1e-20), ×2.5;
  experts non-gated up(2688→1856) → relu² → down; shared expert up(2688→3712) → relu² → down.
- Advertised context: max_position_embeddings = 1,048,576.

## Weight format (modelopt MIXED_PRECISION)

Checkpoint keys `backbone.layers.N.*`. Mamba in/out_proj: FP8 e4m3 + per-tensor fp32
weight_scale. MoE experts + shared experts + lm_head: NVFP4 (uint8-packed e2m1 pairs,
low nibble = even element; fp8_e4m3 scale per 16 inputs × fp32 weight_scale_2).
Attention q/k/v/o, conv1d, norms, gate, A_log/D/dt_bias: unquantized. k_scale/v_scale are
FP8-KV-cache scales — unused for the bf16 KV path (recorded as a deliberate choice).

## Steps

1. **Read skills + HF model code** (functional-decoder, tt-device-usage, autofix, stage-review).
2. **Hardware smoke**: `tt-smi -ls` 4× p300c; `ttnn.open_mesh_device(MeshShape(1,1))` open/close OK.
3. **Dequant tooling** `tt/hf_weights.py`: manual FP8/NVFP4 dequantizer + per-layer module-local
   state dict + stats collection + deterministic synthetic weights. Reference layers:
   0 (mamba), 5 (attention), 1 (moe).
4. **CPU reference** `tt/reference.py`: single NemotronHBlock (fp32, eager, use_mamba_kernels=False)
   with DynamicCache; prefill + stepwise decode. Smoke-passed for all three kinds with real weights.
5. **Dequant end-to-end proof** (`tests/cpu_generation_smoke.py`, log
   `doc/functional_decoder/cpu_generation_smoke.log`): full 52-layer model built from the manual
   dequantizer on CPU, greedy generation:
   - "The capital of France is" → " Paris.  \nThe capital of Germany is Berlin. ..."
   - "Water is made of two elements:" → " hydrogen and oxygen. ..."
   NVFP4 nibble order / scale layout / key remap are position-sensitive; coherent text proves them.
   (Single-layer PCC cannot: reference and TTNN share the dequantized weights.)
6. **Op probes on device**: bcast subtract, cumsum(matmul-based), repeat_interleave, softplus,
   fill_cache (bf16 + fp32), topk+scatter, pad/slice non-aligned, sparse_matmul.
   Findings: `ttnn.sparse_matmul` with static `nnz` deadlocks (known gpt_oss issue #45943;
   use nnz=None; one device reset needed after the probe hang); sparse_matmul requires a
   program_config whose grid satisfies cores_with_work == grid size; matmul cannot broadcast a
   batch-1 in0 against a batched in1.
7. **`tt/functional_decoder.py`** first working version. Debug driver
   (`tests/debug_driver.py`, real weights, S=128, 3 decode steps):
   - attention: prefill PCC 0.999998, decode 0.999998 (after slicing the padded
     nlp_concat_heads_decode rows).
   - mamba: prefill PCC 0.999998, decode 0.999998 (chunked SSD from matmuls/exp/masks;
     fp32 dt/decay path; conv+SSM state in persistent device tensors).
   - moe: first run PCC ~0.99. Diagnosis: expert path 0.9999 with reference routing;
     router topk was broken — e_score_correction_bias ≈ 41.5 dominates and bf16 topk
     collapses candidates (topk set overlap 2.2/6). Fix: subtract per-row max in fp32
     before bf16 topk (overlap 5.97/6; residual mismatches are genuine near-ties).
     After fix: prefill PCC 0.99994, decode 0.9999.

8. **Traced decode** (driver `--trace`): warmup = real step 0, `begin/end_trace_capture`,
   host-updated persistent inputs (`copy_host_to_device_tensor`), `execute_trace` per step.
   All kinds PCC ≥ 0.99993 across 4-8 traced steps. Fixes en route: matmul cannot broadcast a
   batch-1 in0 (batch-replicated shift constants for decode; RM front-pad in prefill);
   chunked SDPA pybind rejects `scale`/Blackhole compute-config kwargs (defaults are correct
   for this model: rsqrt(head_dim)).
9. **Main pytest suite** (`tests/test_functional_decoder.py`,
   `doc/functional_decoder/pytest_main.log`): 32 passed, 1 skipped (moe chunked-prefill —
   stateless, covered elsewhere), 109 s. Coverage: S ∈ {32,128,129,333,1000} × 3 kinds;
   staggered per-user positions (4 users, lengths 96/128/161/200, batched decode);
   batch-32 decode; traced decode (8 steps + attention replay-idempotence bitwise check);
   determinism (two identical runs bitwise-equal, all kinds); chunked prefill + decode
   continuation (mamba state carry, attention chunked SDPA); real-weight tests
   (S=333, 3 decode steps): mamba prefill 0.99998/decode ≥0.99884, attention 0.999998,
   moe prefill 0.99992/decode ≥0.99993. Page tables are randomly permuted physical blocks
   in every test.
10. **Runtime fallback audit test** (`tests/test_no_host_fallback.py`,
   `pytest_no_host_fallback.log`): patches ttnn.from_torch/to_torch/as_tensor/
   copy_host_to_device_tensor/to_device/from_device + torch compute to raise, then runs
   full prefill + decode passes: 3 passed.

11. **Long-context tier 1** (`pytest_long_32k.log`, `pytest_long_128k.log`): mamba one-shot 32K
    PCC 0.99997; attention one-shot 32K (126 exact sampled rows) 0.999999; moe 32K (206 exact
    sampled tokens) 0.99997; attention contiguous 128K chunked prefill 0.99997. Mamba full
    advertised 1,048,576-token chunked prefill: all 32 chunks PCC ≥ 0.99996 (state carry
    numerically stable across 1M tokens).
12. **Long-context attention decode failure + fix (autofix-style repair loop).**
    Original 1M decode test (i.i.d. random KV, full 1M paged cache) failed: full-block PCC
    0.9034 at position 1,048,575.
    - Hypothesis A (statistics): i.i.d. keys → near-uniform softmax → output collapses by
      1/sqrt(N). Experiment: PCC-vs-context sweep (4K/32K/128K/512K/1M) showed smooth
      degradation (mixer-only 0.992→0.306) with reference mixer std shrinking exactly 1/sqrt(N),
      no boundary cliff. Partially verified — but insufficient alone.
    - Hypothesis B (indexing bug): refuted by controls: no cliff at page/table boundaries, and
      errors scale with signal statistics, not position.
    - Hypothesis C (flash-decode accumulation error): verified. const-v control (output must
      equal the constant exactly, independent of weights) deviated by ~2% (maxdiff 0.73 on
      std 0.90); clustered KV (healthy output magnitude, realistic softmax entropy) gave
      mixer PCC 0.9986 @ 4K but 0.83 @ 1M. A/B over SDPAProgramConfig at 1M:
      default 0.83, q0k0 0.987, **k_chunk_size=512 → 0.9989** (k=1024 exceeds L1 CBs;
      exp_approx_mode made no difference). Mechanism: running flash rescale across thousands
      of small K chunks.
    - Fix 1: decode passes SDPAProgramConfig(exp_approx_mode=False, q=0,
      k_chunk = min(512, largest pow2 dividing page_table_cols*block_size)). The divisibility
      guard matters: the kernel iterates whole K chunks over the page-table-mapped range;
      the paged *non-causal* path validates this, the causal path silently reads unmapped
      blocks (regressed 5 short-context tests, incl. a determinism failure, before the guard;
      k_chunk must also be a power of two — sdpa_decode.cpp:150).
    - Fix 2: same mechanism in chunked-SDPA prefill at a 1M-deep offset (0.9535 default).
      chunk_start_idx % k_chunk_size == 0 is enforced, so continuation starts should be
      512-aligned; implementation picks k_chunk = min(512, chunk_start & -chunk_start).
      Test moved to a 512-aligned boundary start (1,048,064) with a 511-token non-aligned
      chunk.
    - Test redesign: 1M decode test uses clustered KV (64 clusters + noise) instead of i.i.d.
      so PCC measures correctness rather than the uniform-averaging noise floor; still writes
      and reads all 16384 blocks via a permuted page table.
    - Result (`pytest_long_1m_attention.log`): continuation chunk @1,048,064 PCC 0.9986;
      **decode at position 1,048,575 PCC 0.99997**. Main suite re-run green after the fix
      (35 passed, 1 skipped).

13. **Final consolidated long-context run** (`pytest_long_context.log`, final code): 6 passed —
    mamba one-shot 32K 0.99997; mamba 1M chunked min PCC 0.99997 (32 chunks); attention
    one-shot 32K 0.9999986; attention contiguous 128K chunked 0.9999990; attention
    continuation chunk @1,048,064 (511 tokens) 0.99859; **attention decode at position
    1,048,575 PCC 0.99997**; moe 32K 0.99997.
14. **Watcher run** (`pytest_watcher.log`, `watcher/generated/watcher/watcher.log`):
    `TT_METAL_WATCHER=10`, S=333 prefill+decode, traced decode, chunked prefill for all kinds:
    8 passed, 1 skipped. Watcher log has no exceptions/asserts/NOC/L1/CB/sanitize issues; the
    only flagged lines are informational "highest stack usage: N bytes free" (per-RISC minimum
    free bytes: BRISC 4416, NCRISC 4472, TRISC0 1348, TRISC1 3356, TRISC2 1548 — usage
    reports, not overflows).
15. **Perf collection** (`tests/run_perf_collection.sh`, artifacts `tracy/<kind>/`,
    summary `perf_summary.md`): warmed prefill S=2048 wall/device — mamba 51.0/50.1 ms,
    attention 5.1/4.2 ms, moe 924.6/923.1 ms; warmed traced decode per step (32 replays) —
    mamba 885 µs wall / 420 µs device, attention 287/268 µs, moe 2664/1616 µs. tt-perf-report
    tables + filtered CSVs + provenance recorded per kind. `Device Time` column verified to be
    microseconds against wall clock.

16. **Stage review round 1 → more-work-needed; remediation.** Findings and fixes:
    - P1 (full advertised contiguous attention prefill skipped on a wrong "days" runtime
      estimate — reviewer showed ~13 min of device work from our own perf CSVs): added
      `test_attention_advertised_1m_contiguous_prefill` — full 1,048,576 tokens as 32×32K
      chunked-SDPA chunks, KV self-computed and cache-filled by the real prefill path,
      exact sampled-row references at depths 0/229K/492K/754K/1,015K: PCC 0.9999985 /
      0.9999987 / 0.9999932 / 0.9999833 / 0.9999716; 5m16s total
      (`pytest_long_1m_contiguous.log`). context_contract/README corrected (no reduction of
      any kind remains for prefill).
    - P2 doc corrections: README batch-32 attention cell (0.99979, was overstated);
      contract "127-token" → 511-token continuation chunk; contract checkpoint-SHA wording
      (appended at checkpoint time); stale test docstring values; watcher stack numbers
      corrected to measured per-RISC minima; "days" claims replaced with measured numbers.
    - Other concerns addressed: mamba decode all-slots limitation documented in README notes
      for later stages; runtime loguru warning added for small-k_chunk long-context decode;
      `tests/repro_paged_sdpa_causal_unmapped_read.py` written and RUN as a minimal upstream
      reproducer (NaN-filled unmapped blocks: max|out-ref| 0.0022 with divisible k_chunk 64
      vs 2.4e36 with non-divisible 512 — confirms the silent unmapped-block read and explains
      the nondeterminism; run log: `repro_paged_sdpa_causal_unmapped_read.log`; upstream
      tt-metal issue to be filed by a human/later stage — autonomous bringup does not post
      externally — the causal path lacks the divisibility TT_FATAL the non-causal path has);
      1M decode test now uses distinct per-KV-head noise (head-indexing no longer masked);
      `tests/test_long_reference_vs_hf.py` directly validates the long references against
      the HF block incl. carried state and kv_prefix (2 passed, PCC ≥ 0.99999,
      `pytest_long_reference_vs_hf.log`); exact commands section added to this log.

## Capability-contract evidence table

| Claim | Evidence | Remaining risk |
|---|---|---|
| Advertised context 1,048,576 supported | context_contract.json; mamba full-1M chunked prefill (step 13); attention full-1M **contiguous chunked prefill executed end-to-end** with self-computed KV (step 16, sampled-row PCC ≥ 0.99997 at depths up to 1,015,808); attention 1M-cache decode PCC 0.99997 + boundary continuation chunk; KV byte math (1.0 GiB/layer, no DRAM limit) | chunked-SDPA accuracy drifts mildly with depth (0.9999985 → 0.9999716 over 1M; boundary chunk against injected KV 0.9986 vs bar 0.995) |
| Paged KV cache + page tables | randomly permuted physical block tables in every attention test; 16384-block table at 1M | none known |
| Current-position handling | staggered per-user positions (4 users, different lengths); batch-32 decode; decode at position 1,048,575 | none known |
| Layer kinds mamba/attention/moe | per-kind PCC suites incl. real weights ≥ 0.9988 | MTP layers out of scope (ignored by HF on load) |
| Mode switches | none in this model (no sliding window; all attention layers full causal NoPE) | n/a |
| Cache/state semantics | mamba conv+SSM state slots (fill_cache prefill handoff, ttnn.copy traced decode update, 1M-token carry); attention paged fill/update | none known |
| Traced decode | trace capture/replay per kind, 8 steps, PCC parity with eager; replay idempotence (attention) bitwise | none known |
| Determinism | two identical runs bitwise-equal per kind | none known |

## Exact commands (from repo root, `python_env` active)

```bash
# main correctness suite + runtime fallback audit (pytest_main.log)
python -m pytest models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/test_functional_decoder.py \
       models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/test_no_host_fallback.py -v -s -rA

# long-context suite (pytest_long_context.log, pytest_long_1m_contiguous.log)
NEMOTRON_LONG_TESTS=1 python -m pytest models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/test_long_context.py -v -s -rA

# long-reference-vs-HF direct validation (host-only)
python -m pytest models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/test_long_reference_vs_hf.py -v -s

# watcher run (pytest_watcher.log + watcher/generated/watcher/watcher.log)
TT_METAL_WATCHER=10 TT_METAL_LOGS_PATH=$PWD/models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/doc/functional_decoder/watcher \
  python -m pytest models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/test_functional_decoder.py -v -s \
  -k "test_traced_decode or test_chunked_prefill or (test_prefill_and_decode and 333)"

# perf (Tracy + tt-perf-report), one kind per run
bash models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/run_perf_collection.sh {mamba,attention,moe}

# NVFP4 dequant end-to-end proof (CPU generation)
python models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/cpu_generation_smoke.py

# paged-SDPA causal unmapped-read hazard reproducer (for the upstream issue)
python models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/repro_paged_sdpa_causal_unmapped_read.py
```

## Notes / decisions

- KV cache bf16 (not FP8) for the functional stage; k_scale/v_scale unused.
- Router computed in fp32 (matching HF fp32 router) up to the bf16 topk.
- MoE prefill computes group-level-sparse experts via ttnn.sparse_matmul (union sparsity per
  32-token group), token-level weighting via dense scattered weights; decode uses the same path
  with one padded 32-row group (traceable, data-dependent nnz read on device).
- SSM state cache fp32 (matches HF mamba_ssm_cache_dtype), conv state bf16 rows 29..31 of a
  32-row slot; decode state write-back via ttnn.copy (trace-safe).

## Checkpoint commits (branch agentic-research/hous/multigoal-claude, tt-metal repo — never pushed)

- f818b9d1cc2 — full functional-decoder stage: implementation, tests, evidence, docs
  (all suites re-verified green on this exact tree after pre-commit formatting:
  40 passed / 1 skipped main+audit+long-reference; long-context suites as logged).
- (this SHA-recording commit follows immediately after.)
