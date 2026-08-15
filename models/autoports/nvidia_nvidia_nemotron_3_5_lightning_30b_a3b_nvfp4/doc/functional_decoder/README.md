# Functional decoder — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 01 of the autoport pipeline: a functionally complete, tested TTNN implementation of the
NemotronH decoder block on a 1×1 Blackhole (p300c) mesh.

- Implementation: `models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tt/functional_decoder.py`
- Weight tooling (modelopt FP8/NVFP4 dequant): `tt/hf_weights.py`
- CPU references: `tt/reference.py` (HF block), `tt/long_reference.py` (linear-memory Mamba2 SSD + sampled-row attention)
- Tests: `tests/test_functional_decoder.py`, `tests/test_long_context.py`, `tests/test_no_host_fallback.py`, `tests/test_perf.py`
- Work log: `doc/functional_decoder/work_log.md`; context contract: `doc/context_contract.json`

## Model architecture (from installed HF `nemotron_h` code, transformers 5.10.2)

`NemotronHForCausalLM`, 52 decoder blocks — 23 **mamba** (Mamba2), 23 **moe**, 6 **attention**
(`config.layers_block_type`). Every block is `residual + mixer(rms_norm(x))` (one pre-norm,
eps 1e-5). Attention is **NoPE** (no rotary anywhere in `NemotronHAttention`), GQA 32Q/2KV,
head_dim 128. Mamba2: in_proj 2688→10304 (gate 4096 | xBC 6144 | dt 64), depthwise causal
conv k=4, SSD (64 heads × 64, 8 groups, state 128, chunk 128), gated group RMSNorm
(silu(gate) applied before the group RMS stats, 8 groups of 512), out_proj. MoE: fp32 sigmoid
router + `e_score_correction_bias`, top-6 of 128 (n_group=1 → group routing degenerates),
top-k-normalized sigmoid weights × 2.5, non-gated experts (up→relu²→down, 1856) + shared
expert (3712). Advertised context: **1,048,576**. MTP layers are ignored on load by HF and out
of scope.

## Prefill/decode contract

```python
dec = FunctionalDecoder.from_state_dict(
    state_dict,                 # module-local dequantized torch state dict (hf_weights.py)
    hf_config=cfg, layer_idx=i, mesh_device=mesh,
    max_batch_size=B,           # decode batch / number of user slots
    max_seq_len=S_max,          # max per-call prefill length (sizes SSD constants)
    paged_config=PagedCacheConfig(block_size=64, max_num_blocks=N),
    dtype=ttnn.bfloat16,
)

out = dec.prefill_forward(hidden_states,            # (1, B, S, 2688) bf16 TILE, logical S
                          user_id=0,                # KV/state slot (B=1)
                          user_ids=None,            # slots for B>1
                          page_table=pt,            # (B, blocks) int32 (attention)
                          chunk_start_idx=0)        # >0: continuation chunk (B=1)
# -> (1, B, S, 2688); fills paged KV cache / mamba state slots

out = dec.decode_forward(hidden_states,             # (1, 1, B, 2688), B == max_batch_size
                         cur_pos_tensor=pos,        # (B,) int32 (attention)
                         page_table=pt)
# -> (1, 1, B, 2688); fully device-side, trace-capturable; states updated in place
```

Any logical `1 <= S <= max_seq_len` is accepted (internal pad to tile/chunk/page boundaries,
output sliced back). Chunked prefill (`chunk_start_idx > 0`) carries Mamba conv/SSM state on
device and uses `chunked_scaled_dot_product_attention` against the paged KV cache, so prefill
length is unbounded by memory.

## Correctness evidence (PCC vs fp32 HF reference block, bar ≥ 0.995)

Main suite (`doc/functional_decoder/pytest_main.log`, 32 passed / 1 intentional skip):

| Test | mamba | attention | moe |
|---|---|---|---|
| Prefill S=32/128/129/333/1000 | ≥ 0.99996 | ≥ 0.999997 | ≥ 0.99994 |
| Decode (2 steps each S) | ≥ 0.99960 | ≥ 0.999998 | ≥ 0.99998 |
| Staggered 4-user decode (lens 96/128/161/200) | ≥ 0.99996 | ≥ 0.999998 | ≥ 0.99966 |
| Batch-32 decode | ≥ 0.99996 | ≥ 0.99979 | ≥ 0.99994 |
| Traced decode (8 steps) | ≥ 0.99988 | ≥ 0.999998 | ≥ 0.99998 |
| Chunked prefill (3×128) + decode | 0.99996 | 0.999998 | (stateless, skip) |
| **Real weights** (S=333, 3 decode steps) | 0.99998 / ≥ 0.99880 | 0.999998 / ≥ 0.999998 | 0.99992 / ≥ 0.99992 |

All tests use randomly permuted physical page tables. Determinism: two identical
prefill+decode runs are bitwise-equal for all kinds; attention trace replay at the same
position is bitwise idempotent.

Long context (final consolidated evidence: `pytest_long_context.log` and
`pytest_long_1m_contiguous.log`; investigation history in `pytest_long_32k.log`,
`pytest_long_128k.log`, `pytest_long_1m.log`, `pytest_long_1m_attention.log`):

| Test | PCC |
|---|---|
| mamba one-shot 32,768 prefill | 0.99997 |
| mamba **1,048,576** prefill (32×32K chunks, device state carry) | ≥ 0.99996 every chunk |
| attention one-shot 32,768 prefill (126 exact sampled rows) | 0.999999 |
| attention contiguous 131,072 chunked prefill (sampled last-chunk rows) | 0.999999 |
| attention **contiguous 1,048,576** chunked prefill, self-computed KV (exact sampled rows at depths 0/229K/492K/754K/1,015K) | 0.9999985 → 0.9999716 |
| attention decode at position **1,048,575** over a full 1M paged cache (clustered KV, distinct per-head) | 0.99997 |
| attention continuation chunk (511 tokens, non-aligned) at chunk_start 1,048,064 | 0.9986 |
| long-reference-vs-HF direct validation (host-only, `pytest_long_reference_vs_hf.log`) | ≥ 0.99999 |
| moe 32,768 prefill (206 exact sampled tokens; per-token op) | 0.99997 |

Capability contract table (claim / evidence / risk): see `doc/context_contract.json`.

## Dequantization correctness (NVFP4/FP8)

Single-layer PCC cannot validate the dequantizer (reference and TTNN share its output), and
NVFP4 nibble order is position-sensitive. Evidence: the full 52-layer model built on CPU from
`hf_weights.py` greedy-generates coherent text ("The capital of France is" → " Paris. …";
`cpu_generation_smoke.log`). KV-cache FP8 scales (`k_scale`/`v_scale`) are unused — the
functional stage keeps a bf16 KV cache.

## Performance (warmed, single layer, batch 1)

See `perf_summary.md` and `tracy/<kind>/` for the tt-perf-report tables, filtered CSVs and
raw Tracy ops CSVs (signposted windows: one warmed prefill S=2048; 32 warmed traced decode
replays).

## Runtime fallback audit

`tests/test_no_host_fallback.py` patches `ttnn.from_torch`, `ttnn.to_torch`,
`ttnn.as_tensor`, `ttnn.copy_host_to_device_tensor`, `ttnn.to_device`, `ttnn.from_device`
and torch compute entry points to raise, then runs full prefill and decode passes for every
kind: 3 passed (`pytest_no_host_fallback.log`). Host conversion exists only in
`from_state_dict`/`__init__` (setup) and the test harness.

## Watcher

See `watcher/` and work log: main-suite subset re-run with `TT_METAL_WATCHER=10`.

## Known limitations / notes for later stages

- MoE prefill computes group-union-sparse experts via `ttnn.sparse_matmul` (the GPT-OSS
  active-expert pattern). For 32-token groups with top-6 of 128 this approaches dense expert
  compute in prefill; decode is genuinely sparse. Optimization stage should revisit
  (e.g. token-sorted dispatch) if MoE prefill dominates.
- Mamba decode advances the conv/SSM state of **all** `max_batch_size` slots every step
  (`decode_forward` has no per-user gating). Attention users can idle via `cur_pos`, but an
  idle user's recurrent mamba state is destroyed if decode runs without them. The vLLM /
  continuous-batching stage must either decode all active slots every step or add per-slot
  state gating.
- `ttnn.sparse_matmul` must be called with `nnz=None` on Blackhole (static nnz deadlocks —
  tenstorrent/tt-metal#45943); program-config grids must satisfy cores_with_work == grid.
- The chunked-SDPA pybind rejects `scale` and Blackhole compute-config kwargs; defaults are
  correct for this model (scale = rsqrt(head_dim)).
- Router: `e_score_correction_bias` (~41.5) dominates bf16 resolution; the implementation
  subtracts the per-row max in fp32 before the bf16 topk. Residual top-k mismatches vs the
  fp32 reference are genuine near-ties (~0.03/6 experts on random data).
- Attention prefill is O(S²): the full contiguous 1M chunk loop measured ~4 min of device
  time for one layer (~9e15 FLOP at ~12 TFLOP/s) and was executed end-to-end — see the
  long-context table and context_contract.json. (An earlier "days" estimate in this file was
  wrong by ~100× and was caught in stage review.)
- Flash-decode (paged SDPA decode) accumulates rescale error over many small K chunks at
  long context: full-block decode PCC at 1M was 0.83–0.90 with the default program config.
  The implementation pins `k_chunk_size = min(512, largest pow2 dividing
  page_table_cols*block_size)` and `exp_approx_mode=False` (PCC 0.99997 at 1M). k_chunk must
  divide the page-table virtual length — the causal paged path does not validate this and
  silently reads unmapped blocks. Same mechanism applies to chunked-SDPA prefill; chunk
  starts should be 512-aligned (op requires `chunk_start % k_chunk == 0`). Full
  investigation: work_log.md step 12.
