# vLLM integration — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 08: the TTNN full model serves through the shared TT vLLM path on
QuietBox2 Blackhole (2x p300c = 4 chips, MeshShape(1,4), FABRIC_1D_RING,
TP=4), using the datatype-sweep-selected precision config
`c00_baseline_bfp4lofi` consumed by default (server log:
`precision config: c00_baseline_bfp4lofi` — BFP4+LoFi weight groups, KV
BFP8, CCL payload BFP8, MoE act BFP8, residual BF16, router BF16
HiFi4+fp32acc, logits/sampling BF16, no layer exceptions; the adapter
passes no explicit policy).

## Primary single-user serving performance (headline)

Workload: `vllm bench serve`, random dataset, **128-token prompt /
128-token output / 1 request / --max-concurrency 1**, greedy
`--temperature 0.0`, `ignore_eos`, server `--max-num-seqs 1`, sync engine,
warmed traces (`readiness_vllm/vllm_benchmark.json`, raw
`vllm_result.json`):

| metric | value |
|---|---|
| **TTFT P50 / P99** | **109.2 / 109.2 ms** |
| **TPOT mean / P99** | **15.42 / 15.42 ms** |
| ITL P50 / P99 | 15.40 / 15.83 ms |
| aggregate output throughput | 61.9 tok/s |
| **decode t/s/u (1000 / mean TPOT)** | **64.9** |

This equals the full-model teacher-forcing/token-out lower bound from the
datatype sweep (standalone warmed p128/g128: TTFT 109.0 ms, 15.40 ms/tok =
64.95 t/s/u): **zero avoidable vLLM-specific decode overhead** in the
measured path. Adapter per-step cost (NEMOTRON_VLLM_TIMING accumulator):
prep 0.1 ms + non-blocking trace-replay enqueue 2.2 ms + deferred read
0.02 ms; steady steps perform no host token/position/page-table/seed
writes. Unwarmed first visit of a novel prompt length adds a one-time
prefill-trace capture to that request's TTFT (measured 618 ms for the
first length-128 request; subsequent requests replay at 109 ms).

## Secondary: CI serving-burst (vLLM-nightly shape) + batch-32 context

Workload: **100/100/32, no concurrency cap**, greedy, `ignore_eos`, server
`--max-num-seqs 32 --async-scheduling`
(`readiness_vllm/vllm_ci_serving_benchmark.json`): TTFT P50/P99
5083/5084 ms, TPOT mean/P99 54.5/86.5 ms, ITL P50/P99 50.7/130.3 ms,
aggregate **309.8 tok/s** (18.3 t/s/u TPOT-derived — burst admission +
single-step prefills affect TPOT; not a headline decode number). Sync-engine
comparison: 230.8 tok/s, TTFT P50 8604 ms (same shape).

Batch-32 server single-user 128/128/1 comparison
(`doc/vllm_integration/bench_b32_async_primary.json` + work_log matrix):
sync TPOT 40.2 ms (24.9 t/s/u), async 51.4 ms — the gap vs 15.4 ms is the
batch-32 decode device cost (MoE expert-union + routing over 32 rows), not
serving overhead; async trades single-user latency for burst capacity.

## Sampling status

`--sampling-profile full` (73 tests) against the `--max-num-seqs 32`
server: **61 passed / 11 failed / 1 skipped**
(`readiness_vllm/sampling_tests.log`). All greedy-correctness, logprobs,
isolation, host-only-param (min_p, logit_bias, min_tokens, bad_words),
structured-output, variety, and most penalty tests pass. The failures are
the skill's **reproducibility-only class** plus one proven test artifact:

- Seeded reproducibility (`test_uniform_seed_deterministic`,
  `test_specific_seed_reproducible`, `test_same_seeds_reproduce_across_
  batches`, `test_seeding`, `test_batch1_seed_reproducible[1]`) and
  penalty `*_mixed_batch` / margin-boundary variants: root-caused to a
  **sporadic per-core RNG draw divergence in `ttnn.sampling` when the
  sampler trace replays after the real model trace**. Evidence chain
  (work_log Step 5): model logits bitwise row-decoupled and deterministic
  (`tests/repro_logit_batch_coupling.py`); the sampler is deterministic in
  isolation across >4000 traced replays covering ties/junk-rows/changing-
  seeds/mixed-params/two-trace variants
  (`tests/repro_sampling_multirow.py`); the instrumented serving-shaped
  loop shows `logits_equal=True, token_equal=False` at every divergence
  (`tests/repro_adapter_sampled_loop.py`, the staged platform repro). The
  wrong draw is still an in-window top-k sample, so sampled output quality
  is unaffected; greedy (k=1) never consumes the RNG and is deterministic
  in every direct check. Penalties are live and effective
  (repetition_penalty 1.8 A/B changes greedy output; adapter-level
  presence ±20 proof) — `test_different_presence_penalties` expects
  variance that this model's greedy margins (top-1 margin 2.37 > max
  presence 2.0, logprobs probe) cannot produce.
- `test_allowed_token_ids`: the mask IS enforced (sampled ids ∈ allowed
  set, verified with logprobs); ids 1–15 of this tokenizer are all special
  tokens that detokenize to empty text and ids 2/11 are EOS, so the
  test's `len(text) > 0` assertion is unsatisfiable for this vocabulary.

The runner's sampling stage exit code is nonzero because of these
failures; serve/qualitative/benchmark stages all succeed, and the failing
set is classified per the skill with the platform repro staged for
OPERATOR upstream filing (not filed from autonomous runs).

## Qualitative verdict: PASS

Chat model (chat_template present) judged from `/v1/chat/completions`
(`doc/vllm_integration/qualitative/`): serving chat-greedy output is
**byte-identical on all 6 prompts to the previous-stage standalone TT
control** (`doc/datatype_sweep/qualitative/tt_outputs.json`) — zero
serving-path regression — and shares 34-154-character verbatim openings
with the HF bf16 dequant control before the already-accepted BFP4-vs-bf16
divergence (datatype-sweep top-1 94%); the reasoning-style "thinking
process" preamble is the checkpoint's expected chat behavior; sampled
(temp 0.7 / top-p 0.9) coherent and on-topic; runner raw completions kept
as labeled continuation stress (coherent continuations); no repetition
loops, gibberish, wrong-language drift, or cross-request contamination;
`check_degenerate_output --scope vllm`: clean
(`doc/vllm_integration/degenerate_check.json`).

## Serving contract

- Adapter `tt/generator_vllm.py` (`NemotronHForCausalLM`, registered as
  `TTNemotronHForCausalLM` in
  `vllm/plugins/vllm-tt-plugin/src/vllm_tt_plugin/platform.py::register_tt_models`)
  delegates to `tt/generator.py` / `tt/model.py` low-level methods: traced
  decode (`_traced_step` → `ttnn_decode_forward` + the canonical
  `Sampling1D` split-sampling trace writing `tt_out_tok` into the
  persistent decode token input), traced/eager prefill
  (`prefill_tokens` / `_prefill_step_traced`), `sample_device`. No adapter
  sampling strategy, host argmax, full-logits readback, generic top-k
  fallback, or host token-feedback loop.
- vLLM owns the attention KV cache: `allocate_kv_cache` →
  `NemotronGenerator.allocate_vllm_kv_cache` rebinds the attention mixers'
  paged K/V buffers to vLLM-sized tensors (policy KV dtype BFP8) and
  switches to vLLM's row-indexed page-table geometry. Mamba recurrent
  state stays model-owned per state slot with `empty_slots`/`slot_remap`
  handling (on-device gather).
- `supports_async_decode=True` with the full split
  (`decode_forward(read_from_device=False)` → device tensor,
  `read_decode_output(async_read=True)` → `.cpu(blocking=False)` +
  event, `process_decode_output_host`), decode trace enabled
  (`trace_mode=all`); stale-token / current-position / page-table tests
  pass through the adapter
  (`tests/test_vllm_adapter.py` + `tests/test_vllm_adapter_sampled.py`,
  9/9, `doc/vllm_integration/pytest_adapter_final.log`), and the live
  `--async-scheduling` overlap run is deterministic with byte-identical
  greedy text vs sync mode (`readiness_vllm/vllm_direct_checks_async.json`).
- Served `max_model_len` **1,048,576** = `doc/context_contract.json`
  supported context (no capability reduction); KV pool 16,416 x 64-token
  blocks (`get_max_tokens_all_users` = measured 1,048,576-token capacity +
  worker padding).
- Non-aligned prompt lengths served directly: token-id prompts of length
  33/333/1000/2049 (non-divisible by tile 32 / block 64 / k_chunk 512 /
  prefill chunk 16384) succeed and are greedy-deterministic
  (`readiness_vllm/vllm_direct_checks.json`).
- Batch/concurrency coverage: `--max-num-seqs 32` server for sampling /
  qualitative / burst benchmarks (32/32 burst requests completed); 8-way
  concurrent direct burst deterministic; `--max-num-seqs 1` only for the
  primary single-user benchmark.
- Host-sampling compatibility mode exists only where vLLM chooses it
  (logprobs on this 4-device mesh, structured output, host-only params):
  the traced model step still runs and the adapter returns logits; the
  measured performance path is on-device traced split sampling
  (`sample_on_device_mode: all` enforced by the runner).
- Penalties (presence/frequency/repetition) run on device via the shared
  `Penalties1D` module over the same `Sampling1D` sampler; prompt/output
  histories are re-initialized per penalized step from vLLM's
  authoritative token history with fixed-width buckets (wedge-safe).

## Server command (recorded)

```bash
NEMOTRON_WEIGHT_CACHE=/home/ttuser/nemo35lightning/weight_cache \
python -m models.common.readiness_check.run_vllm_server \
  --model-dir models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4 \
  --hf-model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --mesh-device P300x2 --max-num-seqs 32 --max-model-len 1048576 \
  --server-timeout 3600 \
  --tt-config '{"trace_region_size": 536870912, "fabric_config": "FABRIC_1D_RING"}' \
  --additional-server-args "--hf-overrides '{\"quantization_config\":null}'"
```

(`sample_on_device_mode: all` and `block_size 64` are runner defaults;
`--max-num-seqs 1` variant for the primary benchmark; append
`--async-scheduling` inside `--additional-server-args` for the overlap
configuration. The `--hf-overrides` clears the checkpoint's modelopt
`MIXED_PRECISION` quantization_config which vLLM cannot parse and the TT
backend never uses — weights load through `tt/hf_weights.py`.)

## Limitations

- Seeded-sampling reproducibility in multi-row batches is subject to the
  sporadic `ttnn.sampling` per-core RNG divergence described above
  (platform-level; repro staged for OPERATOR). Sampled quality and greedy
  determinism are unaffected.
- A novel prompt length's first request pays eager prefill (and, on its
  second visit ≤2048 tokens, a one-time prefill-trace capture inside that
  request's TTFT); the generator's LRU (4 lengths ≤2048) then serves
  replays. Long-prompt prefill is eager-chunked (16384-token chunks).
- `test_allowed_token_ids` is unpassable for this tokenizer (special-token
  ids render empty text); the mask itself is enforced.
- `top_k` is bounded by the split sampler's gathered candidate set: k is
  clamped to 128 (32 per device x 4), and vLLM's `top_k<=0` ("all vocab")
  maps to top-128 — the generator's own documented sampling bound.
- Prefix caching not implemented (`supports_prefix_caching=False`).

## Artifacts

- `readiness_vllm/`: server.log, sampling_tests.log,
  vllm_qualitative_outputs.json, vllm_result.json, vllm_benchmark.json,
  vllm_ci_serving_result.json, vllm_ci_serving_benchmark.json,
  vllm_benchmark.log, vllm_ci_serving_benchmark.log,
  vllm_direct_checks.json, vllm_direct_checks_async.json
- `doc/vllm_integration/`: work_log.md, qualitative/ (chat outputs,
  prompt-format metadata, verdict, raw copy), degenerate_check.json,
  bench_b32_async_primary.json, bench_b32_async_ci_burst.json,
  pytest_adapter_reduced.log.gz (intermediate 6/7 run), pytest_adapter_final.log (final 9/9), repro_logs/ (raw outputs of the root-cause repro chain)
- Repros (staged for OPERATOR): `tests/repro_adapter_sampled_loop.py`,
  `tests/repro_sampling_multirow.py`, `tests/repro_logit_batch_coupling.py`
