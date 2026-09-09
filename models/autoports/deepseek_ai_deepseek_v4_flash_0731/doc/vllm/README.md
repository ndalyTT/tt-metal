# vLLM qualification evidence

The DeepSeek V4 Flash bundle is loaded dynamically from `../../vllm_models/`
through the vLLM TT plugin's `EXTRA_MODELS_DIR` contract. The standalone
plugin checkout is pinned at `e3fc84941bf7a1d0df32aae2c50d539259c925f0`
and remains unmodified.

Qualified configuration:

- complete `(4, 1)` p300c mesh, `FABRIC_1D_RING`, relaxed initialization;
- internal TP4 and vLLM DP1;
- max model length 131,072, max sequences 1, block size 128;
- prefix caching and chunked prefill disabled;
- on-device sampling and decode tracing enabled for all steps;
- model-owned heterogeneous cache banks with one logical vLLM scheduler table.

## Attempts

`vllm_smoke_hello_2_20260823.json` records the first complete load's failure.
The model was resident, but the plugin's generic scheduler-cache path rejected
the Hugging Face configuration's MLA/sliding-window combination. The tt-metal
adapter now implements the plugin-supported `get_kv_cache_spec` hook and
publishes only a uniform logical block table; it does not allocate a second
physical cache.

`vllm_smoke_hello_2_retry1_20260823.log` is the complete terminal capture for
the first clean-device retry. It passed vLLM cache initialization at the exact
131,072-token context (1,025 logical 128-token blocks), then reached request
execution and failed because the adapter rejected the runner's per-request
start-position tensor. The corrected retry 2 is captured as
`vllm_smoke_hello_2_retry2_20260824.{log,json}`.

Retry 2 accepted the initial `tensor([0])`, completed first-token prefill and
sampling, then failed when the plugin presented the next normal decode as a
prefill with nonzero `start_pos`. Source and runtime evidence agree on the
cause: the plugin compares computed tokens with prompt-plus-output history, so
that history stays one token ahead during decode. The adapter keeps the plugin
checkout clean and accepts only this exact one-token sequential continuation,
routing it to the existing traced decode method. The 13/13 host suite covers
the accepted shape and rejection of true chunked-prefill shapes.

`vllm_smoke_hello_2_retry3_20260824.json` is the first passing vLLM artifact.
It records prompt token `[19923]`, output tokens `[21133, 438]` (`World =`),
finish reason `length`, 3.981 seconds request wall time, and 1,433.703 seconds
startup. JSON SHA-256 is
`b87029001d727b1dada1d95c5b1884f2cb4df089ffe93745e9bb6e6d750d313d`;
the complete `.log` SHA-256 is
`f8206153eaf2d71028a12bfdf05203c8ba75cf9e09235e23340b21ca770056a2`.
The shutdown-only CPU-accelerator cleanup traceback occurs after command exit
0 and does not invalidate the passed request.

## Performance method

`../../tools/run_vllm_benchmark.py` loads once and measures exact tokenized
prompts at ISL 128, 1,024, 4,096, 8,192, 16,384, 32,768, 65,536, and 130,560,
always with OSL 512. One request at the same ISL with OSL 2 is excluded as a
compile warmup. Prefix caching is off and every row is checkpointed atomically.

- TTFT ms = `RequestStateStats.first_token_latency * 1000`.
- TPOT ms = `(last_token_ts - first_token_ts) * 1000 / (OSL - 1)`.
- E2EL ms = wall time around synchronous `LLM.generate * 1000`.
- t/s/u = `1000 / TPOT ms` for batch/concurrency one.
- TTFT % E2EL = `100 * TTFT ms / E2EL ms`.

The adapter/benchmark host suite currently passes 18/18. The vLLM 0.25 runner
supplies one start position per request, so an uncached batch-one prefill is
`tensor([0])`. A nonzero value is accepted only when it equals the adapter's
active decode position and the scheduled slice is exactly one token; all other
prefix/chunk offsets remain fail-closed.

## Post-qualification valid-tail and server-mode update (2026-08-27)

Terminal-Bench exposed a prompt-length-specific corruption that the original
exact-multiple-of-128 benchmark did not cover. A 415-token prompt executes as
four fixed 128-token blocks. The old cache path persisted 97 synthetic padding
rows from the final block and evicted 96 real rows from the five-page local KV
ring. The retained repair passes `valid_seq_len` through fixed-shape streaming
prefill and persists only page-rounded prefixes containing real tokens into
KV, bounded compressor state, and CSA boundary state.

Post-repair gates include 62 focused host tests, bit-exact layer-0 cache state,
attention-head PCC 0.99948394, full layer-0 output PCC 0.9982314, a passing
43-layer eager token discriminator, and minimum CPU-versus-TT layer-state PCC
0.937118 with no layer below 0.90. The real vLLM path generated 32 coherent
tokens with TTFT 12,842.96 ms, TPOT 201.10 ms, E2EL 19,077.22 ms, 4.97275
tokens/s/user, and TTFT at 67.3209% of E2EL. Evidence is in
`terminal_native_write_compressor_fixedshape_validtail_vllm_32_20260826.json`.

`../../tools/run_vllm_server_benchmark.py` measures the required eight ISLs
against an already resident OpenAI server. It sends exact token-ID prompts,
uses streaming token arrival timestamps for TTFT/TPOT/E2EL, and atomically
checkpoints each row. The request selects deterministic device sampling with
`temperature=0`, `top_p=1`, `top_k=1`, and `seed=0`.

`vllm-tt-plugin` classifies `min_tokens`, structured output, and active
host-only logits processors as host-sampling requests. This bridge deliberately
fails closed when such a request reaches its on-device-only model path. The
resident-server benchmark enforces exact OSL with `max_tokens` plus
`ignore_eos`, without `min_tokens`. The adapter and both benchmark clients now
pass 18 focused host tests; Harbor's DeepSeek encoder/parser/Terminus suite
passes 73 tests.

The final selective policy's first resident-server sweep passed the first six
ISLs through 32,768. Its excluded 65,536 warmup then crossed into previously
unseen HCA/CSA workspace shapes and exhausted the remaining DRAM with
unbounded TTNN program residency. Streaming prefill now synchronizes, releases
block-local tensors, and clears the program cache only at nonterminal 64-block
(8,192-token) epoch boundaries. This preserves all eight selected BFP4
gate/up layers while bounding context-specific programs. The replacement
resident-server sweep passed all eight required ISLs through 130,560 with OSL
512. Its final row measured TTFT 3,160,809.93 ms, TPOT 150.898 ms, E2EL
3,237,918.75 ms, 6.6270 tokens/s/user, and TTFT at 97.6186% of E2EL. The
atomic artifact is
`vllm_server_benchmark_selective_bfp4_salience8_validtail_bounded_cache_required_sweep_osl512_20260827.json`
(SHA256 `599915a3ef7cd9ee19b21e34c391455112470769a3b1af3f48d36163f958f249`).
