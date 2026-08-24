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

The adapter/benchmark host suite currently passes 13/13. The vLLM 0.25 runner
supplies one start position per request, so an uncached batch-one prefill is
`tensor([0])`. A nonzero value is accepted only when it equals the adapter's
active decode position and the scheduled slice is exactly one token; all other
prefix/chunk offsets remain fail-closed.
