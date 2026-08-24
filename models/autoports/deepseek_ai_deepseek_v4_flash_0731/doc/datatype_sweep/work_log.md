# Datatype-sweep work log

## 2026-08-23

- Confirmed from measured tensor residency that stock BFP4 routed experts alone
  require 38,956,695,552 B/device and cannot fit the 33,910,295,552-byte usable
  p300c allocation once any other model state is included.
- Compared local and Hugging Face alternatives. Rejected REAP because it removes
  96 experts, MLX 2.44 bpw because it is runtime-incompatible and reports a
  material quality drop, GGUF because it is runtime-incompatible, and NVFP4
  because its size does not solve residency.
- Derived an exact-architecture candidate: BFP2_B only for routed W1/W3,
  BFP4_B routed W2/shared experts, and two shared RoPE table pairs at the exact
  maximum requested total length of 131,072.
- Calculated a 31,267,920,576 B/device lower bound and 2,642,374,976-byte
  difference below measured usable DRAM. This is explicitly not an allocator or
  runtime fit proof.
- Added `tools/run_quantized_reference_cpu.py`. Its first BFP2 emulator followed
  an older helper's two-stage interpretation and disagreed with the built host
  packer on about 28% of values. Inspection of
  `tt_metal/impl/data_format/blockfloat_common.cpp` showed that the built path
  rounds the aligned 24-bit magnitude directly to one bit with RNE. The runner
  now implements that source-literal behavior and its self-test has zero
  mismatches against built `pack_bfp2`/`unpack_bfp2`.
- Ran reduced one-layer autoregressive and teacher-forced diagnostics. The
  first token was preserved; the second autoregressive token diverged. With
  teacher forcing, target ranks were 1 and 5, so the diagnostic measured top-1
  50% and top-5 100%. It is not selection evidence.
- Started the complete 43-layer, 100-token teacher-forced screen against the
  frozen official-checkpoint CPU control. The first full prefill took about 386
  seconds; decode steps then took about 23--24 seconds each. The runner updates
  `aime24_gate_up_bfp2_teacher_forced_cpu.json` atomically after every token.
- Audited runtime feasibility. `DataFormat::Bfp2_b` and host BFP2 packing exist,
  but TTNN has no `DataType::BFLOAT2_B`/`ttnn.bfloat2_b` tensor dtype in this
  revision. A real runtime requires a scoped core datatype addition and device
  sparse-matmul proof; this is now an explicit gate, not an assumed capability.
- Completed the exact 43-layer, 100-token teacher-forced screen. Routed W1/W3
  BFP2_B preserves 91% top-1, 100% top-5, and 100% top-100 agreement against
  the frozen official-checkpoint CPU teacher, passing the predeclared quality
  gates.
- Added scoped public TTNN BFLOAT2_B support, including host tile conversion,
  serialization plumbing, Python exposure, and matmul low-precision admission.
  The full `ttnn` build passed. A canonical 32x32 tile round-tripped exactly as
  320 packed bytes; unsupported raw-buffer and pad/unpad paths remain closed.
- Passed indexed sparse-matmul quantized-golden tests on p300c with 16 experts,
  256 experts, and the complete 4x1 tensor-parallel deployment layout. The TP4
  test replicates activations/routing, shards all 256 expert weights across
  width, concatenates the result, and matches the canonical quantized golden.
- Added immutable stock and `quietbox2_mixed_bfp2` policies. Quantized admission
  requires exactly 43 layers, batch one, and context 131,072; only routed
  gate/up becomes BFP2_B, while routed down/shared experts remain BFP4_B and
  the two RoPE variants are shared. Capacity and policy tests pass 44/44.
- Passed the real all-layer residency gate after a clean four-device reset.
  All 43 layers were simultaneously resident. The allocator reported
  31,040,899,072 bytes/device allocated, 2,869,396,480 free, and a
  2,866,637,824-byte largest contiguous free block after a 1,410.571-second
  build. Provenance records BFP2_B routed gate/up, BFP4_B routed down/shared
  weights, and exactly one RoPE cos/sin/transform object per compressed or
  uncompressed group. Generation remains a separate open gate.
- Passed the first complete-model generation gate after a second clean reset.
  The five-token prefill took 3.819 seconds; full-logit and split-device greedy
  both selected token 67. Two traced model and sampler replays emitted 20366
  and 260 with exact position increments 5 -> 6 -> 7, zero host-logit reads,
  and zero host token-feedback writes.
- Added a self-contained `EXTRA_MODELS_DIR` bundle for the official
  `DeepseekV4ForCausalLM` architecture. It keeps all code in tt-metal, owns
  the heterogeneous cache allocation, and rejects unqualified batch, DP,
  context, prefix/chunked-prefill, host-sampling, and async modes. Eight
  host-only metadata and admission tests pass; an actual vLLM server run is
  still required.
- Installed the local `vllm-tt-plugin` checkout into tt-metal's `python_env`
  with vLLM `0.25.1+empty`. Host discovery activates the TT platform, registers
  the dynamic `TTDeepseekV4ForCausalLM` class, and resolves the pinned local
  checkpoint at the exact 131,072-token context.
- The first complete vLLM smoke loaded the 43-layer model but failed during
  engine KV planning: the plugin's generic fallback asserts that MLA cannot
  coexist with a sliding window. The saved failure is
  `doc/vllm/vllm_smoke_hello_2_20260823.json`; this is scheduler metadata, not
  a model residency failure.
- Added the plugin-supported `get_kv_cache_spec` hook to the tt-metal dynamic
  model class. It advertises one uniform logical scheduler table while the TT
  model retains its heterogeneous physical cache banks, avoiding duplicate
  allocation and leaving the `vllm-tt-plugin` checkout unchanged. Added exact
  prompt-length and vLLM 0.25 timing-metric tests; the adapter suite passed
  11/11 before the next contract test was added.
- The clean-device retry passed cache initialization at 131,072 tokens (1,025
  logical 128-token blocks) and reached request execution, then failed because
  the adapter's original prefill-position check rejected the runner's
  per-request start-position tensor. The complete failure is preserved as
  `doc/vllm/vllm_smoke_hello_2_retry1_20260823.{log,json}`.
- Audited the vLLM 0.25 prefill call contract before retrying. For one uncached
  request the runner supplies `tensor([0])`, sourced from
  `num_computed_tokens_cpu`; it does not supply a per-token vector. Retry 2
  accepted that input, completed the initial TT prefill and sampling work, then
  failed on the next scheduler step at nonzero `start_pos`.
- Traced retry 2's failure to the plugin's normal-decode classifier. After the
  first output token, `num_computed_tokens` equals the prompt length while the
  persistent `num_tokens` includes that output token; the plugin therefore
  treats the one-token decode as a prefill continuation. The tt-metal adapter
  now recognizes only the exact sequential shape (`start == active_position`
  and `prompt_len == start + 1`) and delegates it to the existing traced decode
  path. It rejects real chunks, gaps, inactive state, and other offsets. The
  plugin checkout remains clean and the expanded host suite passes 13/13.
- Retry 3 passed end-to-end through vLLM 0.25.1: prompt token `[19923]`
  generated `[21133, 438]` (`World =`) with finish reason `length` in 3.981
  seconds after a 1,433.703-second model startup. The JSON and complete terminal
  capture are `doc/vllm/vllm_smoke_hello_2_retry3_20260824.{json,log}`; their
  SHA-256 hashes are `b87029001d727b1dada1d95c5b1884f2cb4df089ffe93745e9bb6e6d750d313d`
  and `f8206153eaf2d71028a12bfdf05203c8ba75cf9e09235e23340b21ca770056a2`.
- Offline `LLM` defaults to `disable_log_stats=True`, so the smoke correctly
  proved generation but returned no timing object. Both local drivers now set
  `disable_log_stats=False`; the eight-ISL benchmark is running with the five
  requested derived metrics checkpointed after every completed row.
