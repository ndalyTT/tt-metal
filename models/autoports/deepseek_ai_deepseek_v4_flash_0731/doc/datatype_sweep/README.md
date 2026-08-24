# DeepSeek-V4-Flash-0731 QuietBox2 precision qualification

Status: the mixed-BFP2 precision candidate passed its CPU quality, TT device
correctness, complete 43-layer residency, and initial complete-model traced
generation gates. vLLM end-to-end serving and the requested benchmark matrix
remain in progress.

This stage is separate from the stock full-model Stage 6 result. The official
304B checkpoint, unchanged architecture, and all 256 routed experts remain the
target. Stock BFP4 expert residency is a proven hard physical failure on the
four p300c devices, so this stage is qualifying a user-authorized precision and
RoPE-residency change. It must not retroactively label the stock configuration
as runnable.

## Candidate review

| Candidate | Local/remote evidence | Decision |
|---|---|---|
| Official checkpoint, current TT BFP4 expert policy | Exact measured lower bound is 57,998,069,952 B/device at 1M context and 53,749,321,312 B/device at minimum cache versus 33,910,295,552 usable | Rejected: hard physical limit |
| [`mlx-community/DeepSeek-V4-Flash-0731-2.4bit-mixed`](https://huggingface.co/mlx-community/DeepSeek-V4-Flash-0731-2.4bit-mixed) | 2.44 bpw / about 92.8 GB; MLX-specific; card reports MMLU-Pro 0.573 versus 0.647 BF16 API | Not selected: incompatible runtime and material published quality loss |
| [`0xSero/DeepSeek-V4-Flash-0731-REAP`](https://huggingface.co/0xSero/DeepSeek-V4-Flash-0731-REAP) | Keeps 160 of 256 routed experts | Rejected: expert-pruned derivative, not a quantization of the requested exact architecture/checkpoint |
| [`YTan2000/R2-DeepSeek-V4-Flash-0731-TQ3_4S`](https://huggingface.co/YTan2000/R2-DeepSeek-V4-Flash-0731-TQ3_4S) | About 91 GB GGUF; routed gate/up use very low bit-width groups and down projections use mixed q2/q3 groups | Research input only: incompatible GGUF/custom runtime, but it motivates separating gate/up from down precision |
| NVFP4 conversions | Roughly 160--176 GB and primarily lossless format transcodes | Rejected for residency: not enough compression |
| Official checkpoint, routed W1/W3 in TT BFP2_B, routed W2 and shared experts in BFP4_B | Exact architecture; 100-token teacher-forced top-1/top-5/top-100 agreement is 91%/100%/100%; host, p300c TP4, residency, and initial full-model generation gates pass | Selected deployment precision; vLLM and full benchmark qualification remain |

No Hugging Face or GitHub repository has been modified. The official, REAP,
and MLX checkpoints were downloaded locally only.

## Leading capacity policy

The benchmark contract's longest request is ISL 130,560 plus OSL 512, exactly
131,072 tokens. The current proposal therefore uses one explicit 131,072-token
deployment context, retains every accepted dense/control/cache dtype, and makes
only these residency changes:

- all 43 layers: packed routed W1/W3 gate/up weight tensor changes from TT
  BFP4_B to TT BFP2_B;
- routed W2/down and all shared experts remain TT BFP4_B;
- the two mathematically distinct RoPE table pairs (compressed and
  uncompressed) are shared across layers and generated for 131,072 positions;
- all 256 routed experts, routing, architecture, official checkpoint values,
  BF16 activations/CCL, BFP8 cache, FP32 mHC/router state, and all-resident
  execution remain unchanged.

Exact per-device lower-bound arithmetic from the measured selected layouts:

| Component | Bytes/device |
|---|---:|
| Routed W1/W3 in BFP2_B | 14,428,405,760 |
| All weights excluding RoPE after W1/W3 conversion | 30,082,144,768 |
| Two shared 131,072-position RoPE pairs plus transform | 67,110,912 |
| Exact 43-layer BFP8 cache at 131,072 | 541,220,896 |
| Decode constants | 45,545,632 |
| Sharded terminal tensors | 531,898,368 |
| Required lower bound | 31,267,920,576 |
| Measured usable p300c DRAM | 33,910,295,552 |
| Lower-bound headroom | 2,642,374,976 |

The 2.64 GB difference is not yet a fit proof because activations, trace and
sampler buffers, scratch, program state, and allocator slack are excluded.
The real all-layer constructor passed on the complete 4x1 p300c mesh. It kept
all 43 layers resident, allocated 31,040,899,072 bytes/device (28.909 GiB), and
left 2,869,396,480 bytes/device (2.672 GiB) free, including a largest contiguous
free allocation of 2,866,637,824 bytes. Build/quantize/upload took 1,410.571
seconds. The artifact also proves BFP2_B routed gate/up, BFP4_B routed
down/shared weights, and one shared cos/sin/transform object in each of the two
RoPE groups.

The subsequent complete-model generation artifact also passed. A five-token
official prompt prefetched in 3.819 seconds, canonical split greedy exactly
matched the explicit full-logit greedy token (67), and two traced model plus
sampler replays produced tokens 20366 and 260 at exact positions 5, 6, and 7.
The runtime audit records two model trace replays, two sampler trace replays,
zero host-logit reads, and zero host token-feedback writes. This proves the
native generator path, but vLLM serving and the full benchmark matrix still
must pass before the deployment is complete.

## Accuracy gates

The default datatype-sweep acceptance gates are top-1 agreement at least 90%
and top-5 agreement at least 98%, with top-100 also reported. The teacher is the
fresh 100-token official-checkpoint CPU control in
`../full_model/aime24_hf_reference_100_cpu.json`. The candidate runner imports
the official model source unchanged through the frozen CPU kernel translations
and inserts the exact TT BFP2_B pack/unpack semantics only at routed W1/W3.

`run_quantized_reference_cpu.py --self-test` matched the built
`pack_bfp2`/`unpack_bfp2` host implementation bit-for-bit. The initial one-layer
screen is diagnostic only: its two teacher-forced tokens measured top-1 50%
and top-5 100%. The complete exact-43-layer, 100-token teacher-forced screen is
recorded in `aime24_gate_up_bfp2_teacher_forced_cpu.json`: top-1 agreement is
91%, top-5 is 100%, and top-100 is 100%. It passes the predeclared 90%/98%
top-1/top-5 gates.

## Runtime enablement finding

The scoped TTNN runtime addition is now implemented locally: public
`DataType::BFLOAT2_B`/`ttnn.bfloat2_b`, host tile pack/unpack and conversion,
serialization plumbing, and low-precision matmul admission. Unsupported raw
buffer and pad/unpad paths still fail closed.

The canonical 32x32 host tile round-trip is exactly 320 bytes and reproduces
the quantized golden. Indexed sparse matmul passed quantized-golden tests with
16 and 256 experts. The deployment-layout gate also passed on the complete 4x1
p300c mesh: replicated activations/routing, the 256-expert BFP2_B weight sharded
across tensor-parallel width, and concatenated output matched the canonical
quantized golden.

The model policy is an explicit immutable `quietbox2_mixed_bfp2` deployment
mode. It admits only all 43 layers, batch one, and context 131,072; it changes
only routed gate/up to BFP2_B, keeps routed down/shared experts BFP4_B, and
shares the two RoPE variants. Stock mode and its hard physical failure remain
separate. The local capacity/policy suite passes 44 tests.

A self-contained vLLM bundle now lives under `vllm_models/`. The TT plugin's
`EXTRA_MODELS_DIR` hook can register the checkpoint's exact
`DeepseekV4ForCausalLM` architecture without modifying the plugin repository.
The bridge fails closed outside batch one, DP one, exact context 131,072, and
on-device sampling; its host-only metadata/admission/cache-contract and
benchmark-helper suite passes 13 tests. End-to-end vLLM execution is not
claimed yet.

## Open gates

- extend the initial complete-model trace/sampler pass into the required
  top-k, qualitative, 100-token, and non-degeneracy gates;
- integrate the selected path into vLLM and run every requested ISL at OSL 512.
