# DeepSeek-V4-Flash-0731 TTNN autoport

Status, 2026-08-24 UTC: **mixed-BFP2 deployment passes all-resident native and
vLLM generation plus the complete eight-ISL, OSL-512 latency sweep.**

The official unmodified checkpoint cannot fit on this four-p300c QuietBox2.
Its measured lower bound is 57,998,069,952 bytes/device against
33,910,295,552 usable bytes/device, a 24,087,774,400-byte deficit. Even the
minimum-cache stock layout is 19,839,025,760 bytes/device over budget.

The selected exact-architecture policy keeps all 43 layers and all 256 routed
experts. Routed expert gate/up tensors use TT BFP2_B; routed down and shared
experts use TT BFP4_B; dense/control tensors retain their selected higher
precision. The maximum deployment context is 131,072 tokens at batch one, so
the requested 130,560-token input plus 512-token output fits exactly.

| Readiness gate | Result |
| --- | --- |
| Official checkpoint | 48 safetensor shards, pinned HF revision `7872f01b1d1fe23eabc4c98b48bffcef5a386062` |
| Capacity calculation | 31,267,920,576-byte lower bound/device; 2,642,374,976-byte calculated headroom |
| Real all-layer residency | 31,040,899,072 bytes/device allocated; 2,869,396,480 free; passed |
| CPU quantization screen | 43 layers × 100 tokens: top-1 91%, top-5 100%, top-100 100%; passed |
| Native TT token-out | prefill + split device sampling + two traced decode replays; passed |
| Host token feedback/logit reads | zero in traced production decode |
| Final host regression | 59/59 passed across decoder, full-model, vLLM adapter, and capacity tests |
| vLLM end-to-end request | `Hello` -> two tokens (`World =`); passed |
| Eight-ISL, OSL-512 latency sweep | 8/8 passed; TPOT 140.334-140.613 ms; 7.1117-7.1258 tokens/s/user |

Implementation is under `tt/`; the dynamic vLLM TT registration bundle is
under `vllm_models/deepseek_v4_flash_0731/`; reproducible probes and benchmark
drivers are under `tests/` and `tools/`. Detailed capacity, datatype, quality,
residency, generation, and failure evidence is under `doc/`.

The vLLM bridge deliberately qualifies only the complete 4×1 mesh, batch one,
context 131,072, DP one, prefix caching off, chunked prefill off, and TT
on-device sampling. The TT model owns its heterogeneous caches; vLLM receives
a logical scheduler block table but does not allocate duplicate physical KV
banks.

The final compile-warm benchmark artifact is
`doc/vllm/vllm_benchmark_required_sweep_osl512_20260824.json` (SHA256
`72d69145bf0b8d9b6c14720cdab4336df629c16d68d54bb07dd8d901189f6be7`).
It covers exact ISLs 128, 1,024, 4,096, 8,192, 16,384, 32,768, 65,536, and
130,560 with OSL 512. The largest row measured TTFT 3,016,893.27 ms, TPOT
140.551 ms, E2EL 3,088,715.46 ms, 7.1149 tokens/s/user, and TTFT at 97.6747%
of E2EL. Cold model construction was 1,421.65 seconds and is excluded from
each measured row.
