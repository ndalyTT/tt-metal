# DeepSeek-V4-Flash-0731 TTNN autoport

Status, 2026-08-27 UTC: **selective mixed-BFP2/BFP4 deployment passes
all-resident native and vLLM generation plus the complete eight-ISL,
OSL-512 resident-server sweep. An 8,192-token program-cache epoch bound
prevents the context-shaped program residency that the first 65,536-token
warmup exposed, while preserving all eight selected BFP4 gate/up layers.**

The official unmodified checkpoint cannot fit on this four-p300c QuietBox2.
Its measured lower bound is 57,998,069,952 bytes/device against
33,910,295,552 usable bytes/device, a 24,087,774,400-byte deficit. Even the
minimum-cache stock layout is 19,839,025,760 bytes/device over budget.

The selected exact-architecture policy keeps all 43 layers and all 256 routed
experts. Routed expert gate/up tensors use TT BFP4_B in layers
`{2,27,29,32,34,36,41,42}` and TT BFP2_B in the other 35 layers. Routed down
and shared experts use TT BFP4_B; dense/control tensors retain their selected
higher precision. The maximum deployment context is 131,072 tokens at batch
one, provisioning exactly the requested 130,560-token input plus 512-token
output. Full runtime fit passed at the maximum requested 130,560-token input
plus 512-token output.

| Readiness gate | Result |
| --- | --- |
| Official checkpoint | 48 safetensor shards, pinned HF revision `7872f01b1d1fe23eabc4c98b48bffcef5a386062` |
| Real all-layer residency | 33,389,479,936 bytes/device allocated; 520,815,616 free; passed |
| Extra whole-layer precision | one additional BFP4 gate/up layer fits, but all four screened candidates regressed and were rejected |
| CPU quantization screen | original 43-layer × 100-token screen: top-1 91%, top-5 100%; final matched 20-token shortlist: selected policy 85%/100% and every fitting upgrade 70-80%/100% |
| Native TT token-out | prefill + split device sampling + two traced decode replays; passed |
| Host token feedback/logit reads | zero in traced production decode |
| Valid-tail host regression | 62 focused tests passed after the streaming KV repair |
| vLLM adapter/server benchmark regression | 18/18 passed, including device-only request validation and streamed metrics |
| vLLM end-to-end request | 32 tokens of coherent task reasoning through all 43 layers; passed |
| Final-policy resident-server sweep | 8/8 passed through ISL 130,560 with OSL 512; TPOT 150.314-150.898 ms; 6.6270-6.6528 tokens/s/user |

Implementation is under `tt/`; the dynamic vLLM TT registration bundle is
under `vllm_models/deepseek_v4_flash_0731/`; reproducible probes and benchmark
drivers are under `tests/` and `tools/`. Detailed capacity, datatype, quality,
residency, generation, and failure evidence is under `doc/`.

The final streaming-prefill repair preserves fixed 128-token compute and
collective shapes while carrying `valid_seq_len` into every persistent state
update. Synthetic padding in a partial tail block can no longer evict real KV,
compressor, or CSA-boundary rows. This corrected the 415-token Terminal-Bench
prompt path from attention PCC about 0.24 to 0.99948 and passed a full
43-layer eager token discriminator. The vLLM adapter remains fail-closed when
the plugin selects host sampling; the resident-server benchmark therefore
enforces exact OSL with `ignore_eos` and does not send host-only `min_tokens`.
Long streaming prefill also clears context-shape-specific TTNN programs only
at nonterminal 64-block (8,192-token) boundaries, after synchronizing and
releasing request-local tensors. This bounds runtime program residency without
reducing the selected eight BFP4 gate/up layers.

The vLLM bridge deliberately qualifies only the complete 4×1 mesh, batch one,
context 131,072, DP one, prefix caching off, chunked prefill off, and TT
on-device sampling. The TT model owns its heterogeneous caches; vLLM receives
a logical scheduler block table but does not allocate duplicate physical KV
banks.

The final selected-policy resident-server benchmark artifact is
`doc/vllm/vllm_server_benchmark_selective_bfp4_salience8_validtail_bounded_cache_required_sweep_osl512_20260827.json`
(SHA256 `599915a3ef7cd9ee19b21e34c391455112470769a3b1af3f48d36163f958f249`).
It covers exact ISLs 128, 1,024, 4,096, 8,192, 16,384, 32,768, 65,536, and
130,560 with OSL 512. The largest row measured TTFT 3,160,809.93 ms, TPOT
150.898 ms, E2EL 3,237,918.75 ms, 6.6270 tokens/s/user, and TTFT at 97.6186%
of E2EL. Resident model construction is excluded from every row.
`tools/run_vllm_server_benchmark.py` reproduces the same
required lengths against a resident OpenAI server with exact token-ID prompts,
streamed TTFT/TPOT/E2EL measurement, deterministic top-k-one device sampling,
and atomic per-ISL checkpoints.
