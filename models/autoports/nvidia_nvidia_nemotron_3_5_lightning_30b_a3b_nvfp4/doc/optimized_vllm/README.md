# Optimized vLLM serving — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 09. QuietBox2 Blackhole 2x p300c = 4 chips, MeshShape(1,4)
(`P300x2`), FABRIC_1D_RING, TP=4, precision config
`c00_baseline_bfp4lofi` (datatype-sweep selection, consumed by default —
server log line `precision config: c00_baseline_bfp4lofi`; the adapter
passes no explicit policy). Served `--max-model-len 1,048,576` ==
`doc/context_contract.json` supported context (no capability reduction).

**Engine mode:** all default launches of this model run with **async
scheduling resolved ON** — vLLM resolves `async_scheduling=None → True`
for this model+adapter (`supports_async_decode=True`; offline
`create_engine_config` preflight: None→True, True→True, False→False; the
explicit `--async-scheduling` flag is a no-op vs the default). BEFORE and
AFTER used identical launches, so all comparisons below are same-regime.
Stage-08 docs mislabeled flag-less launches "sync engine"; erratum
appended to `doc/vllm_integration/work_log.md`, forced-sync controls below.

## Primary single-user serving performance (headline)

Workload: `vllm bench serve`, random dataset, **128-token prompt /
128-token output / 1 request / `--max-concurrency 1`**, greedy
`--temperature 0.0`, `ignore_eos`, server `--max-num-seqs 1`, default
engine mode (async scheduling resolved ON, both rows), warmed traces
(`readiness_vllm/vllm_benchmark.json`, raw `vllm_result.json`):

| metric | BEFORE (stage 08) | AFTER (this stage) |
|---|---|---|
| **TTFT p50 / p99** | 109.25 / 109.25 ms | **109.42 / 109.42 ms** |
| **TPOT mean / p99** | 15.418 / 15.418 ms | **15.410 / 15.410 ms** |
| ITL p50 / p99 | 15.401 / 15.830 ms | 15.390 / 15.791 ms |
| aggregate output throughput | 61.90 tok/s | 61.93 tok/s |
| **decode t/s/u (1000 / mean TPOT)** | 64.86 | **64.89** |

**Verdict: the serving path was already at the optimized full-model bound
and stays there.** Optimized full-model traced token-out decode on the
same p128/g128 workload is 15.40 ms/tok = 64.95 t/s/u (TTFT 109.0 ms);
vLLM serving decode is **0.07% off that bound** — serving orchestration
adds no measurable per-token cost. Same-run adapter accounting
(NEMOTRON_VLLM_TIMING, `server.log`): per steady decode step prep
0.06–0.09 ms + non-blocking trace-replay submit 0.01 ms + read 0.02 ms,
`sync_steps` 2/192 (request boundaries only) — ~0.1 ms host work under a
15.41 ms device step, fully overlapped. No optimization change was kept:
the engine-mode candidates were measured (default async-resolved wins,
table below) and the remaining candidates have no headroom by
audit/analysis; the stage's contribution is the audit, the measured
controls, and same-harness proof the final default path reproduces the
bound (two independent final cycles: 15.414 / 15.410 ms).

Unwarmed first visit of a novel prompt length adds a one-time
prefill-trace capture to that request's TTFT (measured 650.2 / 650.0 ms
this stage, 618 ms stage 08, for length 128; subsequent requests replay
at ~109.4 ms). Long-prompt prefill is eager-chunked (16384-token chunks).

## Secondary: CI serving-burst (vLLM-nightly shape)

Workload: **100/100/32, no concurrency cap**, greedy, `ignore_eos`, server
`--max-num-seqs 32 --async-scheduling` (flag redundant with default
resolution; both rows same regime)
(`readiness_vllm/vllm_ci_serving_benchmark.json`) — capacity/nightly-parity
evidence only, not headline decode t/s/u (burst admission + serialized
prefills dominate TPOT/TTFT):

| metric | BEFORE | AFTER |
|---|---|---|
| aggregate output throughput | 309.77 tok/s | 304.65 tok/s (-1.7%; repeat run this stage: 303.14 — run-to-run variance) |
| TPOT mean / p99 | 54.50 / 86.49 ms | 54.82 / 87.96 ms |
| ITL p50 / p99 | 50.67 / 130.33 ms | 50.66 / 140.95 ms |
| TTFT p50 / p99 | 5083 / 5084 ms | 5231 / 5232 ms |
| completed | 32/32 | 32/32 |

## Engine-mode controls (forced sync via `--no-async-scheduling`)

Genuine sync controls, log-verified "Asynchronous scheduling is disabled"
(`candidates/server_*_forced_sync.log.txt`):

| workload | default (async-resolved) | forced sync | conclusion |
|---|---|---|---|
| B=1 primary 128/128/1, warmed | TPOT **15.410** ms (64.89 t/s/u), TTFT 109.42 | TPOT 15.851 ms (63.09), TTFT 109.61 | default is **2.9% faster**; kept |
| CI burst 100/100/32, B=32 | **304.65** tok/s (D2; D: 303.14), TTFT p50 5231 | 298.70 tok/s, TTFT p50 5370 | mode effect ≈1.5–2%; default kept |
| B=32 single-user 128/128/1 | TPOT 43.58 / 43.74 ms | TPOT 45.94 ms | inside the ~40–52 ms B=32 variance band (stage-08 runs: 40.2 / 51.4) — batch-32 MoE device cost + variance, not a mode effect |

**Historical correction:** stage-08 reported burst "sync 230.8 vs async
309.8 tok/s (+34%)". With async genuinely off, this stage measures 298.7
tok/s — the 230.8 run does not reproduce and its attribution to the
scheduling flag is **refuted** (that run's server log is gone; plausibly a
different mid-stage-08 working-tree state). The explicit flag itself is a
no-op vs the default (A/A at B=1: 15.405 vs 15.410/15.418 ms).

## Candidate table (optimize-in-place work)

| candidate | evidence | verdict |
|---|---|---|
| engine scheduling mode, B=1 primary | measured A/B: default async-resolved 15.410 ms vs forced sync 15.851 ms; explicit flag A/A 15.405 ms | **default kept** (fastest); no code change |
| engine scheduling mode, burst | measured: 303–305 vs 298.7 tok/s | default kept; ≈no headroom either way |
| merge model + sampler traces into one `execute_trace` | submit cost is 0.01 ms *overlapped* host enqueue; TPOT == device bound | rejected by analysis — no headline gain possible; separate traces required by penalties/host-sampling modes |
| trim prep (page-table `torch.equal` mirror compare) | prep 0.06–0.09 ms, overlapped | rejected by analysis — removing the compare forces per-step writes (contract violation) or staleness risk |
| burst prefill batching / chunked prefill | stage-05 model contract: mamba integrates pad rows → sequential prefill; plugin force-disables chunked prefill for non-chunking model types | rejected — model/platform contract, not serving orchestration |
| B=32 decode TPOT reduction | ~40–52 ms band across runs and engine modes (controls above) | out of scope — batch-32 MoE expert-union device cost; decoder-stack work; batch-1 is the headline target |
| TTFT reduction | serving 109.42 ms vs standalone 109.0 ms | rejected — no serving-side overhead to remove (traced prefill inherited from stage 06) |

## Serving-contract status (all verified on the AFTER runs)

- **Async decode split**: `supports_async_decode=True` and vLLM exercises
  it — the default engine mode resolves async scheduling ON because of
  this capability; `decode_forward(read_from_device=False)` returns the
  persistent device token tensor; `read_decode_output(async_read=True)` =
  `.cpu(blocking=False)` + event; `process_decode_output_host` formats.
  Decode replays via `ttnn.execute_trace(..., blocking=False)` (model
  trace + canonical `Sampling1D` split-sampling trace, `tt_out_tok` →
  persistent decode token input).
- **On-device sampling** (`sample_on_device_mode: all`, runner-enforced):
  no host greedy/top-1 argmax, no full-logits readback, no eager sampling
  in the measured path; eager decode raises in the adapter. Host-sampling
  exists only as the vLLM-chosen compatibility mode (logprobs on this
  4-device mesh, structured output, host-only params) and is not the
  measured path.
- **Persistent trace inputs**: token/position advance on device
  (`tt_out_tok` feedback + `plus_one`); page table mirror-compared and
  written only on change; sampler k/p/temp key-cached; seeds written only
  for sampled rows. Steady steps: zero host writes (`sync_steps` 2/192).
- **Stale-input coverage**: fresh 9/9 pass this stage
  (`pytest_adapter_stage09.tail.log`) — changed token/current-position,
  changed AND unchanged page tables, garbage-stale-input immunity, mamba
  slot_remap, async==sync tokens, penalties, non-aligned lengths.
- **Non-aligned prompt lengths preserved**: token-id prompts of length
  33/333/1000/2049 serve and are greedy-deterministic — fresh this stage
  (`readiness_vllm/vllm_direct_checks.json`); 8-way concurrent burst
  deterministic. No aligned-only fast path was introduced (no code
  change). (`vllm_direct_checks_async.json` is the stage-08 artifact,
  unchanged; kept for history.)
- **Batch capability preserved**: `--max-num-seqs 32` server used for
  sampling/qualitative/burst (32/32 burst completed); `--max-num-seqs 1`
  only for the primary profile.
- **Sampling tests** (full profile, B=32 default-mode server): 61 passed /
  11 failed / 1 skipped — same counts and same *classified family* as
  stage 08 (family-identical; 2+2 parameterizations drifted inside the
  seeded-reproducibility family, exact list in work_log Step 6 — drift is
  expected from the staged sporadic `ttnn.sampling` per-core RNG platform
  bug, whose flaky membership stage 08 already documented). The penalty
  margin pair (penalties proven live) and `test_allowed_token_ids`
  (tokenizer artifact; mask proven enforced) match exactly. No new
  failure modes; correctness/logprobs/isolation/structured-output/variety
  all pass.
- **Qualitative**: chat-format greedy **byte-identical on all 6 prompts**
  to the stage-08 control (itself byte-identical to the datatype-sweep
  standalone TT control) — zero serving regression
  (`doc/optimized_vllm/qualitative/`); sampled coherent; degenerate check
  clean (`degenerate_check.log`).
- **No profiler collection**: no Tracy / `tt-perf-report` /
  `TT_METAL_DEVICE_PROFILER` / live-server or adapter profiler /
  `ttnn.ReadDeviceProfiler` anywhere in this stage (intentional, per
  skill; `perf_summary.json` device-time fields are null with the reason).
- **Cleanup**: graceful shutdowns, process audit clean after every cycle,
  bounded `tt-smi -r` between cycles, all 4 chips healthy at stage end.

## Commands (recorded)

Primary AFTER (hold-open + attach benchmark twice; warmed run kept; no
scheduling flag — default resolves async ON, identical to BEFORE):

```bash
NEMOTRON_WEIGHT_CACHE=/home/ttuser/nemo35lightning/weight_cache \
NEMOTRON_VLLM_TIMING=1 \
python -m models.common.readiness_check.run_vllm_server \
  --model-dir models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4 \
  --hf-model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --mesh-device P300x2 --max-num-seqs 1 --max-model-len 1048576 \
  --server-timeout 3600 --stages serve \
  --tt-config '{"trace_region_size": 536870912, "fabric_config": "FABRIC_1D_RING"}' \
  --additional-server-args "--hf-overrides '{\"quantization_config\":null}'"
# then, twice (first visit warms the length-128 prefill trace):
python -m models.common.readiness_check.run_vllm_server \
  --model-dir ... --hf-model ... \
  --stages benchmark --no-benchmark-ci-serving --server-url http://localhost:8000
```

CI burst AFTER: same launch with `--max-num-seqs 32` and
`--additional-server-args "--async-scheduling --hf-overrides
'{\"quantization_config\":null}'"` (flag redundant; kept to mirror the
BEFORE command exactly), `--stages serve,benchmark`.
Sampling/qualitative AFTER: `--max-num-seqs 32` default-mode hold-open +
attached `--stages sampling --sampling-profile full` and
`--stages qualitative`, plus `tests/vllm_direct_checks.py` and
`tests/vllm_chat_qualitative.py` against the live server.
Forced-sync controls: same launches with `--no-async-scheduling` in
`--additional-server-args`.

## Limitations

- Decode is at the optimized full-model layer-stack bound; further decode
  gains require mamba op-count reduction (decoder-stack scope).
- Novel prompt length first-visit TTFT includes eager prefill (+ one-time
  trace capture ≤2048); LRU holds 4 traced lengths.
- Seeded sampled-request reproducibility is subject to the staged
  `ttnn.sampling` per-core RNG platform bug; on this serving config it
  affects seeded sampled requests generally (the 32-row sampler draws on
  padding rows too, so batch-1 seeded requests on the B=32 server also
  flake). Greedy is deterministic everywhere probed.
- `top_k` clamped to 128 (32 per device × 4, the split sampler's gathered
  candidate bound); prefix caching not implemented.

## Artifacts

- `readiness_vllm/` (AFTER, final state): `vllm_result.json`,
  `vllm_benchmark.json` (+`.log`) = warmed B=1 default-mode primary
  (cycle A2); `vllm_ci_serving_result.json`,
  `vllm_ci_serving_benchmark.json` (+`.log`) = B=32 async burst (cycle
  D2); `sampling_tests.log`, `vllm_qualitative_outputs.json`,
  `vllm_direct_checks.json` (fresh), `vllm_direct_checks_async.json`
  (stage-08 artifact, unchanged), `server.log` (cycle-A2 primary server).
- `doc/optimized_vllm/`: `work_log.md`, `perf_summary.json`, `before/`
  (stage-08 BEFORE snapshot), `candidates/` (explicit-flag A/A,
  forced-sync B=1 + B=32 controls with their server logs, B=32 async
  primary runs, first-visit runs), `qualitative/` (chat outputs + prompt
  format), `degenerate_check.log`, `pytest_adapter_stage09.tail.log`.
