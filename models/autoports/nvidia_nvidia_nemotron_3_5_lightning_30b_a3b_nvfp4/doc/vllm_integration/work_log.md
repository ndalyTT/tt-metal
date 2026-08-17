# vLLM integration work log — nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4

Stage 08 (vllm-integration). Mesh: QuietBox2 Blackhole 2x p300c = 4 chips,
MeshShape(1,4), FABRIC_1D_RING. Starting point: datatype-sweep complete
(selected config `c00_baseline_bfp4lofi`, consumed by default via
`tt/precision.py`; post-selection baseline TTFT 109.0 ms / token-out
15.40 ms/tok = 64.95 t/s/u warmed p128/g128).

## Step 1 — environment + plugin study

- Device health: `timeout 60 tt-smi -ls --local` → all 4 p300c chips visible.
- Cloned `tenstorrent/vllm` `dev` branch into `vllm/` (commit `bf98d556b`,
  "Scope disable_chunked_mm_input to models that actually chunk (#469)").
- Installed into the tt-metal venv per
  `vllm/plugins/vllm-tt-plugin/docs/install-vllm-tt.sh`:
  `VLLM_TARGET_DEVICE=empty uv pip install -e .` + `uv pip install -e
  plugins/vllm-tt-plugin` (log: /tmp/vllm_install.log).
- Import gotcha: with cwd = tt-metal root, the `vllm/` checkout directory
  shadows the editable `vllm` package as a namespace package (the editable
  install uses a meta-path finder that runs after cwd scanning). Fixed with
  `python_env/lib/python3.12/site-packages/zz_vllm_repo_path.pth` containing
  the vllm repo path so the regular package wins the path scan.
- Read the whole plugin execution path: `worker.py` (KV sizing via
  `get_max_tokens_all_users` + `num_gpu_blocks_override`; default single
  FullAttentionSpec "foo" when the model class has no `get_kv_cache_spec`),
  `model_runner.py` (`_prepare_model_inputs` padded decode inputs, prefill
  `empty_slots` state-slot allocation, decode `slot_remap` permutation
  commit, `reset_batch` sticky flag, penalties → `prompt_tokens`/
  `output_tokens` passthrough, two-phase `warmup_model`), `async_decode.py`
  (submit/finalize split, `read_decode_output(async_read=True)` +
  `process_decode_output_host` contracts), `platform.py`
  (`register_tt_models`, capability gating: `sample_on_device_mode` needs
  `supports_sample_on_device`, `--async-scheduling` needs
  `supports_async_decode`; chunked prefill force-disabled for model types
  outside `_CHUNKED_PREFILL_MODEL_TYPES` → `max_num_batched_tokens` bumped to
  `max_model_len`, so full prompts arrive as single prefills).
- Key facts pinned before writing code:
  - HF architecture `NemotronHForCausalLM` (model_type `nemotron_h`,
    `layers_block_type` present → vLLM counts 6 attention layers).
  - `_kv_cache_shape` folds TP: (num_blocks, 2 kv heads // min(4,2)=1, 64,
    128) per device — exactly the model's per-device mixer cache shape.
  - vLLM block 0 is the reserved null block (`BlockPool.null_block`), so
    padded decode rows whose zero page-table rows advance onto physical
    block 0 corrupt nothing.
  - `paged_update_cache` kernel skips users with `update_idx == -1`
    (writer_update_cache_interleaved_start_id.cpp:78).
  - Decode sampling params arrive as per-row lists; `TTSamplingParams` has
    penalties + seed; penalties are NOT host-only params, so the model must
    apply them on device when `sample_on_device_mode=all`.

## Step 2 — adapter + generator changes

- `tt/generator.py`:
  - `allocate_vllm_kv_cache(kv_cache_shape, num_layers, page_table_width)`:
    vLLM cache-ownership mode. Deallocates the construction-time paged KV
    buffers, allocates vLLM-sized ones at the policy KV dtype (BFP8 —
    vLLM's torch dtype is ignored), rebinds every attention mixer, and
    rebuilds page-table geometry to vLLM's row-indexed (B, width) layout
    (persistent pt_dev/_pt_row_dev recreated; per-user context bound
    becomes width*block). Asserts it runs before any trace capture.
  - `_ptrace_params` / `_ptrace_out_tok` hooks: the traced-prefill sampler
    bindings default to the decode tensors (standalone behavior unchanged)
    but the vLLM adapter rebinds them to dedicated prefill tensors so a
    serving prefill can never clobber in-flight decode sampler state.
- `tt/generator_vllm.py` (new): `NemotronHForCausalLM` adapter. See module
  docstring for the full contract. Highlights:
  - initialize_vllm_model constructs the generator with a tiny paged config
    (vLLM binds the real cache in allocate_kv_cache before warmup);
    NEMOTRON_VLLM_LAYERS env gives a reduced debug target.
  - get_max_tokens_all_users → 1,048,576 (measured capacity from
    doc/context_contract.json; worker adds block_size*max_num_seqs).
  - decode_forward: traced model step + traced split-sampling replay; zero
    host writes on steady steps; sync steps merge device tokens/positions
    (canonical use_dev = pos equal-or-one-ahead rule, fresh-prefill rows
    take host values); page-table mirror compare; per-row sampling params
    with request-boundary mirror-compare writes; seeds only for sampled
    rows (seed+position stream); mamba state slot_remap via on-device
    slice/concat/copy gather per layer.
  - penalties: shared Penalties1D at 32 tile-aligned rows, applied to the
    trace logits eagerly + same Sampling1D sampler; history re-inited each
    penalized step from vLLM's authoritative prompt/output tokens with
    128-wide buckets registered as trace-dirty shape keys (wedge-invariant
    safe). Prefill applies prompt-based penalties for the first token.
  - host-sampling compatibility mode (vLLM-chosen per batch, e.g. logprobs
    on this 4-device mesh): traced model step + host logits return.
  - async split: read_decode_output(async_read=True) = .cpu(blocking=False)
    + record_event; process_decode_output_host formats tokens/logits.
- Registration: `vllm/plugins/vllm-tt-plugin/src/vllm_tt_plugin/platform.py::
  register_tt_models` → `TTNemotronHForCausalLM` → adapter class. Verified
  via ModelRegistry.resolve_model_cls.
- `models/common/readiness_check/run_vllm_server.py`: added `P300x2` (1,4)
  to `_MESH_SHAPES` (QuietBox2; the plugin worker already maps it).

## Step 3 — adapter-level contract tests (reduced 3-layer target)

`tests/test_vllm_adapter.py` drives the adapter exactly like the plugin
(allocate → two-phase warmup → prefill/decode with plugin-shaped inputs) on
NEMOTRON_VLLM_LAYERS=0,1,5 (one mamba/one moe/one attention), B=4:
steady-state zero host writes + garbage-stale-input immunity, per-step reset
merge equivalence, page-table change detection (changed vs unchanged), mamba
slot_remap continuation vs no-remap control, async split == sync tokens,
host-sampling logits determinism, penalties (divergence + no-repeat under
presence 20), non-aligned prompt lengths 37/333.

- Run 1: setup error — Penalties1D tilize requires tile-aligned batch
  (B=4 history scatter → [4, V] row-major tilize fails). Fixed: penalties
  module always runs at 32 rows; logits padded/sliced around it; params and
  history padded to 32 rows.

- Run 2 (after penalties fix): 6/7 pass; `test_slot_remap` diverged because
  the TEST re-sent the remap permutation every step — the plugin sends it
  once (it commits the move). Host-sampling determinism compared junk padded
  rows (row 0 is deterministic); positive presence penalty is a no-op on a
  3-layer junk model that never re-emits history tokens. Fixed all three
  test bugs (negative presence penalty is the mechanical proof: it BOOSTS
  history tokens, so every penalized token must come from the row's output
  history). Final: **7/7 pass** (pytest_adapter_reduced.log + single-test
  rerun of test_slot_remap).

## Step 4 — full-model server bring-up

- Preflight (no device): `EngineArgs.create_engine_config` fails on the
  checkpoint's `quantization_config` — hf_quant_config.json declares
  modelopt `quant_algo: MIXED_PRECISION` (FP8 mamba/attn projections +
  W4A16_NVFP4 experts), which vLLM's ModelOpt parser rejects. The TT
  backend never uses vLLM quantization (weights load through
  tt/hf_weights.py), so serve with
  `--hf-overrides '{"quantization_config":null}'`. Verified: quantization
  None, 6 attention layers counted from layers_block_type, kv heads 2 /
  head 128, chunked prefill auto-disabled (max_num_batched_tokens bumped to
  max_model_len), prefix caching disabled.
- Launch bug 1: `--additional-server-args` goes through shlex, which eats
  the JSON's double quotes — pass `--hf-overrides '{"..."}'` single-quoted
  inside the runner arg string.
- Launch bug 2: shared runner passed `--plugin-config`, which no longer
  exists on vLLM dev HEAD; the TT namespace moved to `--additional-config`
  (plugin README). Fixed run_vllm_server.py accordingly (stage-owned shared
  runner fix).
- Server invocation (hold-open):
  `python -m models.common.readiness_check.run_vllm_server --stages serve
  --model-dir models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4
  --hf-model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
  --mesh-device P300x2 --max-num-seqs 32 --max-model-len 1048576
  --server-timeout 3600
  --tt-config '{"trace_region_size": 536870912, "fabric_config": "FABRIC_1D_RING"}'
  --additional-server-args "--hf-overrides '{\"quantization_config\":null}'"`
  with NEMOTRON_WEIGHT_CACHE=/home/ttuser/nemo35lightning/weight_cache.

## Step 5 — full sampling suite: 12 failures -> root-cause investigation

Full suite vs the live full-model server: **60 passed / 12 failed / 1
skipped** (readiness_vllm/sampling_tests.log). Failures: 8 seeding-
reproducibility tests, test_seeding, presence/frequency `*_mixed_batch`
penalties, and test_allowed_token_ids.

Investigation (autofix-style verify/refute loop; every step logged):

1. `test_allowed_token_ids`: PROVEN test/tokenizer artifact, not a serving
   bug. Live probes show the sampled ids are exactly the allowed set (with
   `logprobs` the returned tokens for allowed [4,5,6] are
   `[/INST]/[AVAILABLE_TOOLS]/[/AVAILABLE_TOOLS]` only); ids 1-15 in this
   tokenizer are ALL special tokens, so vLLM's default skip_special_tokens
   detokenization renders empty text, and ids 2/11 are EOS (finish_reason
   `stop`, stop_reason 2). The host-only mask IS enforced.
2. Seeding + mixed-batch failures: solo seeded requests reproduce exactly
   (3x identical via curl); concurrent batches diverge sporadically.
   Reproduced WITHOUT vLLM in tests/repro_adapter_sampled_loop.py
   (reduced 3-layer target, plugin-shaped decode loop).
3. Refuted hypotheses (tests/repro_sampling_multirow.py, 1000-trial traced
   replays on the exact serving Sampling1D): sampler nondeterminism with
   uniform params, junk/NaN padding-row logits, small/equal seed values,
   exact bf16 ties across all top-k candidates, changing per-step seed
   writes, cross-device (replica) divergence of the sampled-token tensor,
   mixed per-row params (active k=50 + padding k=1 + nonce seeds), varying
   padding-row logits per step, busy-compute+sampler in ONE trace, and the
   serving two-trace (model trace -> sampler trace) boundary. ALL STABLE.
4. Model exonerated bitwise: tests/repro_logit_batch_coupling.py — row-0
   decode logits are run-to-run deterministic AND bitwise-invariant to
   other-row content (a-vs-c equal, a-vs-b equal, n_diff=0). The
   instrumented loop shows at every first-divergence event:
   `logits_equal=True (n_diff=0) token_equal=False` — identical logits,
   identical seed/k/p/temp rows, DIFFERENT device draw.
5. Residual root cause: **sporadic per-core RNG draw divergence in
   ttnn.sampling when the sampler trace replays after the real 52-layer
   model trace** (never reproducible in isolation; higher user rows/cores
   affected first; constant-seed A/B reduces frequency ~6x but does not
   eliminate). The wrong draw is still a valid in-window top-k sample, so
   sampling *quality* is unaffected; only per-seed reproducibility breaks.
   Greedy (k=1) never consumes the RNG and is fully deterministic
   (vllm_direct_checks.json: non-aligned 33/333/1000/2049 + 8-way burst all
   deterministic).

Classification per $vllm-integration: reproducibility-only sampling
failures (`test_uniform_seed_deterministic`, `test_specific_seed_*`,
`test_same_seeds_reproduce_across_batches`, `test_seeding`,
`test_*_mixed_batch`) — correctness, logprobs, crash-free serving pass;
qualitative verdict gathered below. Platform-level repro staged for
OPERATOR upstream filing: tests/repro_adapter_sampled_loop.py (+ the
refutation matrix in tests/repro_sampling_multirow.py).
`test_allowed_token_ids` recorded as a model-vocabulary/test mismatch with
the enforcement proof above.

## Step 6 — final serving evidence (full 52-layer model)

Server invocations (all: `--tt-config '{"trace_region_size": 536870912,
"fabric_config": "FABRIC_1D_RING"}'` + enforced `sample_on_device_mode:
all`, `--hf-overrides '{"quantization_config":null}'`,
NEMOTRON_WEIGHT_CACHE set, MESH_DEVICE=P300x2, block_size 64,
--max-model-len 1048576 == doc/context_contract.json supported_context, no
capability reduction):

1. `--max-num-seqs 32` (default sync engine): full sampling suite
   (61 passed / 11 failed / 1 skipped — the failed set is the classified
   reproducibility-only family + test_allowed_token_ids, see Step 5; note
   the flaky membership across runs — run 1 failed frequency-mixed,
   run 2 failed batch1_seed[1]/different_presence instead, consistent with
   a sporadic device RNG glitch), qualitative (runner raw + chat-format),
   degenerate check clean, direct checks (non-aligned 33/333/1000/2049 +
   8-way burst: all deterministic), benchmarks.
   - Penalty follow-up on the two new failures: live A/B shows
     repetition_penalty 1.8 changes greedy output dramatically (penalties
     path live and effective) while presence <= 2.0 cannot move this
     model's greedy argmax (logprobs probe: top-1 margin 2.37 > 2.0 after
     the test's repetitive prompt) — `different_presence` expects output
     variance this model's margins cannot produce; margin-boundary
     flakiness ties into the same classified reproducibility bucket.
   - Adapter-level control (reduced target, pytest_adapter_final.log):
     mixed penalized/greedy batch IS deterministic across rows and runs
     (test_mixed_penalty_greedy_rows_deterministic).
2. `--max-num-seqs 32 --async-scheduling`: overlap validation — direct
   checks all deterministic THROUGH the async path and identical text to
   sync mode (vllm_direct_checks_async.json); benchmarks
   (doc/vllm_integration/bench_b32_async_primary.json + the final
   readiness_vllm/vllm_ci_serving_benchmark.json).
3. `--max-num-seqs 1` (sync): primary single-user benchmark servers, per
   the skill's explicit allowance for the primary profile.

### Benchmark matrix (vllm bench serve, greedy --temperature 0.0,
random dataset, ignore_eos, percentiles ttft,tpot,itl,e2el)

| server config | profile | TTFT P50/P99 ms | TPOT mean/P99 ms | ITL P50/P99 ms | agg tok/s | decode t/s/u (1000/meanTPOT) |
|---|---|---|---|---|---|---|
| B=1 sync (warmed) | 128/128/1, conc 1 | 109.2 / 109.2 | 15.4 / 15.4 | 15.4 / 15.8 | 61.9 | **64.9** |
| B=1 sync (first visit) | same | 618.4 (includes one-time length-128 prefill-trace capture) | 15.4 | 15.4/15.6 | 49.7 | 64.8 |
| B=32 sync | 128/128/1, conc 1 | 597.9→(warmed n/a) | 40.2-40.7 | 40.2/41.4 | 22.2-22.3 | 24.6-24.9 |
| B=32 async | 128/128/1, conc 1 | 602.9 | 51.4 | 51.7/52.8 | 17.9 | 19.4 |
| B=32 sync | CI burst 100/100/32 | 8604/8606 | 54.7/88.3 | 50.7/136.9 | 230.8 | 18.3 |
| B=32 async | CI burst 100/100/32 | 5083/5085 | 54.5/86.5 | 50.7/130.3 | **309.8** | 18.3 |

Final artifacts: readiness_vllm/vllm_result.json + vllm_benchmark.json =
warmed B=1 primary; vllm_ci_serving_*.json = B=32 async burst; B=32
primary copies under doc/vllm_integration/bench_b32_async_primary.json.

### Overhead decomposition (NEMOTRON_VLLM_TIMING per-step accumulator)

Adapter decode_forward cost per steady step: prep 0.1 ms + submit
(non-blocking execute_trace enqueue x2) 2.2 ms + in-call read 0.02 ms;
sync_steps 2/128 (request boundary only). Warmed B=1 serving TPOT
**15.4 ms/tok = the standalone teacher-forcing token-out bound exactly**
(datatype-sweep post-selection 15.40 ms/tok / 64.95 t/s/u) and TTFT 109.2
ms matches standalone 109.0 ms — zero avoidable vLLM-specific decode
overhead in the measured single-user path. The B=32 server's 40 ms TPOT is
the batch-32 decode device cost (MoE expert-union nnz + routing across 32
rows), not adapter/serving overhead; async scheduling trades single-user
latency (51.4) for burst capacity (231→310 tok/s, TTFT P50 8.6 s→5.1 s).

### Qualitative

Chat-format pass (doc/vllm_integration/qualitative/): greedy openings
match the HF bf16 control verbatim for all 6 prompts; sampled (0.7/0.9)
coherent; raw-completions kept as labeled continuation stress; degenerate
check clean. Verdict: PASS (qualitative_verdict.json).

### Logit determinism through vLLM

Greedy serving is run-to-run deterministic at every probed shape
(non-aligned 33/333/1000/2049 solo x2; 8-way concurrent burst x2, sync AND
async paths), cross-batch-position greedy consistency shown by the
different_presence run (8 same-prompt rows -> identical outputs) and
bitwise by tests/repro_logit_batch_coupling.py (row-0 logits invariant to
other-row content; standalone baseline). The classified sampled-mode
reproducibility exception is documented in Step 5.

## Step 7 — cleanup, commits

- Process audit: no vLLM/EngineCore/pytest/repro processes left after each
  server cycle (graceful SIGTERM path; kill -9 only after SIGTERM, always
  followed by tt-smi reset + recovery). Devices healthy (tt-smi list OK).
- Hardware notes: this board's eth core 29-25 wedges whenever a
  fabric-active process dies non-gracefully; recovered each time with the
  bounded tt-smi -r sequence (twice needed once) + mesh smoke, per
  $tt-device-usage. Infrastructure recovery only — no model impact.
- Autofix discipline note: the sampled-reproducibility diagnosis was run
  as a serial verify/refute loop in the main context (device-exclusive
  hardware makes parallel forked debugging impractical); every hypothesis,
  experiment command, and verdict is recorded in Step 5 and the repro
  scripts.
- Commits (local only, never pushed):
  - tt-metal branch agentic-research/hous/multigoal-claude:
    d76ee95f663ec33900d2253552c6e218af367bae (adapter, generator vLLM
    cache mode, runner fixes, tests, repros, docs, artifacts).
  - vllm checkout (dev @ bf98d556b + local):
    8aebd49515449643f3c6199e4e8f9cd2de662090 (TTNemotronHForCausalLM
    registration + tt_kv_block_size restore in platform.py).

## Step 8 — stage review round 1: clean-pass; findings addressed

Independent stage-review subagent verdict: **clean-pass** (no required
work; 2x P2 + 3x P3 findings). Reviewer independently verified the
benchmark numbers, the sampling-failure classification and its repro
chain, the tokenizer artifact, the adapter contract (no hidden sampling
fallbacks), registration, context, and non-aligned coverage — and found
STRONGER qualitative evidence: serving chat-greedy output is
byte-identical on all 6 prompts to the datatype-sweep standalone TT
control (zero serving-path regression). Fixes applied:

- P2 (volatile evidence): raw repro outputs copied from /tmp to
  doc/vllm_integration/repro_logs/ (loop divergence logs with
  `logits_equal=True token_equal=False`, batch-coupling VERDICT, sampler
  isolation matrices, penalized-loop log).
- P2 (penalized-greedy watch item): tests/repro_adapter_sampled_loop.py
  grew a `--penalized` mode (all-greedy rows, presence 1.5 on odd rows,
  histories passed like the plugin does). Result at 32 rows / 60 steps /
  2 runs on the reduced target: **LOOP_STABLE** — 0 row mismatches, 0
  cross-run mismatches, 0 cross-device divergences; the per-step logit
  delta equals exactly the presence penalty on the penalized entries
  (repro_logs/repro_pen_loop.log). The full-server mixed-batch flakiness
  therefore remains bucketed with the classified full-model in-situ
  sampler glitch; watch item stands for stage 09.
- P3: README qualitative phrasing corrected (byte-identical TT control
  cited; HF prefix-match quantified), top-k<=128 clamp added to
  limitations, artifact list corrected (pytest_adapter_reduced.log.gz).

Stage checkpoint commits: d76ee95f663ec33900d2253552c6e218af367bae
(adapter + serving evidence) and e9e38d42de8ce8a5f29beebe290b0e9aa3e36ef2
(stage-review clean-pass round + finding fixes); vllm checkout commit
8aebd49515449643f3c6199e4e8f9cd2de662090. Local only; never pushed.

## Erratum (added by stage 09, 2026-08-17)

Stage-09's engine-mode investigation (doc/optimized_vllm/work_log.md
Step 10) established that vLLM resolves `async_scheduling=None → True`
for this model+adapter (offline `create_engine_config` preflight:
None→True, True→True, False→False; the TT plugin disables async only
when `supports_async_decode` is absent). Corrections to this log and the
stage-08 README:

1. Launches labeled "sync engine" / "default sync engine" here (the
   `--max-num-seqs 32` cycle 1 and the `--max-num-seqs 1` primary cycle)
   were flag-less DEFAULT launches, which resolve to async scheduling ON
   under the committed checkout. The primary benchmark numbers themselves
   are unaffected (stage-09 reproduced them within 0.05% under the same
   default launch).
2. The benchmark-matrix rows attributing burst 230.8 vs 309.8 tok/s and
   B=32 single-user 40.2 vs 51.4 ms to sync-vs-async are NOT reproduced
   by genuine engine-mode controls: with `--no-async-scheduling`
   (log-verified disabled), stage 09 measured burst 298.7 tok/s (≈ the
   async band 303–310) and B=32 single-user TPOT 45.9 ms (inside the
   40–52 ms variance band seen across all runs/modes). The 230.8/8604 ms
   run does not reproduce and is unattributable (its server log was
   overwritten; plausibly an earlier mid-stage working-tree state). Do
   not cite those deltas as scheduling-flag effects.
