# AutoFix Report

Date: 2026-08-23 UTC

## Starting Evidence

- Fresh AutoDebug attempt through `.agents/scripts/autodebug.sh` was started, but the nested Codex session recursively launched another AutoDebug runner instead of performing inspection. That run was interrupted to avoid recursion.
- A serial AutoDebug-style report was written at checkout root: `AUTODEBUG.md`.
- Original blocker: preserved-policy all-resident full model requires 57,998,069,952 bytes/device at the 1,048,576-token context versus 33,910,295,552 usable bytes/device, and still requires 53,749,321,312 bytes/device at the minimum cache allocation.

## Hypothesis Experiments

### Context reduction

Experiment:

```bash
PYTHONPATH=build_Release ./python_env/bin/python - <<'PY'
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.model import estimate_full_model_capacity
for context in (1, 32, 8192, 1048576):
    e = estimate_full_model_capacity(max_context=context)
    print(context, e.kv_cache_bytes_per_device, e.required_bytes_per_device, e.over_budget_bytes_per_device, e.fits)
PY
```

Result: context 1 and 32 both require 53,749,321,312 bytes/device, 19,839,025,760 over budget. Context reduction is refuted.

### Remove duplicate selected-layout weights

Experiment: inspected `doc/multichip_decoder/capacity_weights.csv`.

Result: all interleaved/DRAM-sharded duplicates total 1,080,115,200 bytes/device. Removing every duplicate still leaves the decoder stack at 56,386,056,384 bytes/device, 22,475,760,832 over budget before terminal tensors. Refuted as sufficient, and not all duplicate removals preserve the measured optimized policy.

### Share or recompute RoPE tables

Experiment: inspected the no-RoPE counterfactual in `capacity_weights.csv`.

Result: saving all current per-layer RoPE residency leaves the decoder at 45,923,358,912 bytes/device before terminal/runtime, still more than 12 GB over usable DRAM. Refuted as sufficient.

### Substitute alternate local checkpoint or lower precision

Experiment: inspected local model assets and stage precision ledger.

Result: REAP is a K160-of-256 expert-pruned checkpoint, the 2.4-bit MLX model changes dtype/quality policy, and BFP2 was previously rejected by mean linear-output PCC 0.8452. Rejected as forbidden/quality-changing.

### Repair reduced-probe wrapper bugs

Experiment: bounded layer-0 probe artifacts:

- `probe_layer0_seq5_retry_20260823.json`: invalid rank-4 gather dimension on rank-3 embedding output.
- `probe_layer0_seq5_retry3_20260823.json`: sampler `tt_out_tok` orientation mismatch.
- `probe_layer0_seq5_retry5_20260823.json`: prefill split-greedy matched host greedy token 126264, then replay exposed the page-table omitted-version bug.

Fixes kept:

- embedding all-gather uses `dim=-1`;
- token buffer shape is `[1,1,1,32]` with slots on the last axis;
- `decode_trace_step` uses `_UNCHANGED_PAGE_TABLE` so omitted version means unchanged.

Verification:

```bash
PYTHONPATH=build_Release ./python_env/bin/python -m py_compile \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tt/model.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tt/generator.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_full_model_probe.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/run_full_model_readiness.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_full_model.py

PYTHONPATH=build_Release ./python_env/bin/pytest -q \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_full_model.py \
  models/autoports/deepseek_ai_deepseek_v4_flash_0731/tests/test_multichip_decoder.py
```

Result: 31 tests passed.

Three fresh xhigh hypothesis agents independently audited (1) raw accounting
and aliasing, (2) legal source/residency savings, and (3) exact checkpoint,
precision, hardware, and execution alternatives. All hypothesis groups were
refuted:

- KV payload, page table, and row-LUT recomputation exactly matched the model;
  aliased compressor cache handles are counted once.
- Deleting the entire cache still leaves a 19,834,830,496-byte/device deficit;
  deleting the terminal path still leaves a 23,555,876,032-byte/device
  full-context deficit.
- TP4 intermediate sharding and EP4 expert sharding are memory-equivalent on
  four ranks. The only expert partition that fits arithmetically (`/16`) needs
  unavailable partition axes and changes the selected TP4/top-6 strategy.
- REAP, MLX 2.4-bit, BFP2, host/layer streaming, extra devices, and a different
  parallel strategy are not exact, preserved-policy fixes.

The final bounded device repair loop fixed rank-local metadata copying and the
optimized row-LUT orientation. `probe_layer0_seq5_retry10_20260823.json`
passed: semantic split greedy matched full-logit greedy at token 126264, two
model/sampler trace replays advanced positions exactly, buffer addresses stayed
stable, changed and unchanged page-table paths both passed, and audit counters
showed zero host-logit reads and zero host token-feedback writes.

After stage review, `probe_layer0_seq31_semantic_page_retry_20260823.json`
strengthened the changed-table proof at a consumed page boundary: logical page
1 was remapped from physical row 32 to 128 immediately before replay at
position 32; the old row remained bitwise unchanged and the new row changed.
This closes the reduced-probe stale-table ambiguity without weakening the
remaining full-model block.

## Final Status

Limitation / blocked. AutoFix found and kept reduced-probe wrapper/trace fixes,
but every legal capacity hypothesis was refuted. The remaining blocker is a
hard all-resident p300c DRAM limit under the user-required preserved optimized
multichip policy. A complete passing full-model stage would require a changed
residency contract, more devices, or a separately qualified different
precision/model policy.

## CPU reference AutoFix follow-up

### Starting evidence

`STAGE_REVIEW_REREVIEW3.md` retained the missing official CUDA/TileLang
all-kernel differential as P1. The repo AutoDebug runner failed at a nested
sandbox/loopback boundary, so the skill-authorized fresh xhigh fork wrote
`AUTODEBUG.md`. The original long artifact bound runner SHA `a175dcdd...`.

### Hypothesis experiments

- Hypothesis: a local official CUDA/TileLang/FHT path or authoritative golden
  was overlooked.
  Experiment: audited PCI/device nodes, driver/runtime binaries and libraries,
  project and vLLM Python environments, containers, caches, checkpoint file
  inventory, exact/REAP/MLX assets, and saved outputs.
  Result: refuted. There is no NVIDIA device/driver or official kernel golden;
  CPU PyTorch cannot import the missing TileLang path. Packages alone cannot
  provide the absent hardware.
- Hypothesis: CPU FP8/FP4 GEMM packing, indexing, scale, or cast semantics are
  wrong.
  Experiment: deterministic K=128/256/384, N=1/129/257 and multidimensional-M
  probes with E8M0/FP32 scales, mutation controls, all 16 E2M1 codes, and
  checkpoint FP8/FP4 slices.
  Result: refuted. Source indexing/algebra matched exactly; mutations were
  detected. BF16 whole-K versus block-order deltas remain unqualified CUDA
  reduction-order risk, so no speculative rewrite was kept.
- Hypothesis: sparse/Sinkhorn deltas are only harmless host reduction order.
  Experiment: source-literal online-64 sparse oracle across top-k
  1/63/64/65/128/640, invalid tails, multiple blocks, and four sink ranges;
  explicit Sinkhorn stress cases at 1/2/20 iterations.
  Result: sparse verified, Sinkhorn refuted. The prior sparse global maximum
  included the sink and cast probabilities once globally, unlike official
  per-block BF16/value GEMM plus FP32 recurrence and final sink denominator.
  The old path differed in 63–77/384 BF16 outputs per case. Sinkhorn differed
  only by at most `8.94e-8` evaluation order.
  Fix: replaced only `sparse_attn` with the online-64 recurrence, block padding,
  invalid-KV zeroing, FP32 state rescaling, per-block BF16 cast, and final sink;
  added value-sensitive boundary regression.
  Verification: runner self-test, compile, formatting, diff check, four-layer
  smoke, full 43-layer/100-token regeneration, and reduced linkage regeneration
  passed. Final runner SHA is
  `c5de87023f0368907d1b12bf5d39d058b755e971be3813279c3db35b7bb35b29`;
  final artifact SHA is
  `259757fa8eb3f7409b7653609ac2847a36c5b08252fb7c497f805fc65dd7e5b8`.

### Final status

One semantic CPU translation bug was fixed with evidence. AutoFix otherwise
failed to produce the official all-kernel differential because the required
NVIDIA hardware/runtime is external to this host, and it refuted every other
local semantic hypothesis. The complete stage remains a limitation: the
official CUDA differential, preserved-policy residency, and all complete-TT
acceptance gates are still open.

## Post-review AutoFix: sampler lifecycle and deployment-policy lock

### Starting evidence

The interrupted fourth rereview left two locally repairable findings. The
full-model generator selected the common sampler but did not initialize its
prompt/penalty/seed state at request admission or advance its seed manager
before later stochastic samples. Separately, the production boundary allowed
live `DSV4_*` experiment variables, including a collective dtype selector,
after advertising a fixed BF16-collective deployment policy.

### Repairs kept

- Admission now broadcasts and formats the request sampling parameters, writes
  the unpadded prompt into its physical sampler slot with inactive rows set to
  `-1`, and calls `apply_prefill_state` before the first token.
- Every later stochastic sample advances the common seed manager exactly once.
  Explicitly seeded requests intentionally keep the sampler eager because the
  per-step persistent seed writes are outside the sampler trace; the model
  decode remains traced and token feedback remains TT-resident.
- Runtime audit counters distinguish state initialization, RNG advance,
  sampler-trace replay, and intentional eager sampling.
- The full-model construction boundary now rejects every `DSV4_*` environment
  override before capacity, checkpoint, or device work. Direct construction
  validates immutable selected-decoder provenance. Collective dtype is
  captured once at decoder construction and is no longer read from the live
  environment during execution.

### Verification

The focused full-model and inherited multichip host suite passed 36 tests; the
existing common-sampler host subset passed 17 more. The reset-backed greedy TT
probe `probe_layer0_seq5_sampler_policy_20260823.json` preserved the prior token
sequence and reported one state initialization, two RNG advances, two model
and sampler trace replays, zero host-logit reads, and zero host-feedback
writes.

The reset-backed stochastic TT probe
`probe_layer0_stochastic_sampler_state_20260823.json` ran three eight-token
requests with seeds `[1234, 1234, 5678]`. The repeated seed produced identical
tokens and the different seed diverged. Its audit reported 3 state
initializations, 21 RNG advances, 21 model-trace replays, 24 intentional eager
sampler steps, 0 sampler-trace replays, 0 host-logit reads, 0 host-feedback
writes, 2 cache resets, and final seed counter 8.

Both real probes emitted the allocator's warning about allocating buffers while
the retained model trace exists. The observed buffers remained stable across
replay, the greedy token sequence exactly matched the earlier accepted probe,
the sampler uses its trace-allocation corruption tracker, and stochastic
requests bypass the sampler trace. This is classified as a controlled reduced-
probe residual risk, not silently dismissed and not evidence for a complete-
model pass.

### Final status

The two locally repairable lifecycle/policy findings are closed by static and
real-device evidence. The stage still cannot pass: stock residency exceeds
usable DRAM, the complete TT model cannot execute, and an official CUDA kernel
differential is unavailable on this CPU-only host.
