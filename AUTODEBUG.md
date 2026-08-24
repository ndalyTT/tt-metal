# AutoDebug Report: DeepSeek-V4-Flash-0731 full-model residency

Date: 2026-08-23 UTC

Focus path: `models/autoports/deepseek_ai_deepseek_v4_flash_0731`

## Headline finding

No in-scope accounting or source bug was found that can make the preserved-policy, all-resident 43-layer TP4 full model fit on the four available p300c devices.

The current production capacity gate is describing a hard physical limit, not a mistaken context calculation. The smallest preserved-policy lower bound still exceeds usable DRAM by 19,839,025,760 bytes/device at the minimum allocated cache size, before activations, sampler state, trace buffers, scratch, or allocator slack. At the inherited 1,048,576-token logical decode context, the lower bound is 57,998,069,952 bytes/device against 33,910,295,552 usable bytes/device.

## Evidence checked

- `tt/model.py` defines the production lower bound from selected decoder weights, recomputed KV cache, decode constants, and ideal TP4 terminal tensors. `from_checkpoint` runs the full-capacity preflight before checkpoint or device work and has no production bypass.
- `tt/multichip_decoder.py` recomputes cache bytes from the real page geometry with BFP8 tile payloads plus resident int32 page tables and row LUTs.
- `doc/multichip_decoder/capacity_weights.csv` records the exact selected-layout decoder residency and counterfactual savings.
- `doc/context_contract.json` carries the full-model recomputation and rejection ledger.
- Local checkpoint variants were inspected as alternatives, but they are different model/dtype policies rather than exact-preserving fixes.

Cheap reproduction command:

```bash
PYTHONPATH=build_Release ./python_env/bin/python - <<'PY'
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.model import estimate_full_model_capacity
for context in (1, 32, 8192, 1048576):
    e = estimate_full_model_capacity(max_context=context)
    print(context, e.kv_cache_bytes_per_device, e.required_bytes_per_device, e.over_budget_bytes_per_device, e.fits)
PY
```

Observed:

```text
1       4195264     53749321312    19839025760    False
32      4195264     53749321312    19839025760    False
8192    44115616    53789241664    19878946112    False
1048576 4252943904  57998069952    24087774400    False
```

## Hypotheses checked

### 1. Context reduction

Refuted as a fit strategy. The minimum cache allocation still requires 53,749,321,312 bytes/device. The weight/constant/terminal lower bound alone is 19,839,025,760 bytes/device over the usable budget, so reducing context cannot produce a valid all-resident full model.

### 2. Duplicate selected-layout weights

Refuted as sufficient. `capacity_weights.csv` records every interleaved or DRAM-sharded duplicate as 1,080,115,200 bytes/device. Removing all of them still leaves the decoder-only full-context stack at 56,386,056,384 bytes/device, 22,475,760,832 over budget before terminal tensors or runtime state. Some of those copies are also selected phase-aware performance layouts, so deleting them would not preserve the optimized policy without new measured replacements.

### 3. Shared or recomputed RoPE tables

Refuted as sufficient. Sharing/recomputing the current per-layer 1M RoPE tables would save 11,542,812,672 bytes/device, but the no-RoPE decoder plus cache/constants still requires 45,923,358,912 bytes/device. With terminal tensors it remains above p300c capacity, before runtime state.

### 4. Full-model terminal tensors were overcounted

Refuted as decisive. The terminal estimate is already the optimistic TP4 lower bound: sharded BF16 embedding 264,765,440 bytes/rank, sharded BF16 LM head 264,765,440 bytes/rank, BF16 final norm 262,144 bytes, and tiled hyper-head 2,105,344 bytes. Even deleting terminal tensors entirely would leave the selected decoder lower bound far over budget.

### 5. Use REAP or 2.4-bit local checkpoint variants

Rejected as out of scope. `DeepSeek-V4-Flash-0731-REAP` is a K160-of-256 expert-pruned checkpoint, not an exact official checkpoint match. `DeepSeek-V4-Flash-0731-2.4bit-mixed` changes the accepted BFP4 policy and its metadata reports materially lower quality. These are quality-changing/model-changing alternatives, not source/accounting fixes.

### 6. Use TT BFP2 or a lower-precision residency policy

Rejected as out of scope and accuracy-changing. Earlier precision evidence records mean linear-output PCC 0.8452 for BFP2, and the current goal explicitly requires preserving the accepted BFP4/LoFi, BFP8-cache, BF16 activation/CCL/router, FP32 mHC policy.

### 7. Weight or layer streaming

Would solve the physical residency problem in principle, but is forbidden by this goal as stated. The user explicitly disallowed fallback to host-side, less optimized, or non-all-resident behavior for this full-model state.

## Other potential issues found during reduced probing

These do not change the hard-capacity conclusion:

- The initial embedding wrapper used a rank-4 all-gather dimension after `Embedding1D` returned a rank-3 tensor. Fixed by gathering `dim=-1`.
- The common sampler requires persistent `tt_out_tok` shape `[1,1,1,32]`; an earlier wrapper used `[1,1,32,1]`. Fixed by moving fixed batch slots to the last axis.
- A replay call with an omitted `page_table_version` was interpreted as a changed version when a prior version existed. Fixed with an explicit unchanged sentinel so omitted means unchanged, while changed versions still require explicit updates.
- Device lifecycle probes intermittently fail before model work in firmware startup on device 0 active Ethernet. Serialized `tt-smi -r 0 1 2 3` recovers all boards. This is not evidence that the full model fits or fails at a model op.

## Conclusion

The preserved-policy all-resident 43-layer full model is physically blocked on the four p300c devices in this checkout. The correct software behavior is the current production capacity gate plus honest incomplete-stage reporting. An actual runnable full model would require a user-approved change to the residency contract, such as explicit layer/weight streaming, more hardware, or a separately qualified different precision/model policy.

## Supplemental diagnosis: sampler state and live policy overrides

The resumed fourth review identified two independent correctness risks outside
the physical-capacity calculation. First, the generator used the common
sampler without request-admission prompt/penalty/seed initialization or per-step
seed advancement. Second, full-model construction did not reject mutable
`DSV4_*` experiment variables, and collective dtype could be reread during
execution after the selected BF16 policy was advertised.

Both were source bugs and are repaired. Focused host suites passed 53 tests.
Two reset-backed one-layer TT probes verified deterministic greedy preservation,
same-seed reproducibility, different-seed divergence, exact state/RNG counters,
traced model decode, and zero host logit or feedback paths. The allocator
warned about buffer creation while a retained model trace existed; stable
addresses and repeated replay bound this to a controlled reduced-probe risk,
which remains documented for independent review.

These fixes do not alter the headline capacity result. They close local
correctness gaps in the wrapper and deployment-policy boundary while the stock
43-layer configuration remains physically blocked.

## Stage 6 checker-maintenance resolution

Rereview 4 also showed that the Stage 6 shell gate could not reach the model's
real incomplete condition: its degeneracy-check script was missing, and the
context checker treated schema v3's honest null supported context as malformed.
The missing checker is restored with complete-model TT/vLLM scoping and
mechanical collapse/doubling checks. The context checker now accepts null
support only for a fully evidenced hard-DRAM-blocked full model. Both checkers
pass formatting, syntax, and focused synthetic tests. The end-to-end Stage 6
gate now exits 2 at the intended missing complete-model TT autoregressive token
artifact, so the workflow defect is closed while the stage remains incomplete.
