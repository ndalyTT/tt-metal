# DeepSeek-V4-Flash-0731 full model

Status: **stock precision is rejected by a hard TP4 p300c DRAM limit; the
explicit mixed-BFP2 QuietBox2 path passes initial native residency and
generation gates**. vLLM serving, full accuracy qualification, and the requested
benchmark matrix remain incomplete.

| Required full-model metric | Result |
| --- | --- |
| TTFT, supported prefill | not measured — full stack cannot be resident |
| teacher-forcing decode | not measured — full stack cannot be resident |
| trace-verified batch-1 token-out decode, t/s/u | not measured — full stack cannot be resident |
| prefill top-1 / top-5 / top-100 | not run — hard capacity gate |
| decode top-1 / top-5 / top-100 | not run — hard capacity gate |
| AIME24 HF and TT 100-token completion | CPU-translated checkpoint control complete: 100 tokens + 100×top-100; official CUDA differential and TT completion unavailable |
| independent stage review | more-work-needed; CUDA differential, capacity, and complete-TT gates remain open |

The table above is the immutable stock-policy Stage 6 result. It is retained so
quantization does not rewrite the physical failure into a pass.

## Mixed-BFP2 QuietBox2 update

The selected exact-architecture alternative keeps all 43 layers and all 256
routed experts, changes only routed W1/W3 gate/up from BFP4_B to BFP2_B, keeps
routed W2/down and all shared experts in BFP4_B, shares the two RoPE variants,
and fixes context to the benchmark maximum 130,560 + 512 = 131,072 at batch
one. Its CPU teacher-forced agreement is top-1/top-5/top-100 =
91%/100%/100%, passing the declared 90%/98% top-1/top-5 gates.

The complete 43-layer constructor passed on the 4x1 mesh. It allocated
31,040,899,072 bytes/device and left 2,869,396,480 bytes/device free. The
initial complete-model generation gate also passed: a five-token prefill took
3.819 seconds, full-logit and split-device greedy both selected token 67, and
two model-plus-sampler trace replays produced tokens 20366 and 260 with exact
positions 5 -> 6 -> 7. The audit recorded no host-logit read and no host token
feedback.

Machine-readable evidence is in
`quantized_full_residency_20260823.json` and
`quantized_full_generation_5p2d_20260823.json`. The self-contained
`../../vllm_models/` bundle has passed host contract tests but has not yet passed
an end-to-end vLLM server request, so this report does not yet declare the
overall deployment complete.

## Outcome

`tt/model.py` and `tt/generator.py` now express the intended full HF path:
vocabulary-sharded BF16 embedding, one Ring gather to the inherited replicated
BF16 four-stream residual, all 43 selected `MultichipDecoder` layers, exact
FP32 hyper-head collapse including the learned scale, BF16 final RMS norm, and
vocabulary-sharded BF16 LM head. The public prefill interface owns exact prompt
slicing for non-aligned and mixed prompt lengths. The low-level interfaces
carry fixed cache slots, prompt length, current position, persistent token
state, page tables, and inactive rows explicitly.

The generator selects the common `models.common.sampling.SamplingGenerator`
split sampler. Greedy uses local top-k with `k=1`, candidate gather, and
`allow_force_argmax=False`; its output tensor aliases the persistent next-token
input. Model decode and sampling are captured separately and replayed in order.
The optimized path permits a small sampled-token read for presentation but has
no host argmax, full-logits readback, or host token-feedback write. Explicit
`sampling_mode="host"` is retained only as a compatibility boundary for
readiness tests.

Request admission now initializes the common sampler's formatted parameters,
prompt-penalty state, output state, and seed state for the physical request
slot. Every later stochastic sample advances the seed manager once. Explicitly
seeded requests intentionally sample eagerly because their persistent seed
writes occur per step; model decode stays traced and sampled-token feedback
stays on device. Full-model construction also fails closed on every `DSV4_*`
experimental override and validates the selected immutable decoder policy;
collective dtype is captured at construction rather than read from the live
environment during execution.

The stock implementation cannot pass its device gates on the available four
p300c devices while preserving the selected stock decoder precision. The
full-context per-device
lower bound is 57,998,069,952 bytes against 33,910,295,552 usable bytes, a
24,087,774,400-byte deficit. That lower bound excludes activations, sampler
state, trace buffers, scratch, and allocator slack. At the minimum cache
allocation it is still 19,839,025,760 bytes over budget, proving that reducing
context cannot repair the full-model residency failure.

## Capacity recomputation

| Per-device allocation | Bytes |
| --- | ---: |
| selected 43-layer decoder weights | 53,167,682,048 |
| 1,048,576-token KV cache, batch 1 | 4,252,943,904 |
| decode constants | 45,545,632 |
| sharded embedding + sharded LM head + norm + tiled hyper-head | 531,898,368 |
| hard lower bound | 57,998,069,952 |
| usable DRAM with trace reservation | 33,910,295,552 |
| deficit | 24,087,774,400 |

The largest arithmetic prefix upper bound with all 43 full-context caches and
the terminal tensors resident is layers 0–22: 33,260,390,592 bytes, leaving
649,904,960 bytes before any activation, sampling, trace, scratch, or allocator
slack. Adding layer 23 requires 34,491,232,960 bytes, already 580,937,408 bytes
over. Reduced-layer construction is therefore labelled probe-only and the
production generator rejects it.

The local REAP K160-of-256 checkpoint is not an exact model match. Even an
optimistic proportional reduction of only the routed-expert allocation would
leave 43,389,309,120 bytes per device, still 9,479,013,568 bytes over usable
DRAM before runtime. The local 2.4-bit MLX model might change the arithmetic,
but changes the accepted TT BFP4 policy and reports materially lower MMLU-Pro
quality in its own metadata; neither is a valid fallback for this goal.

The full-stack context values remain prefill 8,192 and logical decode
1,048,576 because a smaller context does not make the model fit. They describe
the inherited decoder capability, not a runnable full-model claim. Exact
machine-readable figures and the rejection ledger are in
`../context_contract.json`.

## Sampler comparison

Chosen: `models/common/sampling/SamplingGenerator` (`TTSampling`). It provides
the standard split local top-k/candidate-gather path, sampling state, trace
capture/replay, seeded stochastic controls, penalties, log-prob support, and an
explicit `tt_out_tok` feedback destination. Its semantic greedy configuration
does not use the common full-vocabulary force-argmax shortcut.

Rejected: `models/common/modules/sampling/sampling_1d.py`. It lacks the same
generator-level persistent state and trace wrapper, and the current source
references `cfg.local_indices` although `Sampling1DConfig` neither declares
nor resolves that field. Writing a model-local sampler was rejected because
the first common path satisfies the required split-sampling contract.

The one-layer real-weight probe reached sampling after the wrapper fix:
host/full-logit greedy and canonical split greedy both selected token 126264.
This is focused evidence that the common `k=1` path is semantically greedy.
Sampler cost and complete-model equality remain unverified. No token-out
performance number is valid until the comparison passes on the complete model;
the physical capacity gate prevents that complete comparison.

## Runtime fallback audit

| Boundary | Production device mode | Explicit host compatibility mode |
| --- | --- | --- |
| decoder/model graph | selected TP4 `MultichipDecoder`; no fallback | same graph |
| cache ownership | TT-resident paged BFP8 cache per fixed slot | same cache |
| page tables | copied in-place only when version changes | same behavior |
| logits | vocabulary-sharded, never read by host | one explicit full-logit gather/read |
| sampling | traced common split sampler | host argmax |
| token feedback | sampler writes persistent TT input | explicit host-to-device copy |
| position | persistent TT tensor incremented inside model trace | same model trace |
| reset | releases traces and zeros each unique TT cache allocation | same reset |

The real probe enables `ttnn.CONFIG.throw_exception_on_fallback=True`. Runtime
counters expose model/sampler replay counts, page-table copies and unchanged
replays, host-logit reads, token reads, host-feedback writes, and cache resets.

## Prompt and qualitative reference

The official checkpoint has no Jinja `chat_template`. Its model card directs
users to `encoding/encoding_dsv4.py::encode_messages`, followed by the bundled
HF tokenizer. The selected fresh prompt is AIME 2024 record 0 from
`models/demos/deepseek_v3/demo/aime_under_8k_prompts.json`, rendered in thinking
mode with low reasoning effort. Checkpoint revision is
`7872f01b1d1fe23eabc4c98b48bffcef5a386062`.

A fresh 100-token greedy CPU-translated checkpoint control now exists at
`aime24_hf_reference_100_cpu.json`. The runner imports the official 43-layer
model source unchanged and supplies CPU translations of its TileLang
FP8/FP4 GEMM, activation-QAT, sparse-attention, and HC/Sinkhorn kernels. It
memory-maps all packed source weights, loads all 67,569 main-model parameters,
and applies the official `wo_a` conversion rule. This is a reference-only
utility; neither the TT model nor generator imports it, so it is not a TT
runtime fallback.

The accepted prompt is the same `doc.problem` surface used by the TT probe:
569 rendered characters and 135 HF tokens, with text hash
`52438b2f97e283d9268ceda6497821ca6eaa175a9ee7ac656cf63f1a866a2d32`
and int64 token hash
`e6d9282afa3edd84b399c3d83250bc95bb016628b71b2f6bac055ec33d76185d`.
The artifact contains exactly 100 greedy tokens and 100 ordered top-100 rows of
width 100. The corrected CPU prefill took 56.427 seconds and the next 99 tokens
took 558.077 seconds (0.177 token/s). The text is coherent English, preserves the problem
variables, and has no mechanical loop, control-token leakage, or wrong-language
drift. It spends the fixed window restating the setup and ends after `s+1/2 km/h.`, so it
does not reach the answer within 100 tokens. HF-vs-TT divergence remains
unreviewable because no complete TT stack can run.

AutoFix replaced the prior one-shot sparse evaluation with the official
online-64 recurrence, including per-block BF16 probabilities, FP32 state
rescaling, tail padding, and sink-only final denominator contribution. The
expanded boundary oracle is bit-exact; the prior path differed in 63–77 of 384
BF16 values per case. GEMM and Sinkhorn semantic-bug hypotheses were refuted.
This host has no NVIDIA device/driver, CUDA PyTorch, TileLang, or FHT extension,
so the required official all-kernel differential remains open; this artifact
is not labeled a bit-identical or tolerance-qualified CUDA numerical control.

As a focused reference sanity check, the CPU runner was configured with the
same single layer and prompt lengths as the real TT probes. At length 5, the TT
token 126264 ranks fifth in the corrected CPU top-100 row; at length 31, both paths select
token 13736 at top-1. This supports the translated control and satisfies the
expected top-5/top-100 bar on those reduced surfaces, but is not reported as
complete-model accuracy.

## Evidence

- Static/API contracts: 36 tests passed across `test_full_model.py` and the
  inherited `test_multichip_decoder.py` suite; 17 additional existing common-
  sampler host tests passed.
- Real reduced probe attempt 1: firmware initialization failed before model
  work; board reset restored all four devices.
- Real reduced probe attempt 2: the model built in 43.57 seconds and found an
  invalid rank-4 embedding gather dimension on a rank-3 result. The wrapper now
  gathers `dim=-1`.
- Real reduced probe attempt 3: firmware initialization failed before model
  work; board reset again restored all four devices.
- Real reduced probe attempt 4: the repaired embedding/model prefill completed
  and reached common sampling. It exposed the sampler's required persistent
  output shape `[1,1,1,32]`; the wrapper had transposed the batch-slot axis.
  The token buffer and decode slot slice now use the common shape.
- Real reduced probe attempt 5: the immediate post-fix launch hit the known
  active-Ethernet firmware-start failure before model work. A serialized reset
  restored all four devices; it is not evidence against the sampler fix.
- Real reduced probe attempt 6: model build, prefill, host/full-logit greedy,
  canonical split greedy, model trace capture, and sampler trace capture all
  completed. Both samplers selected token 126264 exactly. The first replay was
  rejected before execution because an omitted page-table version was confused
  with a changed version; the API now uses a distinct unchanged sentinel.
- Real reduced probe attempt 7: the unchanged replay succeeded with stable
  token, position, and page-table addresses, then the changed-table update
  exposed a replicated host/device shape mismatch. The updater was changed to
  copy each local rank in place.
- Real reduced probe attempt 8: device-0 firmware initialization failed before
  model work; a serialized reset restored all four devices.
- Real reduced probe attempt 9: the unchanged replay again succeeded and
  isolated the remaining mismatch: the optimized/fused row LUT is `[1, rows]`
  but the update path rebuilt `[rows, 1]`. The replacement now preserves the
  selected decoder's exact LUT orientation.
- Real reduced probe attempt 10: device-0 firmware initialization failed before
  model work; a serialized reset restored all four devices.
- Real reduced probe attempt 11: passed. Build was 43.127760 seconds and the
  five-token prefill was 1.262056 seconds. Host/full-logit greedy and canonical
  split greedy both selected token 126264. Two model and sampler trace replays
  advanced positions `[5, 6, 7]`, kept token/position/page-table addresses
  stable, performed zero host-logit reads and zero host token-feedback writes,
  used zero page-table copies on the unchanged replay, and performed exactly
  eight rank-local metadata copies on the changed replay. The page-table tail
  changed from `[1, 2, 3, 4]` to `[1, 2, 4, 3]` without recapture.
- Review follow-up attempt 1: the new 31-token page-boundary probe hit the known
  device-0 firmware-start failure before model work; serialized reset and
  visibility checks restored all four devices.
- Review follow-up attempt 2: passed. At decode position 32 the replay consumed
  logical page 1 after its mapping changed from physical row 32 to row 128.
  The old row remained bitwise unchanged and the new row changed, proving the
  captured model observed the in-place update. Host/full-logit and split greedy
  both selected token 13736; positions advanced `[31,32,33]`, persistent
  addresses remained stable, and optimized replay again reported zero
  host-logit reads and zero host-feedback writes.
- Device artifacts: `probe_layer0_seq5_20260823.json`,
  `probe_layer0_seq5_retry_20260823.json`, and
  `probe_layer0_seq5_retry2_20260823.json` through
  `probe_layer0_seq5_retry10_20260823.json`. The passing artifact is
  `probe_layer0_seq5_retry10_20260823.json`; the stronger consumed-mapping
  artifact is `probe_layer0_seq31_semantic_page_retry_20260823.json`.
- Fresh HF/checkpoint control: `aime24_hf_reference_100_cpu.json`, SHA256
  `259757fa8eb3f7409b7653609ac2847a36c5b08252fb7c497f805fc65dd7e5b8`;
  `aime24_reference_status.json` records prompt format, revision, runtime,
  command, top-100 shape, timings, runner SHA256, and the qualitative verdict.
- Frozen-runner linkage controls: `reference_linkage_layer1_seq5.json` and
  `reference_linkage_layer1_seq31.json`; both bind runner SHA256
  `c5de87023f0368907d1b12bf5d39d058b755e971be3813279c3db35b7bb35b29`.
- Greedy sampler-policy probe:
  `probe_layer0_seq5_sampler_policy_20260823.json`; prior tokens were reproduced
  exactly, with one sampler-state initialization, two RNG advances, two model
  and sampler trace replays, stable buffers, and no host logit/feedback path.
- Seeded stochastic sampler-state probe:
  `probe_layer0_stochastic_sampler_state_20260823.json`; two seed-1234 runs
  matched, seed 5678 diverged, and the audit recorded 3 state initializations,
  21 RNG advances, 21 model-trace replays, 24 intentional eager sampler steps,
  0 sampler-trace replays, and no host logit/feedback path.

The real sampler probes emitted an allocator warning when buffers were created
while the retained model trace existed. Stable replay addresses, exact greedy
reproduction, and trace-allocation tracking bound the observed reduced-probe
risk, but the warning remains recorded and does not support a complete-model
pass.

The Stage 6 verification gate has also been repaired after rereview 4. The
context checker now validates, without weakening, schema v3's explicit
hard-DRAM-blocked/null-support state, and the restored degeneracy checker only
considers complete-model TT or vLLM generation artifacts. Formatting, syntax,
and synthetic degeneration checks passed. The complete Stage 6 check now exits
2 for the intended reason: there is no complete-model TT autoregressive token
artifact. The checker repair therefore closes a workflow defect, not the
capacity or complete-model acceptance gates.

`AUTODEBUG.md` and `AUTOFIX.md` record the capacity repair/refutation loop;
`STAGE_REVIEW.md` and `STAGE_REVIEW_REREVIEW.md` record independent review.
The verified fixes were reduced-probe wrapper and trace-state fixes; no legal
capacity hypothesis made the preserved-policy all-resident full model fit.

Commands and chronological observations are in `work_log.md`. Until the hard
capacity limit is resolved with an allowed strategy, the required complete-TT
top-k, TT qualitative comparison, full-stack trace, TTFT, token-out,
clean-stage-review, and commit gates remain open. The fresh HF control closes
only the independent reference-generation finding; it does not make the TT
model resident or satisfy any complete-model device gate.
