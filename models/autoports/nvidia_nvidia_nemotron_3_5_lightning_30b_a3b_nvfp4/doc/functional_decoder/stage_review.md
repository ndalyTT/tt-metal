# Stage review record — functional-decoder (stage 01)

Independent reviewer: fresh subagent (agent id aa4b5d0193f4938b9), spawned per $stage-review
in main-agent mode, read-only, no device access. Two rounds.

## Round 1 — Verdict: more-work-needed

Required work:
- P1: full advertised-context (1,048,576) contiguous attention prefill was skipped on a
  runtime justification the skill disallows — and the "days" estimate was wrong by ~100×
  (reviewer derived ~13 min of device work from this stage's own perf CSVs). Required: run
  the real 32×32K chunk loop to 1,048,576 with self-computed KV and sampled-row references.
- P2: six documentation claims contradicted by evidence (README batch-32 attention PCC cell;
  nonexistent "127-token continuation chunk"; false checkpoint-SHA claim; stale test
  docstring positions; wrong watcher stack numbers; the "days" claims).
Other concerns: mamba decode advances all user slots (document for vLLM stage); causal
paged-SDPA silently reads unmapped blocks when k_chunk does not divide the page-table
virtual length (file upstream + reproducer); accuracy coupled to page-table width /
chunk-start alignment (add code warning); 1M decode test used identical KV heads; long
references only transitively validated; exact commands not recorded.

## Remediation (work_log step 16)

All P1/P2 items and other concerns addressed; key new evidence:
- test_attention_advertised_1m_contiguous_prefill: full 1,048,576-token contiguous chunked
  prefill, self-computed KV, sampled-row PCC 0.9999985/0.9999987/0.9999932/0.9999833/
  0.9999716 at depths 0..1,015,808 (pytest_long_1m_contiguous.log).
- tests/test_long_reference_vs_hf.py (2 passed, bar 0.9999).
- tests/repro_paged_sdpa_causal_unmapped_read.py + repro_paged_sdpa_causal_unmapped_read.log
  (0.0022 divisible vs 2.4e36 non-divisible).
- Doc corrections + runtime k_chunk warning + distinct per-KV-head decode test noise.

## Round 2 — Verdict: clean-pass

No required work. Reviewer verified P1 from artifacts (including that the re-run decode PCC
differs from round 1, proving a real re-run), all P2 corrections, and the closed concerns.
Round-2 leftovers (comment hygiene: stale function docstring in the 1M decode test, README
log citation, unused line in the reproducer; plus capturing a reproducer run log) were all
fixed before the checkpoint commit. Residual risks recorded by the reviewer are carried in
work_log and context_contract: chunked-SDPA depth drift (mild, above bar), boundary-chunk
margin 0.9986, mamba idle-slot state destruction (vLLM-stage landmine), upstream issue still
to be filed by a human.
