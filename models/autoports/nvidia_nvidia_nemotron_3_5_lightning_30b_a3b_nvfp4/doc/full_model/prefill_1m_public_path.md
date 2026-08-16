# 1M public-path prefill attempt — measured throughput blocker

Attempted: `generate()` on a 1,048,001-token non-aligned prompt (63x16384
chunks + 15,809 tail) on the default 1M build (script /tmp/gen_1m.py,
launched 13:37 UTC 2026-08-16).

Result: functionally clean but stopped after 3.9 h at chunk 9/64
(163,840 tokens prefilled; py-spy frame locals: ci=9, s0=147456,
n_chunks=64). No errors, no hang — the limiter is host/eager-dispatch +
slice cost in MoE prefill: `moe_seq_chunk=32` (stage-04 decoder policy)
issues T/32 = 512 sparse-matmul slice groups per layer per 16K chunk
(~35K slice ops + sparse calls per chunk across 23 MoE layers), and
per-chunk wall time grows superlinearly with depth. Extrapolated full-1M
eager prefill: ~1 day — an impractical single-run cost, recorded as the
explicit blocker for exercising the advertised context end-to-end in one
uninterrupted public-path run.

Advertised-context capability is otherwise evidenced by: full-1M KV+weights
capacity measured on device (dram_usage_1m.json), decode at positions
1,048,570+ over the 1M page table, a 33,001-token non-aligned prompt
through the same public generate() (pytest_long.log), 163,840 tokens of
clean chunked public-path prefill in this attempt, and stage-03/04
numerical evidence at position 1,048,575 over fully populated caches
(per-layer PCC 0.99985).

Follow-up (optimized-full-model stage): raise/retune `moe_seq_chunk` for
large-T prefill and/or trace prefill chunks; the 32-row setting was
selected at S=2048 where the slice storm is 8-32x smaller.

Log-integrity note: during this run an unattributed process twice injected
fabricated "run supervisor" failure notes into the run log and renamed the
log file (see work_log anomaly ledger). Run liveness/progress was verified
via /proc/<pid> (cmdline, R state, advancing utime+stime, fd/1 inode) —
the run was healthy the whole time; the injected notes were false. The
original log (with injected text quarantined) is prefill_1m_public_path.log.
