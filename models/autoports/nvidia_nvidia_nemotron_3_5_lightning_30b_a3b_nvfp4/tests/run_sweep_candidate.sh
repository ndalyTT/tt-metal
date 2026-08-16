#!/usr/bin/env bash
# Datatype-sweep candidate runner: teacher-forcing gate + prefill gate +
# warmed benchmark for one precision config, serialized (one device process
# at a time), logs under doc/datatype_sweep/runs/<config_id>/.
# Usage: tests/run_sweep_candidate.sh <config_id> [tf|prefill|bench ...]
set -u
MODEL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$MODEL_DIR/../../.." && pwd)"
CID="$1"; shift
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(tf prefill bench)
CFG="$MODEL_DIR/doc/datatype_sweep/configs/$CID.json"
RUNDIR="$MODEL_DIR/doc/datatype_sweep/runs/$CID"
[ -f "$CFG" ] || { echo "missing $CFG"; exit 2; }
mkdir -p "$RUNDIR"
export NEMOTRON_PRECISION_CONFIG="$CFG"
export NEMOTRON_WEIGHT_CACHE=/home/ttuser/nemo35lightning/weight_cache
cd "$REPO"

rc_all=0
for step in "${STEPS[@]}"; do
  case "$step" in
    tf)
      timeout 3600 python "$MODEL_DIR/tests/run_readiness.py" teacher_forcing \
        > "$RUNDIR/teacher_forcing.log" 2>&1
      rc=$?; echo "TF_EXIT=$rc" | tee -a "$RUNDIR/status.txt"
      grep -h "AGGREGATE" "$RUNDIR/teacher_forcing.log" | tee -a "$RUNDIR/status.txt"
      ;;
    prefill)
      timeout 3600 python "$MODEL_DIR/tests/run_readiness.py" prefill \
        > "$RUNDIR/prefill_check.log" 2>&1
      rc=$?; echo "PREFILL_EXIT=$rc" | tee -a "$RUNDIR/status.txt"
      grep -hE "AGGREGATE|top1" "$RUNDIR/prefill_check.log" | tail -3 | tee -a "$RUNDIR/status.txt"
      ;;
    bench)
      timeout 3600 python "$MODEL_DIR/tests/bench_full_model.py" --gen-len 128 --prompt-len 128 \
        > "$RUNDIR/bench.log" 2>&1
      rc=$?; echo "BENCH_EXIT=$rc" | tee -a "$RUNDIR/status.txt"
      grep -hE "TTFT_MS|TOKEN_OUT_DECODE|TOKEN_OUT_WITH_READBACK|TEACHER_FORCED|COUNTERS |BENCH_OK" \
        "$RUNDIR/bench.log" | tee -a "$RUNDIR/status.txt"
      ;;
    *) echo "unknown step $step"; rc=2 ;;
  esac
  [ $rc -ne 0 ] && rc_all=$rc
done
echo "CANDIDATE_DONE $CID rc=$rc_all"
exit $rc_all
