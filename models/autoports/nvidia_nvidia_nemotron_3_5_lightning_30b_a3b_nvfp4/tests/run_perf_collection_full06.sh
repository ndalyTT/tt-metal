#!/usr/bin/env bash
# Tracy perf collection + tt-perf-report (advice enabled) for the REDUCED
# full-model profiling variant (one real layer of each kind + real terminal
# path). The 52-layer stack is never profiled (device-profiler buffers
# overflow beyond ~1000 profiled ops — stage-02 tooling note).
#
# Usage: tests/run_perf_collection_full.sh [prefill|decode|both]
set -euo pipefail
MODE="${1:-both}"
REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$REPO_ROOT"
ART="models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/doc/optimized_full_model"
mkdir -p "$ART/tracy"

run_window() {
    local lc="$1"; shift
    rm -rf generated/profiler/.logs
    PYTHONUNBUFFERED=1 python -m tracy -r -p -v \
        models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/bench_full_reduced.py \
        "$@" > "$ART/tracy/tracy_run_${lc}.log" 2>&1
    OPS_CSV=$(ls -t generated/profiler/reports/*/ops_perf_results_*.csv | head -1)
    {
        echo "ops csv (${lc}): $OPS_CSV"
        date -u +"%Y-%m-%dT%H:%M:%SZ"
        git rev-parse HEAD
    } >> "$ART/tracy/provenance.txt"
    cp "$OPS_CSV" "$ART/tracy/ops_${lc}.csv"
    local MODE_UC
    MODE_UC=$(echo "$lc" | tr '[:lower:]' '[:upper:]')
    tt-perf-report "$ART/tracy/ops_${lc}.csv" \
        --start-signpost "PERF_${MODE_UC}" --end-signpost "PERF_${MODE_UC}_END" \
        --csv "$ART/tracy/${lc}_perf_report.csv" \
        > "$ART/tracy/${lc}_perf_report.console.log" 2>&1 || true
    tt-perf-report "$ART/tracy/ops_${lc}.csv" \
        --start-signpost "PERF_${MODE_UC}" --end-signpost "PERF_${MODE_UC}_END" \
        > "$ART/tracy/${lc}_perf_report.txt" 2>&1 || true
    grep -a "warmed prefill\|traced decode" "$ART/tracy/tracy_run_${lc}.log" | tail -2 || true
}

if [ "$MODE" = "both" ] || [ "$MODE" = "prefill" ]; then
    run_window prefill --prefill-s 128
fi
if [ "$MODE" = "both" ] || [ "$MODE" = "decode" ]; then
    run_window decode --decode-only --decode-iters 8
fi
echo "done full-model reduced profile"
