#!/usr/bin/env bash
# Tracy perf collection + tt-perf-report (advice enabled) for the multichip
# decoder on the 1x4 QuietBox2 ring, one layer kind per run.
#
# Usage: tests/run_perf_collection_multichip.sh <kind> [prefill|decode|both]
#
# Decode windows use --no-warm-prefill and 8 replays (device-profiler buffers
# overflow beyond ~1000 profiled ops — stage-02 tooling note); MoE prefill
# uses a reduced S=512 window for the same reason.
set -euo pipefail
KIND="$1"
MODE="${2:-both}"
REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$REPO_ROOT"
ART="models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/doc/optimized_multichip_decoder"
mkdir -p "$ART/tracy/$KIND"

run_window() {
    local lc="$1"; shift
    rm -rf generated/profiler/.logs
    PYTHONUNBUFFERED=1 python -m tracy -r -p -v \
        models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/bench_multichip.py \
        "$@" > "$ART/tracy/$KIND/tracy_run_${lc}.log" 2>&1
    OPS_CSV=$(ls -t generated/profiler/reports/*/ops_perf_results_*.csv | head -1)
    {
        echo "ops csv (${lc}): $OPS_CSV"
        date -u +"%Y-%m-%dT%H:%M:%SZ"
        git rev-parse HEAD
    } >> "$ART/tracy/$KIND/provenance.txt"
    cp "$OPS_CSV" "$ART/tracy/$KIND/ops_${lc}.csv"
    local MODE_UC
    MODE_UC=$(echo "$lc" | tr '[:lower:]' '[:upper:]')
    tt-perf-report "$ART/tracy/$KIND/ops_${lc}.csv" \
        --start-signpost "PERF_${MODE_UC}" --end-signpost "PERF_${MODE_UC}_END" \
        --csv "$ART/tracy/$KIND/${lc}_perf_report.csv" \
        > "$ART/tracy/$KIND/${lc}_perf_report.console.log" 2>&1 || true
    tt-perf-report "$ART/tracy/$KIND/ops_${lc}.csv" \
        --start-signpost "PERF_${MODE_UC}" --end-signpost "PERF_${MODE_UC}_END" \
        > "$ART/tracy/$KIND/${lc}_perf_report.txt" 2>&1 || true
    grep -a "warmed prefill\|traced decode" "$ART/tracy/$KIND/tracy_run_${lc}.log" | tail -2 || true
}

if [ "$MODE" = "both" ] || [ "$MODE" = "prefill" ]; then
    if [ "$KIND" = "moe" ]; then
        run_window prefill --kind "$KIND" --skip-correctness --decode-iters 4 --prefill-s 512
    else
        run_window prefill --kind "$KIND" --skip-correctness --decode-iters 4
    fi
fi
if [ "$MODE" = "both" ] || [ "$MODE" = "decode" ]; then
    run_window decode --kind "$KIND" --skip-correctness --decode-only --no-warm-prefill --decode-iters 8
fi
echo "done $KIND"
