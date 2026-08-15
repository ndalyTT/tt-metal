#!/usr/bin/env bash
# Tracy perf collection + tt-perf-report for one layer kind.
# Usage: tests/run_perf_collection.sh <kind>
set -euo pipefail
KIND="$1"
REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$REPO_ROOT"
ART="models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/doc/functional_decoder"
mkdir -p "$ART/tracy/$KIND"

NEMOTRON_PERF=1 python -m tracy -r -p -v -m pytest \
    models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/test_perf.py \
    -k "$KIND" -s > "$ART/tracy/$KIND/tracy_run.log" 2>&1

OPS_CSV=$(ls -t generated/profiler/reports/*/ops_perf_results_*.csv | head -1)
echo "ops csv: $OPS_CSV" | tee "$ART/tracy/$KIND/provenance.txt"
date -u +"%Y-%m-%dT%H:%M:%SZ" >> "$ART/tracy/$KIND/provenance.txt"
git rev-parse HEAD >> "$ART/tracy/$KIND/provenance.txt"
cp "$OPS_CSV" "$ART/tracy/$KIND/ops.csv"

for MODE in PREFILL DECODE; do
    lc=$(echo "$MODE" | tr '[:upper:]' '[:lower:]')
    tt-perf-report "$ART/tracy/$KIND/ops.csv" \
        --start-signpost "PERF_${MODE}" --end-signpost "PERF_${MODE}_END" \
        --csv "$ART/tracy/$KIND/${lc}_perf_report.csv" --no-advice \
        > "$ART/tracy/$KIND/${lc}_perf_report.console.log" 2>&1
    tt-perf-report "$ART/tracy/$KIND/ops.csv" \
        --start-signpost "PERF_${MODE}" --end-signpost "PERF_${MODE}_END" \
        --no-advice \
        > "$ART/tracy/$KIND/${lc}_perf_report.txt" 2>&1
done
grep -a "warmed prefill\|traced decode" "$ART/tracy/$KIND/tracy_run.log" | tail -4 || true
echo "done $KIND"
