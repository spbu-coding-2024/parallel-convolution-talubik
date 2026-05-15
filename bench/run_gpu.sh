#!/bin/bash
set -e
cd "$(dirname "$0")/.."

RESULT=bench/results/gpu_bench.csv
mkdir -p bench/results

make gpu-bench -s

WARMUP=${WARMUP:-3}
RUNS=${RUNS:-100}
THREADS=${THREADS:-8}

echo "warmup=$WARMUP  runs=$RUNS  cpu_threads=$THREADS"
echo ""

echo "label,config,mean_ms,speedup" > "$RESULT"

run_one() {
    local img=$1
    local ksize=$2
    local label=$3
    local TMP=$(mktemp)
    ./build/gpu_bench -i "$img" -K "$ksize" -j "$THREADS" \
                      -w "$WARMUP" -r "$RUNS" -L "$label" > "$TMP"
    tail -n +2 "$TMP" >> "$RESULT"
    rm "$TMP"
    echo ""
}

run_one bench/images/tmnt.jpg    3  small_k3
run_one bench/images/tmnt.jpg    11 small_k11
run_one bench/images/ironman.jpg 3  large_k3
run_one bench/images/ironman.jpg 11 large_k11

echo "Saved $RESULT"
column -ts, < "$RESULT"
