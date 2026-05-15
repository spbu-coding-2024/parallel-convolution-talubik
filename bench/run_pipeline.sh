#!/bin/bash
set -e
cd "$(dirname "$0")/.."

SMALL_DIR=bench/images/small
LARGE_DIR=bench/images/large
OUT_DIR=bench/out
RESULT=bench/results/pipeline_results.csv

mkdir -p "$SMALL_DIR" "$LARGE_DIR" "$OUT_DIR" bench/results

cp -n bench/images/tmnt.jpg    "$SMALL_DIR/" 2>/dev/null || true
cp -n bench/images/ironman.jpg "$LARGE_DIR/" 2>/dev/null || true

make pipeline-bench -s

export OMP_PROC_BIND=close
export OMP_PLACES=cores

WARMUP=${WARMUP:-2}
RUNS=${RUNS:-10}
REPEAT=${REPEAT:-16}
QCAP=${QCAP:-16}

echo "images_per_run=$REPEAT  queue_cap=$QCAP  writers=max(2,w/4)  warmup=$WARMUP  runs=$RUNS"
echo ""

# CSV header written once
echo "label,config,mean_ms,speedup" > "$RESULT"

for img in small large; do
    for ksize in 3 11; do
        LBL="${img}_k${ksize}"
        TMP=$(mktemp)
        ./build/pipeline_bench \
            -B "bench/images/$img" -O "$OUT_DIR" \
            -K "$ksize" -n "$REPEAT" -Q "$QCAP" \
            -w "$WARMUP" -r "$RUNS" \
            -L "$LBL" > "$TMP"
        # append data rows (skip header line)
        tail -n +2 "$TMP" >> "$RESULT"
        rm "$TMP"
        echo ""
    done
done

echo "Results saved to $RESULT"
