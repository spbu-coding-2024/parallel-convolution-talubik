#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$SCRIPT_DIR/.."
BIN="$ROOT/build/bench"
IMAGES_DIR="$SCRIPT_DIR/images"
RESULTS_DIR="$SCRIPT_DIR/results"

MAX_THREADS="${1:-8}"
RUNS="${2:-100}"

mkdir -p "$RESULTS_DIR"

# build bench binary
make -C "$ROOT" bench 2>&1

for IMAGE in "$IMAGES_DIR"/*.jpg "$IMAGES_DIR"/*.png; do
    [[ -f "$IMAGE" ]] || continue
    NAME="$(basename "$IMAGE" | sed 's/\.[^.]*$//')"
    OUT="$RESULTS_DIR/${NAME}.csv"

    echo "=== $NAME ==="
    OMP_PROC_BIND=close OMP_PLACES=cores \
    "$BIN" -i "$IMAGE" -j "$MAX_THREADS" -r "$RUNS" | \
        tee /dev/stderr | awk 'NR>3 { printf "%s,%s,%s,%s\n", $1,$2,$3,$4 }' > "$OUT"
    echo "Saved $OUT"
    echo ""
done

echo "All results in $RESULTS_DIR"
echo "Run: python3 bench/plot.py"
