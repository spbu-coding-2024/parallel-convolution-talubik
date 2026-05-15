#!/usr/bin/env python3
"""Plot benchmark results from bench/results/*.csv

Usage:
    python3 bench/plot.py              # reads all CSVs from bench/results/
    python3 bench/plot.py a.csv b.csv  # explicit files
"""

import csv
import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib not found: pip install matplotlib")

BENCH_DIR = Path(__file__).parent
RESULTS_DIR = BENCH_DIR / "results"


def load(path):
    rows = []
    with open(path) as f:
        for line in csv.reader(f):
            if len(line) < 4:
                continue
            mode, threads, mean_ms, speedup = line[0], line[1], line[2], line[3]
            if threads == "-":
                continue
            rows.append((mode, int(threads), float(mean_ms), float(speedup)))
    return rows


def plot_dataset(axs, rows, title):
    modes = sorted(set(r[0] for r in rows))
    threads_all = sorted(set(r[1] for r in rows))

    ax_t, ax_s = axs

    for mode in modes:
        pts = sorted((r[1], r[2]) for r in rows if r[0] == mode)
        xs, ys = zip(*pts)
        ax_t.plot(xs, ys, marker="o", label=mode)

    ax_t.set_title(f"{title} — time")
    ax_t.set_xlabel("Threads")
    ax_t.set_ylabel("mean ms")
    ax_t.set_xticks(threads_all)
    ax_t.legend()
    ax_t.grid(True)

    for mode in modes:
        pts = sorted((r[1], r[3]) for r in rows if r[0] == mode)
        xs, ys = zip(*pts)
        ax_s.plot(xs, ys, marker="o", label=mode)

    ax_s.plot(threads_all, threads_all, linestyle="--", color="gray", label="ideal")
    ax_s.set_title(f"{title} — speedup")
    ax_s.set_xlabel("Threads")
    ax_s.set_ylabel("speedup")
    ax_s.set_xticks(threads_all)
    ax_s.legend()
    ax_s.grid(True)


if len(sys.argv) > 1:
    files = [Path(a) for a in sys.argv[1:]]
else:
    files = sorted(RESULTS_DIR.glob("*.csv"))

if not files:
    sys.exit(f"No CSV files found in {RESULTS_DIR}")

labels = [p.stem for p in files]

fig, axs = plt.subplots(len(files), 2, figsize=(12, 5 * len(files)))
if len(files) == 1:
    axs = [axs]

for i, (path, label) in enumerate(zip(files, labels)):
    rows = load(path)
    if not rows:
        print(f"Warning: {path} is empty, skipping")
        continue
    plot_dataset(axs[i], rows, label)

fig.tight_layout()
out = RESULTS_DIR / "results.png"
fig.savefig(out, dpi=150)
print(f"Saved {out}")
