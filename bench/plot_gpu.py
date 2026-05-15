#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV = "bench/results/gpu_bench.csv"
OUT = "bench/results/gpu_bench.png"

df = pd.read_csv(CSV)

IMG_LABELS = {"small": "828×802",  "large": "3840×1600"}
K_LABELS   = {3: "3×3",            11: "11×11"}
CONFIGS    = ["cpu_par", "gpu_naive", "gpu_tiled"]
CFG_LBLS   = ["CPU\n(8 thr)", "GPU\nnaive", "GPU\ntiled"]
COLORS     = ["#888888", "#4C72B0", "#DD4444"]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("CPU vs GPU naive vs GPU tiled  (mean of 100 runs, 3 warmup)",
             fontsize=13, fontweight="bold")

for row, img in enumerate(["small", "large"]):
    for col, ksize in enumerate([3, 11]):
        label = f"{img}_k{ksize}"
        ax    = axes[row][col]
        sub   = df[df["label"] == label].set_index("config").reindex(CONFIGS).dropna()
        x     = np.arange(len(sub))

        bars = ax.bar(x, sub["mean_ms"], color=COLORS, alpha=0.85, zorder=2)

        ax.set_title(f"{IMG_LABELS[img]} image  |  {K_LABELS[ksize]} kernel",
                     fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(CFG_LBLS, fontsize=9)
        ax.set_ylabel("mean_ms")
        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

        for bar, (_, row_data) in zip(bars, sub.iterrows()):
            h = bar.get_height()
            sp = row_data["speedup"]
            txt = f"{h:.2f} ms" + ("" if sp == 1.0 else f"\n{sp:.2f}×")
            ax.annotate(
                txt,
                xy=(bar.get_x() + bar.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=9, fontweight="bold"
            )

        ax.set_ylim(0, sub["mean_ms"].max() * 1.20)

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved {OUT}")
