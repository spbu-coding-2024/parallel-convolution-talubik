#!/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV = "bench/results/pipeline_results.csv"
OUT = "bench/results/pipeline_bench.png"

df = pd.read_csv(CSV)

CONFIGS     = ["naive", "pipeline_w1", "pipeline_w2"]
CONFIG_LBLS = ["naive",      "W=1",        "W=2"]

IMG_SIZES  = {"small": "828×802",  "large": "3840×1600"}
KSIZE_LBLS = {3: "3×3",           11: "11×11"}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Pipeline benchmark — mean per run  (100 measured + 2 warmup)",
    fontsize=13, fontweight="bold"
)

BLUE = "#4C72B0"
RED  = "#DD4444"

for row, img in enumerate(["small", "large"]):
    for col, ksize in enumerate([3, 11]):
        label = f"{img}_k{ksize}"
        ax    = axes[row][col]
        ax2   = ax.twinx()

        sub = (
            df[df["label"] == label]
            .set_index("config")
            .reindex(CONFIGS)
            .dropna()
        )

        x    = np.arange(len(sub))
        bars = ax.bar(x, sub["mean_ms"], color=BLUE, alpha=0.8, zorder=2)
        ax2.plot(x, sub["speedup"], "o-", color=RED, linewidth=2,
                 markersize=7, zorder=3)

        ax.set_title(
            f"{IMG_SIZES[img]} image  |  {KSIZE_LBLS[ksize]} kernel",
            fontsize=11
        )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [CONFIG_LBLS[CONFIGS.index(c)] for c in sub.index],
            fontsize=9
        )
        ax.set_ylabel("mean_ms (bars)", color=BLUE)
        ax2.set_ylabel("speedup vs naive (line)", color=RED)
        ax2.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax.tick_params(axis="y", labelcolor=BLUE)
        ax2.tick_params(axis="y", labelcolor=RED)
        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8, color=BLUE
            )

        for xi, (_, row_data) in zip(x, sub.iterrows()):
            s = row_data["speedup"]
            ax2.annotate(
                f"{s:.2f}×",
                xy=(xi, s),
                xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8, color=RED
            )

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved {OUT}")
