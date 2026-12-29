"""Render the README figure from the recorded development split."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "limits/results/frontier.csv").open() as stream:
    rows = list(csv.DictReader(stream))
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), layout="constrained")
selected = {"baseline": ("Original", "#174665"), "w64-k35-q7": ("Sparse distilled", "#b54d22"),
            "aug-w64-k35-q7": ("Affine augmented", "#398074")}
for ax in axes:
    for row in rows:
        name = row["name"]
        label, color = selected.get(name, (None,"#989b96"))
        ax.scatter(float(row["br"])/1000, 100*float(row["dev"]), color=color,
                   s=52 if label else 22, zorder=3 if label else 2, label=label)
    ax.grid(axis="y",color="#deded9",linewidth=.7)
    ax.spines[["right","top"]].set_visible(False)
    ax.set_xlabel("Brotli stylesheet size (kB)")
axes[0].set(xscale="log",ylabel="Development accuracy (%)",title="All 21 configurations")
axes[0].set_xticks([1,2,5,10,20,40],labels=["1","2","5","10","20","40"])
axes[1].set(xscale="log",xlim=(5,48),ylim=(95.5,97.8),title="Detail above 95.5%")
axes[1].set_xticks([6,10,20,40],labels=["6","10","20","40"])
axes[1].legend(frameon=False,loc="lower right",fontsize=9)
fig.savefig(root/"assets/compression.png",dpi=180)
