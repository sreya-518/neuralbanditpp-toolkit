
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("results/final_routing")
OUTPUT = Path("results/paper")
OUTPUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = {
    "none": "No drift",
    "task_mix": "Task mix",
    "regression": "Regression",
}

POLICIES = {
    "nb1_moderate": "NB1 (moderate)",
    "da_nb": "DA-NB",
    "rg_nb": "RG-NB",
    "rg_da_nb": "RG-DA-NB",
}

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
})

means = []
stds = []

for scenario in SCENARIOS:
    df = pd.read_csv(ROOT / scenario / "all_runs.csv")

    grouped = df.groupby("router")["accuracy"]

    means.append(
        grouped.mean().loc[list(POLICIES)] * 100
    )

    stds.append(
        grouped.std().loc[list(POLICIES)] * 100
    )

means = np.array(means)
stds = np.array(stds)

x = np.arange(len(SCENARIOS))
width = 0.19

fig, ax = plt.subplots(figsize=(7, 3))

for i, label in enumerate(POLICIES.values()):
    ax.bar(
        x + (i - 1.5) * width,
        means[:, i],
        width,
        yerr=stds[:, i],
        capsize=2,
        label=label,
    )

ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(SCENARIOS.values())
ax.set_ylim(bottom=0)
ax.legend(ncol=2)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "ablation_accuracy.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT / "ablation_accuracy.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("Figure saved to:", OUTPUT)
