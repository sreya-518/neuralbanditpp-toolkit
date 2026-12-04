
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiments.run_routing import (
    run_one,
    SCENARIOS,
    SEEDS,
    PASSES,
    OUTCOMES,
)

from LLM.baseline_router import load_picks
from models.sentence_encoder import load_embeddings
from nonstationary.drift_injector import (
    inject,
    load_outcomes,
)

OUTPUT = Path("results/paper")
OUTPUT.mkdir(parents=True, exist_ok=True)

ROOT = Path("results/final_routing")

POLICIES = {
    "nb1_moderate": "NB1 (moderate)",
    "da_nb": "DA-NB",
    "rg_nb": "RG-NB",
    "rg_da_nb": "RG-DA-NB",
    "linucb": "LinUCB",
    "router": "Baseline LLM",
}

TITLES = {
    "none": "No drift",
    "task_mix": "Task mix",
    "regression": "Model regression",
}


def main():

    torch.set_num_threads(1)

    # Load the original experimental data
    prompts = pd.read_parquet(
        "data/prompts.parquet"
    )

    ids = prompts["id"].tolist()
    domains = prompts["domain"].to_numpy()

    E, _ = load_embeddings(
        "data/embeddings.npy",
        ids
    )

    E = E.astype(np.float64)

    E = (
        (E - E.mean(axis=0))
        / (E.std(axis=0) + 1e-8)
    )

    X = np.hstack([
        E,
        np.ones((len(E), 1))
    ])

    picks, _ = load_picks(
        "data/router_picks.parquet",
        ids
    )

    # Retain prompts with graded outcomes
    with np.load(OUTCOMES) as outcomes:
        keep = np.isin(ids, outcomes["ids"])

    ids = [
        i for i, k in zip(ids, keep) if k
    ]

    domains = domains[keep]
    X = X[keep]
    picks = picks[keep]

    Q, C = load_outcomes(OUTCOMES, ids)

    horizon = PASSES * len(ids)

    assert len(ids) == 300
    assert horizon == 900

    steps = np.arange(horizon)

    # Publication figure settings
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
    })

    fig, axes = plt.subplots(
        1, 3,
        figsize=(8, 3),
        sharey=True
    )

    curve_rows = []

    for ax, scenario in zip(axes, TITLES):

        print(f"\nScenario: {scenario}")

        original = pd.read_csv(
            ROOT / scenario / "all_runs.csv"
        ).set_index(["router", "seed"])

        curves = {
            name: [] for name in POLICIES
        }

        for seed in SEEDS:

            stream = inject(
                Q,
                C,
                domains,
                scenario,
                horizon=horizon,
                seed=seed,
                **SCENARIOS[scenario]
            )

            for name in POLICIES:

                arms = run_one(
                    name,
                    X,
                    stream,
                    picks,
                    seed
                )

                reward = stream.Q[steps, arms]

                regret = (
                    stream.Q.max(axis=1)
                    - reward
                )

                # Verify against saved results
                expected = original.loc[
                    (name, seed)
                ]

                np.testing.assert_allclose(
                    reward.mean(),
                    expected["accuracy"],
                    rtol=0,
                    atol=1e-10,
                    err_msg=(
                        f"Accuracy mismatch: "
                        f"{scenario}, {name}, {seed}"
                    )
                )

                np.testing.assert_allclose(
                    regret.sum(),
                    expected["final_regret"],
                    rtol=0,
                    atol=1e-10,
                    err_msg=(
                        f"Regret mismatch: "
                        f"{scenario}, {name}, {seed}"
                    )
                )

                curves[name].append(
                    np.cumsum(regret)
                )

                print(
                    f"Verified: {name} | "
                    f"seed {seed} | "
                    f"regret {regret.sum():.0f}",
                    flush=True
                )

        # Plot mean cumulative regret
        for name, label in POLICIES.items():

            mean_curve = np.mean(
                curves[name],
                axis=0
            )

            ax.plot(
                steps + 1,
                mean_curve,
                label=label,
                linewidth=1.4
            )

            for step, value in enumerate(
                mean_curve, start=1
            ):
                curve_rows.append({
                    "scenario": scenario,
                    "router": name,
                    "step": step,
                    "mean_cumulative_regret": value,
                })

        if scenario != "none":

            ax.axvline(
                horizon // 2,
                linestyle="--",
                color="grey",
                linewidth=0.8
            )

        ax.set_title(TITLES[scenario])
        ax.set_xlabel("Step")
        ax.set_xlim(0, horizon)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, 450, 900])
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Cumulative regret")

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False
    )

    fig.tight_layout(
        rect=[0, 0.17, 1, 1]
    )

    fig.savefig(
        OUTPUT / "combined_regret.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / "combined_regret.pdf",
        bbox_inches="tight"
    )

    pd.DataFrame(curve_rows).to_csv(
        OUTPUT / "regret_curves.csv",
        index=False
    )

    plt.close(fig)

    print("\nAll regenerated results verified.")
    print("Figure saved to:", OUTPUT)


if __name__ == "__main__":
    main()
