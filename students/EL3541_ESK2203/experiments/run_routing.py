
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.neuralbandit2 import NeuralBandit2
from algorithms.neuralbandit_policy import LinUCB, RandomPolicy

from algorithms.drift_aware_neuralbandit import (
    DriftAwareNeuralBandit
)

from algorithms.router_guided_neuralbandit import (
    RouterGuidedNeuralBandit
)

from LLM.baseline_router import load_picks
from models.sentence_encoder import load_embeddings
from nonstationary.drift_injector import inject, load_outcomes

try:
    from algorithms.neuralbandit3 import NeuralBandit3
except ImportError:
    NeuralBandit3 = None


OUTCOMES = "data/outcomes.npz"
PASSES = 3
SEEDS = [0, 1, 2, 3, 4]


# Environmental drift configurations
SCENARIOS = {
    "none": {},

    "task_mix": {
        "before": [1, 1, 0],
        "after": [0, 0, 1]
    },

    "regression": {
        "target": 2,
        "source": 1
    }
}


def run_one(name, X, stream, picks, seed):
    """
    Run one routing policy on one environment stream.

    Returns the selected arm at every round.
    """

    dim = X.shape[1]
    n_arms = stream.Q.shape[1]

    # Original NeuralBandit1
    if name == "nb1":

        router = NeuralBandit1(
            input_dim=dim,
            n_arms=n_arms,
            learning_rate=0.1,
            seed=seed
        )

    # NeuralBandit2
    elif name == "nb2":

        router = NeuralBandit2(
            input_dim=dim,
            n_arms=n_arms,
            seed=seed
        )

    # NeuralBandit3
    elif name == "nb3":

        router = NeuralBandit3(
            input_dim=dim,
            n_arms=n_arms,
            seed=seed
        )

    # Fixed moderate exploration control
    elif name == "nb1_moderate":

        router = NeuralBandit1(
            input_dim=dim,
            n_arms=n_arms,
            gamma=0.05,
            learning_rate=0.1,
            seed=seed
        )

    # Fixed high exploration control
    elif name == "nb1_high":

        router = NeuralBandit1(
            input_dim=dim,
            n_arms=n_arms,
            gamma=0.3,
            learning_rate=0.1,
            seed=seed
        )

    # Drift-Aware NeuralBandit
    elif name == "da_nb":

        router = DriftAwareNeuralBandit(
            input_dim=dim,
            n_arms=n_arms,
            gamma=0.05,
            learning_rate=0.1,
            drift_gamma=0.3,
            drift_learning_rate=0.3,
            window_size=50,
            drift_threshold=0.15,
            recovery_rounds=100,
            seed=seed
        )

    # Router-guided variants
    elif name in ("rg_nb", "rg_da_nb"):

        router = RouterGuidedNeuralBandit(
            input_dim=dim,
            n_arms=n_arms,
            gamma=0.05,
            learning_rate=0.1,
            drift_gamma=0.3,
            drift_learning_rate=0.3,
            window_size=50,
            drift_threshold=0.15,
            recovery_rounds=100,
            guidance_bonus=0.25,
            recovery_guidance_bonus=0.05,
            drift_enabled=(name == "rg_da_nb"),
            seed=seed
        )

    # Linear contextual bandit
    elif name == "linucb":

        router = LinUCB(
            n_arms,
            dim,
            alpha=0.1,
            seed=seed
        )

    # Random baseline
    elif name == "random":

        router = RandomPolicy(
            n_arms,
            seed=seed
        )

    elif name not in ("router", "best single model"):

        raise ValueError(f"Unknown policy: {name}")

    # Best fixed model in hindsight
    best_arm = int(
        stream.Q.mean(axis=0).argmax()
    )

    arms = np.empty(
        len(stream.order),
        dtype=int
    )

    # Online routing loop
    for t, i in enumerate(stream.order):

        x = X[i]

        # Router-guided NeuralBandit variants
        if name in ("rg_nb", "rg_da_nb"):

            router_arm = int(picks[i])

            arm, p = router.select_arm(
                x,
                router_arm
            )

            router.update(
                x,
                arm,
                int(stream.Q[t, arm]),
                p
            )

        # Original and drift-aware NeuralBandit variants
        elif name in (
            "nb1",
            "nb2",
            "nb3",
            "nb1_moderate",
            "nb1_high",
            "da_nb"
        ):

            arm, p = router.select_arm(x)

            router.update(
                x,
                arm,
                int(stream.Q[t, arm]),
                p
            )

        # LinUCB and random policies
        elif name in ("linucb", "random"):

            arm = router.act(x)

            router.learn(
                stream.Q[t, arm]
            )

        # Static LLM router
        elif name == "router":

            arm = int(picks[i])

        # Best single model baseline
        elif name == "best single model":

            arm = best_arm

        arms[t] = arm

    # Drift detection diagnostics
    if name in ("da_nb", "rg_nb", "rg_da_nb"):

        print(
            f"{name} diagnostics | "
            f"seed={seed} | "
            f"detections={router.drift_count} | "
            f"events={router.drift_events}",
            flush=True
        )

    return arms


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS),
        default="none"
    )

    scenario = parser.parse_args().scenario

    torch.set_num_threads(1)

    # Load prompts
    prompts = pd.read_parquet(
        "data/prompts.parquet"
    )

    ids = prompts["id"].tolist()
    domains = prompts["domain"].to_numpy()

    # Load and standardize prompt embeddings
    E, _ = load_embeddings(
        "data/embeddings.npy",
        ids
    )

    E = E.astype(np.float64)

    E = (
        (E - E.mean(axis=0))
        / (E.std(axis=0) + 1e-8)
    )

    # Add bias feature
    X = np.hstack([
        E,
        np.ones((len(E), 1))
    ])

    # Load static router recommendations
    picks, _ = load_picks(
        "data/router_picks.parquet",
        ids
    )

    # Keep only prompts with graded outcomes
    with np.load(OUTCOMES) as outcomes:

        keep = np.isin(
            ids,
            outcomes["ids"]
        )

    ids = [
        i for i, k in zip(ids, keep)
        if k
    ]

    domains = domains[keep]
    X = X[keep]
    picks = picks[keep]

    # Load reward and cost matrices
    Q, C = load_outcomes(
        OUTCOMES,
        ids
    )

    HORIZON = PASSES * len(ids)

    print(
        f"Prompts: {len(ids)} | "
        f"steps per run: {HORIZON}"
    )

    # All routing policies
    names = [
        "nb1",
        "nb2",
        "nb3",
        "nb1_moderate",
        "nb1_high",
        "da_nb",
        "rg_nb",
        "rg_da_nb",
        "linucb",
        "router",
        "random",
        "best single model"
    ]

    if NeuralBandit3 is None:
        names.remove("nb3")

    rows = []
    rewards = {}
    regrets = {}

    # Repeat experiments across random seeds
    for seed in SEEDS:

        # All policies receive the same environment
        # stream for this scenario and seed.
        stream = inject(
            Q,
            C,
            domains,
            scenario,
            horizon=HORIZON,
            seed=seed,
            **SCENARIOS[scenario]
        )

        steps = np.arange(HORIZON)

        stream_domains = domains[
            stream.order
        ]

        for name in names + ["oracle"]:

            # Oracle knows all available rewards
            if name == "oracle":

                arms = stream.Q.argmax(
                    axis=1
                )

            else:

                arms = run_one(
                    name,
                    X,
                    stream,
                    picks,
                    seed
                )

            # Observed reward for selected model
            reward = stream.Q[
                steps,
                arms
            ]

            # Instantaneous oracle-relative regret
            regret = (
                stream.Q.max(axis=1)
                - reward
            )

            # Identify before and after drift
            before_mask = stream.w == 0
            after_mask = stream.w == 1

            post_drift_indices = np.flatnonzero(
                after_mask
            )

            # Accuracy in the first 200 rounds
            # following the completed drift.
            early_post_drift = (
                reward[
                    post_drift_indices[:200]
                ].mean()
                if len(post_drift_indices) > 0
                else np.nan
            )

            # Total regret following drift
            post_drift_regret = (
                regret[
                    post_drift_indices
                ].sum()
                if len(post_drift_indices) > 0
                else np.nan
            )

            # Domain-specific accuracy
            math_mask = stream_domains == "math"
            coding_mask = stream_domains == "coding"
            qa_mask = stream_domains == "qa"

            rows.append({

                "router": name,

                "seed": seed,

                "accuracy": reward.mean(),

                "accuracy_before_drift": (
                    reward[before_mask].mean()
                    if before_mask.any()
                    else np.nan
                ),

                "accuracy_after_drift": (
                    reward[after_mask].mean()
                    if after_mask.any()
                    else np.nan
                ),

                "early_post_drift_accuracy": (
                    early_post_drift
                ),

                "accuracy_math": (
                    reward[math_mask].mean()
                    if math_mask.any()
                    else np.nan
                ),

                "accuracy_coding": (
                    reward[coding_mask].mean()
                    if coding_mask.any()
                    else np.nan
                ),

                "accuracy_qa": (
                    reward[qa_mask].mean()
                    if qa_mask.any()
                    else np.nan
                ),

                "final_regret": regret.sum(),

                "post_drift_regret": (
                    post_drift_regret
                ),

                "cost_per_1M_queries": (
                    stream.C[steps, arms].mean()
                    * 1e6
                )
            })

            rewards.setdefault(
                name, []
            ).append(reward)

            regrets.setdefault(
                name, []
            ).append(regret)

            print(
                f"seed {seed} | "
                f"{name:18s} | "
                f"accuracy {reward.mean():.3f} | "
                f"regret {regret.sum():.0f}",
                flush=True
            )

    # Separate output directory to preserve old results
    out = Path(
        f"results/final_routing/{scenario}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save individual experimental runs
    runs = pd.DataFrame(rows)

    runs.to_csv(
        out / "all_runs.csv",
        index=False
    )

    # Average results across seeds
    summary = (
        runs.drop(columns="seed")
        .groupby("router", sort=False)
        .mean()
    )

    summary.to_csv(
        out / "summary.csv"
    )

    # Save variability across seeds
    variability = (
        runs.drop(columns="seed")
        .groupby("router", sort=False)
        .std()
    )

    variability.to_csv(
        out / "std_summary.csv"
    )

    # Plot cumulative regret and rolling accuracy
    plt.rcParams.update({"font.size": 12})
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15, 5.5)
    )

    window = min(200, HORIZON)

    
    for name in [n for n in names if n not in ("nb1_moderate", "nb1_high")]:

        plot_label = "baseline" if name == "router" else name
        color = {"nb1": "C0", "nb2": "C1", "nb3": "C2", "linucb": "C3", "router": "C4", "random": "C5", "best single model": "C6", "da_nb": "C8", "rg_nb": "C9", "rg_da_nb": "k"}[name]
        style = "--" if name in ("da_nb", "rg_nb", "rg_da_nb") else "-"

        mean_regret = np.mean(
            regrets[name],
            axis=0
        )

        cumulative_regret = np.cumsum(
            mean_regret
        )

        ax1.plot(
            np.arange(1, HORIZON + 1),
            cumulative_regret,
            label=plot_label, color=color, linestyle=style
        )

        mean_reward = np.mean(
            rewards[name],
            axis=0
        )

        rolling = np.convolve(
            mean_reward,
            np.ones(window) / window,
            mode="valid"
        )

        ax2.plot(
            np.arange(window, HORIZON + 1),
            rolling,
            label=plot_label, color=color, linestyle=style
        )


    # Mark environmental drift
    if scenario != "none":

        for ax in (ax1, ax2):

            ax.axvline(
                HORIZON // 2,
                color="grey",
                linestyle="--",
                linewidth=0.8
            )

    ax1.set_ylabel("Cumulative regret")

    ax2.set_ylabel(
        f"Accuracy (rolling {window} steps)"
    )

    ax1.set_xlabel("Step")
    ax2.set_xlabel("Step")

    ax1.set_title("Cumulative regret")
    ax2.set_title("Rolling routing accuracy")

    h, l = ax2.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=12)

    fig.suptitle(
        f"Scenario: {scenario} "
        f"(mean over {len(SEEDS)} seeds)"
    )

    fig.tight_layout(rect = (0, 0.12, 1, 1))

    fig.savefig(
        out / "regret.png",
        dpi=150
    )

    plt.close(fig)

    # Print final summary
    print("\nFinal comparison:\n")

    print(
        summary.round(4).to_string()
    )

    print(
        f"\nSaved results to {out}/"
    )


if __name__ == "__main__":
    main()
