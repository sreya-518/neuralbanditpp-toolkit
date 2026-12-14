"""Arm selection for the RouterBench replay: choose three LLMs at separated price tiers (EXTENSION X11).

A trio is kept when (i) both consecutive mean-cost ratios are >= ``min_cost_ratio``, (ii) accuracy
rises strictly with cost, and (iii) no model is the best in every category (ties go to the cheaper
model), so that routing has headroom. Trios are ranked by oracle headroom, then oracle cost.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from src.envs.routerbench_data import RouterBenchData

MIN_COST_RATIO = 3.0
# User decision (2026-11-25), cheap -> expensive; rank 11 of 15 by headroom (EXTENSION X11).
CHOSEN_TRIO = ("mistralai/mistral-7b-chat", "gpt-3.5-turbo-1106", "gpt-4-1106-preview")


def model_summary(data: RouterBenchData) -> dict[str, dict]:
    """Per model: accuracy, mean cost (USD per question) and per-category accuracy."""
    out: dict[str, dict] = {}
    for j, m in enumerate(data.models):
        per_cat = {name: float(data.correct[data.category == c, j].mean())
                   for c, name in enumerate(data.category_names)}
        out[m] = {"accuracy": float(data.correct[:, j].mean()),
                  "mean_cost": float(data.cost[:, j].mean()),
                  "per_category_accuracy": per_cat}
    return out


def evaluate_trio(data: RouterBenchData, trio: tuple[str, str, str]) -> dict:
    """Metrics for one trio, with the models sorted by mean cost (cheap, mid, expensive)."""
    idx = sorted((data.models.index(m) for m in trio), key=lambda j: (float(data.cost[:, j].mean()), j))
    models = tuple(data.models[j] for j in idx)
    correct = data.correct[:, idx].astype(bool)
    cost = data.cost[:, idx]
    mean_cost = cost.mean(axis=0)
    acc = correct.mean(axis=0)

    best: dict[str, str] = {}
    for c, name in enumerate(data.category_names):
        cat_acc = correct[data.category == c].mean(axis=0)
        winner = 0
        for k in range(1, 3):                    # strict '>' keeps the cheaper model on ties
            if cat_acc[k] > cat_acc[winner]:
                winner = k
        best[name] = models[winner]
    n_best = {m: sum(1 for w in best.values() if w == m) for m in models}

    # oracle: cheapest correct arm, else cheapest arm (arms are in cost order per column, but the
    # per-prompt cheapest is taken from the actual costs)
    masked = np.where(correct, cost, np.inf)
    pick = np.where(correct.any(axis=1), masked.argmin(axis=1), cost.argmin(axis=1))
    rows = np.arange(len(pick))
    oracle_acc = float(correct[rows, pick].mean())
    oracle_cost = float(cost[rows, pick].mean())
    best_single = float(acc.max())
    return {
        "models": models,
        "accuracy": tuple(float(a) for a in acc),
        "mean_cost": tuple(float(c) for c in mean_cost),
        "cost_ratios": (float(mean_cost[1] / mean_cost[0]), float(mean_cost[2] / mean_cost[1])),
        "accuracy_increasing": bool(acc[0] < acc[1] < acc[2]),
        "best_model_per_category": best,
        "n_categories_best_by": n_best,
        "oracle_accuracy": oracle_acc,
        "oracle_mean_cost": oracle_cost,
        "best_single_accuracy": best_single,
        "headroom": oracle_acc - best_single,
        "oracle_cost_vs_exp": oracle_cost / float(mean_cost[2]),
    }


def rank_trios(data: RouterBenchData, min_cost_ratio: float = MIN_COST_RATIO) -> list[dict]:
    """All trios passing the X11 filters, sorted by headroom (desc) then oracle_cost_vs_exp (asc)."""
    n_cat = len(data.category_names)
    kept = []
    for trio in combinations(data.models, 3):
        r = evaluate_trio(data, trio)
        if (min(r["cost_ratios"]) >= min_cost_ratio and r["accuracy_increasing"]
                and max(r["n_categories_best_by"].values()) < n_cat):
            kept.append(r)
    kept.sort(key=lambda r: (-r["headroom"], r["oracle_cost_vs_exp"], r["models"]))
    return kept
