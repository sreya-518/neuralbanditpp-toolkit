"""Choose the three LLMs for the RouterBench replay (EXTENSION X11).

Reads the cached RouterBench data (no download if cached) and writes
results/routerbench/model_summary.json and results/routerbench/arm_selection.json.

    python experiments/select_arms.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.envs.routerbench_data import load_routerbench  # noqa: E402
from src.envs.routerbench_select import (CHOSEN_TRIO, MIN_COST_RATIO, evaluate_trio,  # noqa: E402
                                        model_summary, rank_trios)

OUT = Path("results/routerbench")
TOP_N = 10


def main() -> None:
    data = load_routerbench()
    summary = model_summary(data)
    ranked = rank_trios(data, MIN_COST_RATIO)
    top = []
    for r in ranked[:TOP_N]:
        r = dict(r)
        r["models"] = list(r["models"])
        top.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_summary.json").write_text(json.dumps(summary, indent=2))
    chosen = evaluate_trio(data, CHOSEN_TRIO)
    chosen["models"] = list(chosen["models"])
    chosen_rank = next((i + 1 for i, r in enumerate(ranked) if tuple(r["models"]) == tuple(CHOSEN_TRIO)), None)
    selection = {"min_cost_ratio": MIN_COST_RATIO, "n_passing_trios": len(ranked),
                 "n_prompts": len(data.sample_ids), "categories": list(data.category_names),
                 "top_trios": top, "recommended": top[0] if top else None,
                 "chosen": chosen, "chosen_rank": chosen_rank}
    (OUT / "arm_selection.json").write_text(json.dumps(selection, indent=2))

    print(f"{'model':32s} {'acc':>6s} {'mean_cost':>10s}")
    for m, s in summary.items():
        print(f"{m:32s} {s['accuracy']:6.3f} {s['mean_cost']:10.6f}")
    print(f"\n{len(ranked)} trios pass; top {min(5, len(top))}:")
    for r in top[:5]:
        print(r["models"], "acc", [round(a, 3) for a in r["accuracy"]],
              "cost", [f"{c:.6f}" for c in r["mean_cost"]],
              "ratios", [round(x, 1) for x in r["cost_ratios"]], "headroom", round(r["headroom"], 4))


if __name__ == "__main__":
    main()
