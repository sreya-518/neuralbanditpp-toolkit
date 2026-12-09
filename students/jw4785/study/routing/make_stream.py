"""Build prequential routing streams from the cached four-model GSM8K outcomes.

Every format-eligible question (4,028) appears once per pass. Contexts are the
71 question features of the earlier study, produced by the encoder that was
fitted on its training split only. Rewards are the bounded utility
u = (match + lambda * (1 - min(cost / C, 1))) / (1 + lambda).

Outputs (in --out):
  routing_base.bin   one reward table, lambda = 0.25, historical prices
  routing_price.bin  two reward tables, lambda = 1: historical prices, and
                     Claude v2 priced at one tenth of its historical cost
Auxiliary channels per arm: numeric match, cost in USD under that table.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "engine"))
sys.path.insert(0, str(HERE.parents[1] / "final_work" / "routing"))
import common      # noqa: E402  (earlier study: data loading and reward definition)
import evaluate    # noqa: E402
import streams     # noqa: E402

PRICE_CUT = 0.1    # multiplier applied to Claude v2's cost in the second table


def load_all():
    config, sets = common.load_sets()
    held = common.holdout_contexts()
    encoder = common.QuestionFeatures.load(common.STAGE2 / "checkpoints")
    held_x = encoder.transform([q["question"] for q in held])
    held_y, held_c = evaluate.load_scores(held, config["models"])
    x = np.vstack([sets["train"]["X"], sets["validation"]["X"], held_x])
    y = np.vstack([sets["train"]["matches"], sets["validation"]["matches"], held_y])
    c = np.vstack([sets["train"]["costs"], sets["validation"]["costs"], held_c])
    ids = sets["train"]["ids"] + sets["validation"]["ids"] + [q["sample_id"] for q in held]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question IDs")
    # A fixed shuffle so that the earlier split boundaries carry no meaning in the stream.
    order = np.random.default_rng(20261126).permutation(len(ids))
    return config, x[order], y[order], c[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config, x, y, c = load_all()
    cap = config["cost_normalization_cap_from_training"]
    rows = [(np.arange(x.shape[1]), r) for r in x]
    summary = {"questions": len(x), "features": x.shape[1], "models": config["models"], "cost_cap_usd": cap}

    def tables(penalty, multipliers):
        rewards, aux = [], []
        for m in multipliers:
            cost = c * np.asarray(m)
            rewards.append(common.bounded_reward(y, cost, penalty, cap))
            aux.append(np.stack([y, cost], axis=1))
        return np.stack(rewards, axis=1), np.stack(aux, axis=1)

    for name, penalty, multipliers in [
        ("routing_base", 0.25, [[1, 1, 1, 1]]),
        ("routing_price", 1.0, [[1, 1, 1, 1], [1, 1, 1, PRICE_CUT]]),
    ]:
        rewards, aux = tables(penalty, multipliers)
        streams.write_stream(args.out / f"{name}.bin", rows, rewards, aux, n_features=x.shape[1])
        summary[name] = {
            "lambda": penalty, "cost_multipliers": multipliers,
            "fixed_arm_utility": rewards.mean(axis=0).tolist(),
            "per_question_oracle_utility": rewards.max(axis=2).mean(axis=0).tolist(),
            "fixed_arm_match": y.mean(axis=0).tolist(),
            "fixed_arm_cost_per_1000": (1000 * aux[:, :, 1].mean(axis=0)).tolist(),
        }
    (HERE / "stream_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
