"""How much routable signal do the 71 question features carry?

A full-information check on the earlier study's training and validation
questions only (the 813 held-out questions are not read). Classifiers see the
correctness of BOTH Claude models on every training question, which no bandit
learner does, and rank validation questions by the predicted advantage of
Claude v2 over Claude Instant. Sending the top fraction f to v2 is compared
with a question-independent mixture that sends a random fraction f to v2.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "final_work" / "routing"))
import common  # noqa: E402

FRACTIONS = [0.25, 0.5, 0.75]
INSTANT, V2 = 2, 3


def routed_match(score, matches, fraction):
    order = np.argsort(-score, kind="stable")
    to_v2 = np.zeros(len(score), bool)
    to_v2[order[:int(round(fraction * len(score)))]] = True
    return np.where(to_v2, matches[:, V2], matches[:, INSTANT]).mean()


def main():
    _, sets = common.load_sets()
    train, val = sets["train"], sets["validation"]
    y = val["matches"]
    rankers = {
        "logistic (C=1)": lambda: LogisticRegression(C=1.0, max_iter=5000),
        "logistic (C=0.1)": lambda: LogisticRegression(C=0.1, max_iter=5000),
        "gradient boosting": lambda: GradientBoostingClassifier(random_state=0),
    }
    scores = {}
    for name, make in rankers.items():
        p = [make().fit(train["X"], train["matches"][:, arm]).predict_proba(val["X"])[:, 1] for arm in (INSTANT, V2)]
        scores[name] = p[1] - p[0]
    scores["oracle ranking"] = (y[:, V2] - y[:, INSTANT]).astype(float)
    rng = np.random.default_rng(0)
    random_scores = rng.normal(size=(1000, len(y)))
    rows = []
    for f in FRACTIONS:
        mixture = f * y[:, V2].mean() + (1 - f) * y[:, INSTANT].mean()
        noise = np.std([routed_match(s, y, f) for s in random_scores])
        for name, score in scores.items():
            routed = routed_match(score, y, f)
            rows.append({"ranker": name, "v2_fraction": f, "routed_match": routed, "mixture_match": mixture,
                         "gain_pp": 100 * (routed - mixture), "random_ranking_sd_pp": 100 * noise})
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / "ceiling.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("{ranker:18s} f={v2_fraction:.2f} routed {routed_match:.4f} mixture {mixture_match:.4f} "
              "gain {gain_pp:+.2f} pp (random-ranking SD {random_ranking_sd_pp:.2f})".format(**row))


if __name__ == "__main__":
    main()
