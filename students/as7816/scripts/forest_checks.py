"""Forest Cover full-model checks (plan forest-full-model.md). python scripts/forest_checks.py {repro|recheck|fade|names <cache_subdir>...}
  repro : step 2. On Forest drift, seed 0, the fade class (rho 0) and the controller class (rho 0, an alarm that never fires)
          reproduce the first 300k steps of the saved phase3_drift/NB1_seed0 run bit for bit.
  recheck: F7 validation. mind_spike_recheck's alarm steps equal phase6d_spike_check's (seed by seed); the surprise dips
          (results/mind_spike_recheck_alarms.csv, from check_spikes.py) have median 0 and max 8,671.
  fade  : F2. From results/forest_full_fade_cal_summary.csv: 3-seed mean whole-run accuracy per fade, each fade's seed-paired
          difference from plain NB1 (2 SE), and the pick = best mean among the candidates, exact ties -> the faster fade.
  names : F6. Searches the LLM's cached reasons for the dataset-name terms; prints every hit.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import two_se  # noqa: E402

NB1 = yaml.safe_load(open(ROOT / "configs/phase3_drift.yaml"))["algorithms"][0]["params"]  # Phase 3 NB1 (C 100, lambda 1, gamma 0.005)
CANDIDATES = ["NB1-Fade_100k", "NB1-Fade_250k", "NB1-Fade_500k", "NB1-Fade_1M"]  # F2 (configs/forest_full_fade_cal.yaml), fastest first
TERMS = re.compile(r"forest|cover type|covertype|covtype|\bUCI\b|benchmark|rotat", re.IGNORECASE)


def pick_fade(acc):
    """acc: {label: 3-seed mean accuracy}. Best mean among CANDIDATES; exact ties -> the faster fade (earlier in CANDIDATES)."""
    return max(CANDIDATES, key=acc.get)  # max keeps the first of equal values = the faster fade


def repro():
    from algorithms.neuralbandit import NeuralBandit1Ctrl, NeuralBandit1Fade
    from evaluation.environments import forest_cover_stream, load_forest_cover
    from evaluation.runner import run
    X, y = load_forest_cover()
    saved = np.load(ROOT / "results/raw/phase3_drift/NB1_seed0.npz")["rewards"][:300_000]
    for cls, extra in ((NeuralBandit1Fade, {"rho": 0.0}), (NeuralBandit1Ctrl, {"rho": 0.0, "threshold": 1e12})):
        r = run(cls(7, seed=0, **NB1, **extra), forest_cover_stream(X, y, 300_000, 0, 500_000))
        print(f"{cls.__name__}: identical to phase3_drift/NB1_seed0 over 300k steps: {np.array_equal(r, saved)}")


def recheck():
    for f in sorted((ROOT / "results/raw/phase6d_spike_check").glob("*.npz")):
        same = np.array_equal(np.load(f)["alarm_steps"], np.load(ROOT / "results/raw/mind_spike_recheck" / f.name)["alarm_steps"])
        print(f"{f.stem}: alarm steps identical: {same}")
    d = pd.read_csv(ROOT / "results/mind_spike_recheck_alarms.csv").surprise_duration.dropna()
    print(f"surprise dip: median {d.median():.0f} (must be 0), max {d.max():.0f} (must be 8,671), "
          f"75th {d.quantile(.75):.0f} (log 5.3k), 90th {d.quantile(.9):.0f} (log 8.3k)")


def fade():
    df = pd.read_csv(ROOT / "results/forest_full_fade_cal_summary.csv")
    acc = df.pivot(index="seed", columns="label", values="mean_reward")
    rows = [{"label": l, "mean_acc": acc[l].mean(), "diff_vs_nb1": (acc[l] - acc["NB1"]).mean(),
             "diff_2se": two_se(acc[l] - acc["NB1"])} for l in ["NB1", *CANDIDATES]]
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    print("pick (best 3-seed mean, ties -> faster):", pick_fade(acc.mean().to_dict()))


def names(*subdirs):
    from llm import client
    hits = [(s, e["answer"]["reason"]) for s in subdirs for e in client.entries(client.CACHE / s)
            if e.get("answer") and TERMS.search(e["answer"].get("reason", ""))]
    print(f"{len(hits)} reasons mention a dataset-name term")
    for s, r in hits:
        print(f"  [{s}] {r}")


if __name__ == "__main__":
    {"repro": repro, "recheck": recheck, "fade": fade, "names": names}[sys.argv[1]](*sys.argv[2:])
