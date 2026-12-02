"""MIND results table (seeds 0-9), computed as in the paper's Table 1: python scripts/main_result.py {main|table}

main  = NB1 and the full model (runs main_mind_e3/e4, scripts/reproduce_main.sh);
table = all eight versions of Table 1 (runs table_mind_e3/e4, scripts/reproduce_table.sh).
Lost = clicks lost in the 500k steps after each planted shift vs. the same seed's no-shift run; normal week = real-week
click rate; recovery = 95% stopwatch on the 10-seed mean curves, averaged over shifts 1-3 ('>' = a lower bound);
pays off at = changes per 1M steps above which the version beats NB1; † = clearly different from NB1 (seed-paired).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import clicks_lost, paired_clear, recovery, trailing_mean  # noqa: E402

SHIFTS, WINDOW, W = [300_000, 1_000_000, 1_500_000], 500_000, 10_000
VERSIONS = {"NB1": "NB1", "NB2": "NB2", "NB3": "NB3", "LinUCB": "LinUCB", "Slow fade": "NB1-Fade_987k",
            "Boost every alarm": "NB1-Ctrl_B", "Wait-and-recheck rule": "NB1-Ctrl_BR", "Full model (LLM)": "NB1-LLM_C"}
run = sys.argv[1] if len(sys.argv) > 1 else "main"
raw = ROOT / "results/raw"


def version(label):
    e3, e4 = ([np.load(raw / f"{run}_mind_{e}/{label}_seed{s}.npz")["rewards"] for s in range(10)] for e in ("e3", "e4"))
    end = min(map(len, e4))
    ratio = np.mean([trailing_mean(x[:end], W) for x in e4], 0) / np.mean([trailing_mean(y[:end], W) for y in e3], 0)
    rec = [recovery(ratio, sh, nxt, W) for sh, nxt in zip(SHIFTS, SHIFTS[1:] + [end])]
    return dict(lost=np.array([[clicks_lost(x, y, sh, WINDOW) for sh in SHIFTS] for x, y in zip(e4, e3)]),
                total=np.array([y.sum(dtype=np.int64) for y in e3]), rate=np.array([y.mean() for y in e3]),
                length=np.mean([len(y) for y in e3]),
                recovery=("" if all(r["recovered"] for r in rec) else ">") + f"{np.mean([r['duration'] for r in rec]) / 1e3:.0f}")


res = {name: version(label) for name, label in VERSIONS.items() if (raw / f"{run}_mind_e3/{label}_seed0.npz").exists()}
nb1 = res["NB1"]
print("| Version | Lost, shift 1 | Lost, shift 2 | Lost, shift 3 | Normal week (%) | Recovery (k steps) | Pays off at ≥ (per 1M steps) |")
print("|---|---|---|---|---|---|---|")
for name, x in res.items():
    mark = lambda a, b: "†" if name != "NB1" and paired_clear(a, b) else ""  # noqa: E731
    lost = [f"{np.floor(x['lost'][:, j].mean() + 0.5):,.0f}{mark(x['lost'][:, j], nb1['lost'][:, j])}" for j in range(3)]
    gain, cost = (nb1["lost"] - x["lost"]).mean(), (nb1["total"] - x["total"]).mean()
    pays = "–" if name == "NB1" else "never" if gain <= 0 else "better on both" if cost <= 0 else f"{cost / gain * 1e6 / x['length']:.2f}"
    print(f"| {name} | {' | '.join(lost)} | {100 * x['rate'].mean():.2f}{mark(x['rate'], nb1['rate'])} | {x['recovery']} | {pays} |")
print("MIND, seeds 0-9. † = clearly different from NB1 (seed-paired, mean difference > 2 SE).")
