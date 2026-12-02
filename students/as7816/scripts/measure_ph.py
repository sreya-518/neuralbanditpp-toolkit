"""Alarm-threshold calibration by boosted-share budget. python scripts/measure_ph.py [forest]

MIND (default; Phase 6c step 4-5, plan phase-6c §4): MIND-small, NB1 + fade 1/100k, no shifts, seeds 100-102. Saves each seed's
surprise stream once (results/raw/phase6c_measure/), writes results/phase6c_measure.csv. MIND-large is never touched.
forest (plan forest-full-model.md F3): reads the per-step surprise saved by configs/forest_full_measure.yaml (stationary Forest,
seeds 100-102, 2.25M steps, the F2 base fade, an alarm that never fires) from results/raw/forest_full_measure/; writes
results/forest_full_measure.csv. MIND's files are never read or written in this mode.

Both: simulate PH offline over a lambda grid with the controller's logic (a 20k-step boost after each alarm, PH not fed during it,
then a fresh PH) -> boosted share per lambda. lambda_A / lambda_S = the smallest grid value whose boosted share is <= 10% / 30% on
every seed (pre-registered rule). Forest also applies F3's extension rule: if no value qualifies, extend upward with the same
spacing until the first that does; if the smallest qualifies, extend downward until the first that fails and take the value above.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nonstationary.drift import make_detector  # noqa: E402

SEEDS, LENGTH, BUDGETS = (100, 101, 102), 20_000, {"A": 0.10, "S": 0.30}
GRID = np.round(np.geomspace(10, 2000, 25), 1)
WARMUP = 0  # Forest: 23,000 (set in __main__); MIND: 0
STEP = (2000 / 10) ** (1 / 24)  # the grid's constant ratio (before rounding), for the extension rule


def mind_surprises(seed, data):
    from algorithms.neuralbandit import NeuralBandit1Fade
    from evaluation.environments import mind_rows, mind_stream
    path = ROOT / f"results/raw/phase6c_measure/surprise_seed{seed}.npy"
    if path.exists():
        return np.load(path)
    p, out = NeuralBandit1Fade(16, rho=1e-5, d=19, hidden=1, lam=1, gamma=0.005, seed=seed), []
    for x, R, av in mind_stream(data, mind_rows(data, seed), None):
        a = p.select(x, avail=av)
        out.append(R[a] - p._o[0, a])
        p.update(x, a, int(R[a]))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, s := np.array(out))
    return s


def simulate(s, lam, start=0):
    """Alarm steps (1-based) with the controller's boost / restart logic, on a fixed surprise stream; PH is fed from step
    `start` on (Forest warm-up)."""
    ph, alarms, t = make_detector(lam), [], start
    s = s.tolist() if isinstance(s, np.ndarray) else s  # python floats: same values, much faster to feed one by one
    while t < len(s):
        ph.update(s[t])
        t += 1
        if ph.drift_detected:
            alarms.append(t)
            t += LENGTH  # boosted: PH not fed
            ph = make_detector(lam)
    return alarms


def measure(streams, lams):
    """One row per (seed, lambda); the independent replays run in parallel."""
    keys = [(seed, lam) for seed in streams for lam in lams]
    alarms = Parallel(n_jobs=-1)(delayed(simulate)(streams[seed], lam, WARMUP) for seed, lam in keys)
    return pd.DataFrame([(seed, lam, len(al), sum(min(LENGTH, len(streams[seed]) - a) for a in al) / len(streams[seed]), al[:12])
                         for (seed, lam), al in zip(keys, alarms)],
                        columns=["seed", "lam", "alarms", "boosted_share", "first_alarm_steps"])


def pick(worst, budget, extra):
    """F3 rule on worst = max boosted share per lambda (index sorted); extra(lam) -> worst share of a new lambda."""
    ok = worst[worst <= budget]
    if not len(ok):  # extend upward until the first value that qualifies
        lam = worst.index.max()
        while True:
            lam = round(lam * STEP, 1)
            if extra(lam) <= budget:
                return lam
    lam = ok.index.min()
    if lam != worst.index.min():
        return lam
    while True:  # the smallest grid value qualifies: extend downward until the first that fails, take the value above
        lower = round(lam / STEP, 1)
        if lower <= 0 or extra(lower) > budget:
            return lam
        lam = lower


if __name__ == "__main__":
    forest = len(sys.argv) > 1 and sys.argv[1] == "forest"
    WARMUP = 23_000 if forest else 0  # Forest (user, Nov 22): PH ignores NB1's start-up learning = the LLM's 3k + 20k windows
    if forest:
        streams = {s: np.load(ROOT / f"results/raw/forest_full_measure/NB1-Measure_seed{s}.npz")["surprise"].astype(float)
                   for s in SEEDS}
    else:
        from evaluation.environments import load_mind
        data = load_mind("small")
        streams = {s: mind_surprises(s, data) for s in SEEDS}
    measured = {lam: d for lam, d in measure(streams, GRID).groupby("lam")}

    def extra(lam):  # Forest extension: replay a new lambda once, even if both budgets need it
        if lam not in measured:
            measured[lam] = measure(streams, [lam])
        return measured[lam].boosted_share.max()

    df = pd.concat(measured.values())
    worst = df.groupby("lam").boosted_share.max()
    print(df.pivot(index="lam", columns="seed", values="alarms").assign(max_boosted=worst.round(3)).to_string())
    for k, b in BUDGETS.items():  # MIND: the pre-registered 6c rule (no extension); Forest: F3 with extension
        ok = worst[worst <= b]
        lam = pick(worst, b, extra) if forest else (ok.index.min() if len(ok) else "none in grid")
        print(f"lambda_{k} (boosted <= {b:.0%} on every seed): {lam}")
    out = pd.concat(measured.values()).sort_values(["lam", "seed"]) if forest else df.sort_values(["seed", "lam"])  # incl. extended lambdas; MIND: original order
    out.to_csv(ROOT / f"results/{'forest_full_measure' if forest else 'phase6c_measure'}.csv", index=False)
