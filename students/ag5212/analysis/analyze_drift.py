"""Summarise the non-stationary runs (classes rotate every 500k steps).

    python analysis/analyze_drift.py

Reads results/drift/ and prints:
  1. per method, mean ± std over seeds: regret at 2.5M, last-100k accuracy,
     accuracy in each 500k segment
  2. recovery after each rotation: mean accuracy in the first 50k steps after
     each switch (500k, 1M, 1.5M, 2M), and steps until the 10k-step moving
     accuracy gets back to 90% of its level just before the switch
  3. paired differences of the main ensemble against every other method
"""
import numpy as np
from metrics import RESULTS, PERIOD, SWITCHES, SEEDS, recovery_steps

DRIFT = RESULTS / 'drift'
ORDER = ['ensce_g0.005_lr1', 'ensce_g0.005_lr0.1', 'nb1ce_g0_lr0.1',
         'boot_avg_p1', 'boot_avg_p1_g0.005', 'nucb_nu0.01_lam1.0', 'nb1g0_h100_lr1',
         'nb3', 'nb2', 'cts', 'linucb', 'banditron', 'random']


def load(name, seed):
    p = DRIFT / f'{name}_seed{seed}.npy'
    return np.load(p).astype(np.float64) if p.exists() else None


data = {m: {s: load(m, s) for s in SEEDS} for m in ORDER}
data = {m: {s: r for s, r in d.items() if r is not None} for m, d in data.items()}
data = {m: d for m, d in data.items() if d}

print('=== Non-stationary: regret at 2.5M and accuracy per 500k segment (mean over seeds) ===')
for m, d in data.items():
    R = np.array([(0.93 - r).sum() for r in d.values()])
    acc = np.array([r[-100_000:].mean() for r in d.values()])
    seg = np.array([r.reshape(5, -1).mean(axis=1) for r in d.values()]).mean(axis=0)
    print(f"{m:20s} n={len(d):2d}  regret {R.mean():>10,.0f} ± {R.std():>7,.0f}  last100k {acc.mean():.4f}  "
          f"segments {np.round(seg, 3).tolist()}")

print('\n=== Recovery after each rotation ===')
print('first-50k accuracy after the switch at 500k / 1M / 1.5M / 2M; median steps to 90% of pre-switch level')
for m, d in data.items():
    first = np.array([[r[s:s + 50_000].mean() for s in SWITCHES] for r in d.values()]).mean(axis=0)
    steps = [recovery_steps(r, s) for r in d.values() for s in SWITCHES]
    done = [x for x in steps if x is not None]
    med = f"{int(np.median(done)):,}" if done else '-'
    print(f"{m:20s} first 50k {np.round(first, 3).tolist()}  median recovery {med:>8s} steps  "
          f"(not recovered: {len(steps) - len(done)}/{len(steps)})")

PILOT = RESULTS / 'drift_pilot'
if PILOT.exists():
    print('\n=== Drift pilot, seed 100 (lowest regret first) ===')
    rows = []
    for p in PILOT.glob('*_seed100.npy'):
        r = np.load(p).astype(np.float64)
        seg = np.round(r.reshape(5, -1).mean(axis=1), 3).tolist()
        rec = [recovery_steps(r, s) for s in SWITCHES]
        rows.append(((0.93 - r).sum(), p.stem, seg, sum(x is None for x in rec)))
    for reg, stem, seg, stuck in sorted(rows):
        print(f"{stem:28s} regret {reg:>10,.0f}  segments {seg}  not recovered {stuck}/4")

for MAIN in ['ensce_g0.005_lr1', 'boot_avg_p1']:          # cross-entropy ensemble, squared-error ensemble
    if MAIN not in data:
        continue
    print(f'\n=== Paired differences: {MAIN} vs others (regret at 2.5M; negative = {MAIN} better) ===')
    for m in data:
        if m == MAIN:
            continue
        seeds = sorted(set(data[MAIN]) & set(data[m]))
        if not seeds:
            continue
        d = np.array([(0.93 - data[MAIN][s]).sum() - (0.93 - data[m][s]).sum() for s in seeds])
        base = np.mean([(0.93 - data[m][s]).sum() for s in seeds])
        print(f"vs {m:20s} mean {d.mean():+11,.0f} ({d.mean() / base:+.1%})  wins {int((d < 0).sum())}/{len(seeds)}")