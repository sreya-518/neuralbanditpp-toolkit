"""Early-horizon regret (10k, 25k, plus 100k for reference) from the saved runs.

    python analysis/early_regret.py

Two regret definitions, both cumulative up to step T:
  - regret_093: sum of (0.93 - reward), the reference used throughout this project
                (the paper's offline 93% classifier)
  - mistakes:   sum of (1 - reward), i.e. the number of wrong pulls. This is the
                "regret" in the Neural UCB / Neural TS papers' classification
                experiments (best arm always pays 1), so use it to compare with them.

Reads stationary runs from results/stationary/ (reproduction) and results/extension/
(extension), seeds 0-9. Prints mean ± std over seeds, then paired differences of the
main methods against NB2 and the single network (same start rows per seed).

Note: before the first rotation (step 500k) a drift run is identical to the
stationary run of the same agent and seed, so these numbers also hold for the
non-stationary panel.
"""
import numpy as np
import metrics  # noqa: F401  (utf-8 console output)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / 'results' / 'extension', ROOT / 'results' / 'stationary']
HORIZONS = [10_000, 25_000, 100_000]
SEEDS = range(10)
METHODS = [
    ('ensce_g0.005_lr1',   'Ensemble, cross-entropy (main)'),
    ('boot_avg_p1',        'Ensemble, squared error'),
    ('nucb_nu0.01_lam1.0', 'Neural UCB'),
    ('nts_nu0.01_lam0.1',  'Neural TS'),
    ('nb1g0_h100_lr1',     'Single network (gamma 0)'),
    ('nb1ce_g0_lr0.1',     'Single network, cross-entropy'),
    ('nb2',                'NB2'),
    ('nb3',                'NB3'),
    ('linucb',             'LinUCB'),
    ('cts',                'CTS'),
    ('banditron',          'Banditron'),
    ('random',             'Random'),
]
REFS = ['nb2', 'nb1g0_h100_lr1']
MAINS = ['ensce_g0.005_lr1', 'boot_avg_p1', 'nucb_nu0.01_lam1.0']


def load_prefix(name, seed, n):
    for d in DIRS:
        p = d / f'{name}_seed{seed}.npy'
        if p.exists():
            return np.load(p, mmap_mode='r')[:n].astype(np.float64)
    return None


n_max = max(HORIZONS)
runs = {}
for name, _ in METHODS:
    got = {s: load_prefix(name, s, n_max) for s in SEEDS}
    got = {s: r for s, r in got.items() if r is not None}
    if got:
        runs[name] = got


def stats(name, T, kind):
    vals = [(0.93 - r[:T]).sum() if kind == 'regret_093' else (1 - r[:T]).sum()
            for r in runs[name].values()]
    return np.mean(vals), np.std(vals)


for kind, title in [('mistakes', 'Mistakes (1 - reward): comparable with Neural UCB / TS papers'),
                    ('regret_093', 'Regret against the 0.93 reference (this project)')]:
    print(f'\n=== {title}: mean ± std over seeds ===')
    print(f"{'method':32s} n  " + '  '.join(f'{T // 1000:>4d}k{"":13s}' for T in HORIZONS))
    for name, label in METHODS:
        if name not in runs:
            print(f'{label:32s} (no files)')
            continue
        cells = '  '.join(f'{m:>8,.0f} ± {s:>6,.0f}' for m, s in (stats(name, T, kind) for T in HORIZONS))
        print(f'{label:32s} {len(runs[name]):2d} {cells}')

print('\n=== Paired differences in mistakes (negative = first method better; wins out of seeds) ===')
for m in MAINS:
    for ref in REFS:
        if m not in runs or ref not in runs or m == ref:
            continue
        seeds = sorted(set(runs[m]) & set(runs[ref]))
        parts = []
        for T in HORIZONS:
            d = np.array([(1 - runs[m][s][:T]).sum() - (1 - runs[ref][s][:T]).sum() for s in seeds])
            parts.append(f'{T // 1000}k {d.mean():+8,.0f} ({int((d < 0).sum())}/{len(seeds)})')
        print(f'{m:20s} vs {ref:16s} ' + '   '.join(parts))