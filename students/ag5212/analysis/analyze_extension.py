"""Stationary extension results and the seed-100 ablations (paper, Table 5 and Section 6).

    python analysis/analyze_extension.py

Reads results/extension/ (seeds 0-9; NB2 from results/stationary/), results/tuning/ and
results/ablations/ (held-out seed 100), and prints:
  1. Table 5: regret at 2.5M (mean ± sample std, ddof=1), change vs NB2,
     last-100k accuracy
  2. paired differences, seeds 0-9 (same seed = same start row)
  3. tuning grids (seed 100, 500k steps)
  4. seed-100 ablations at 2.5M steps: bootstrapping, ensemble size, capacity, exploration
Missing files are listed, not treated as errors.
"""
import numpy as np
from metrics import RESULTS, REF, SEEDS

EXT, STAT, ABL, TUNE = (RESULTS / d for d in ['extension', 'stationary', 'ablations', 'tuning'])
CHECKPOINTS = [100_000, 500_000, 1_000_000, 2_500_000]
TABLE5 = [('boot_avg_p1',        'Ens-SE (squared error, gamma = 0)'),
          ('boot_avg',           'Ensemble, bootstrapped (p = 0.8)'),
          ('ensce_g0.005_lr1',   'Ens-CE (NeuralBandit++, cross-entropy, gamma = 0.005)'),
          ('nucb_nu0.01_lam1.0', 'Neural UCB'),
          ('nb1g0_h100_lr1',     'Single NB1 (gamma = 0)'),
          ('nts_nu0.01_lam0.1',  'Neural TS'),
          ('nb1ce_g0_lr0.1',     'Single NB1, cross-entropy (lr 0.1)'),
          ('nb1_h100_lr1',       'Single NB1 (gamma = 0.005)'),
          ('nb2',                'NB2')]


def load(path):
    if not path.exists():
        return None
    r = np.load(path).astype(np.float64)
    cum = np.cumsum(REF - r)
    return {'regret': {c: cum[c - 1] for c in CHECKPOINTS if c <= len(r)}, 'final': cum[-1],
            'last100k': r[-100_000:].mean()}


def find(name, seed):
    folder = ABL if seed == 100 else EXT
    p = folder / f'{name}_seed{seed}.npy'
    if not p.exists() and name == 'nb2' and seed != 100:
        p = STAT / f'nb2_seed{seed}.npy'
    return load(p)


def fmt(res):
    return '  '.join(f"{c // 1000}k {v:>9,.0f}" for c, v in res['regret'].items()) + \
           f"  | last100k {res['last100k']:.4f}"


# 1. Table 5 -------------------------------------------------------------------
table = {m: {s: find(m, s) for s in SEEDS} for m, _ in TABLE5}
nb2_mean = np.mean([d['final'] for d in table['nb2'].values() if d]) if any(table['nb2'].values()) else None
print('=== Table 5: stationary, seeds 0-9, 2.5M steps ===')
print(f"{'Method':55s} {'n':>2s}  {'Regret at 2.5M':>20s}  {'vs NB2':>7s}  Acc. last 100k")
for m, label in TABLE5:
    got = [d for d in table[m].values() if d is not None]
    if not got:
        print(f'{label:55s} (no files)')
        continue
    reg = np.array([d['final'] for d in got])
    acc = np.array([d['last100k'] for d in got])
    rel = f'{reg.mean() / nb2_mean - 1:+.1%}' if nb2_mean and m != 'nb2' else '–'
    print(f"{label:55s} {len(got):2d}  {reg.mean():>10,.0f} ± {reg.std(ddof=1):>7,.0f}  {rel:>7s}  "
          f"{100 * acc.mean():.1f}% ± {100 * acc.std(ddof=1):.1f}")

# 2. Paired differences ----------------------------------------------------------
print('\n=== Seeds 0-9: paired differences (negative regret = first method better) ===')
PAIRS = [('ensce_g0.005_lr1', r) for r in ['nb2', 'nb1g0_h100_lr1', 'boot_avg_p1', 'nb1ce_g0_lr0.1']] + \
        [('boot_avg_p1', r) for r in ['nb2', 'nb1g0_h100_lr1', 'boot_avg']] + \
        [('nucb_nu0.01_lam1.0', 'nb1g0_h100_lr1'), ('nts_nu0.01_lam0.1', 'nb1g0_h100_lr1'),
         ('nb1_h100_lr1', 'nb1g0_h100_lr1')]
for m, ref in PAIRS:
    seeds = [s for s in SEEDS if table.get(m, {}).get(s) and table.get(ref, {}).get(s)]
    if not seeds:
        continue
    d = np.array([table[m][s]['final'] - table[ref][s]['final'] for s in seeds])
    base = np.mean([table[ref][s]['final'] for s in seeds])
    acc = np.mean([table[m][s]['last100k'] - table[ref][s]['last100k'] for s in seeds]) * 100
    print(f"{m:20s} vs {ref:16s}: mean {d.mean():+9,.0f} ({d.mean() / base:+.1%}), "
          f"wins {int((d < 0).sum())}/{len(seeds)}, last100k {acc:+.2f} points")

# 3. Tuning grids ------------------------------------------------------------------
if TUNE.exists():
    print('\n=== Tuning grids: seed 100, 500k steps (lowest regret first, per method) ===')
    runs = []
    for p in TUNE.glob('*_seed100.npy'):
        r = np.load(p).astype(np.float64)
        runs.append((p.stem.split('_')[0], (REF - r).sum(), r[-100_000:].mean(), p.stem))
    for kind in sorted({k for k, *_ in runs}):
        for _, reg, acc, stem in sorted([x for x in runs if x[0] == kind], key=lambda x: x[1]):
            print(f'{stem:28s} regret {reg:>9,.0f}  last100k {acc:.4f}')

# 4. Seed-100 ablations -----------------------------------------------------------
print('\n=== Seed 100 ablations, 2.5M steps (regret vs the single network nb1_h100_lr1) ===')
base = find('nb1_h100_lr1', 100)
GROUPS = [('ensembles', ['boot_avg_p1', 'boot_avg', 'boot_avg_m5_p1', 'boot_avg_m5']),
          ('capacity', ['nb1_h100_lr1', 'nb1_h1000_lr0.01', 'nb1_h1000_lr0.1', 'nb1_h1000_lr1',
                        'nb1s_h100_lr1', 'nb1s_h1000_lr0.1', 'nb1s_h1000_lr1']),
          ('exploration', ['boot_ts', 'boot_ucb_b0.1']),
          ('reference', ['nb2'])]
res = {}
for title, names in GROUPS:
    print(f'-- {title}')
    for name in names:
        res[name] = find(name, 100)
        if res[name] is None:
            print(f'   {name:18s} (no file)')
            continue
        diff = '' if base is None else f"  vs single {res[name]['final'] - base['final']:+,.0f}"
        print(f'   {name:18s} {fmt(res[name])}{diff}')


def saving(a, b):
    if res.get(a) and res.get(b):
        return f"{res[a]['final'] - res[b]['final']:+,.0f}"
    return 'n/a'


print('\nKey ablation numbers (regret difference at 2.5M, seed 100):')
print(f"  bootstrapping, 10 members (boot_avg - boot_avg_p1):        {saving('boot_avg', 'boot_avg_p1')}")
print(f"  bootstrapping, 5 members (boot_avg_m5 - boot_avg_m5_p1):   {saving('boot_avg_m5', 'boot_avg_m5_p1')}")
print(f"  5 members, no bootstrap vs 10 bootstrapped:               {saving('boot_avg_m5_p1', 'boot_avg')}")
print(f"  ensemble TS vs single network (boot_ts - nb1_h100_lr1):   {saving('boot_ts', 'nb1_h100_lr1')}")
if all(res.get(n) for n in ['nb1_h100_lr1', 'boot_avg_p1', 'boot_avg_m5_p1']):
    gain10 = res['nb1_h100_lr1']['final'] - res['boot_avg_p1']['final']
    gain5 = res['nb1_h100_lr1']['final'] - res['boot_avg_m5_p1']['final']
    print(f"  share of the 10-member gain over a single network kept by 5 members: {gain5 / gain10:.0%}")
