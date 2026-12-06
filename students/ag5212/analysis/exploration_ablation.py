"""Short exploration / update-rule ablations (paper, Section 6), 100k steps.

    python analysis/exploration_ablation.py

Reads results/ablations/exploration/ (written by run_ablations.py --exploration) and prints:
  1. seed 0: NB2's 15-model committee used as an ensemble. Ensemble TS and UCB under
     rule A (train only when played = predicted) and rule E (= Rule C, weight 1),
     with the share of rounds on which the networks trained; NB2 for reference.
  2. seeds 0-4: ensemble Thompson sampling (boot_ts) and averaging (boot_avg) against
     the single network nb1_h100_lr1, paired by seed.
"""
import json
import numpy as np
from metrics import RESULTS, REF

OUT = RESULTS / 'ablations' / 'exploration'
ROWS = [('nb2',             'NB2'),
        ('comm_ucb_E_b0.0', 'committee, averaging (UCB beta 0), rule E'),
        ('comm_ucb_A_b0.0', 'committee, averaging (UCB beta 0), rule A'),
        ('comm_ucb_A_b1.0', 'committee, UCB beta 1, rule A'),
        ('comm_ucb_E_b1.0', 'committee, UCB beta 1, rule E'),
        ('comm_ucb_A_b2.0', 'committee, UCB beta 2, rule A'),
        ('comm_ts_A',       'committee, Thompson sampling, rule A'),
        ('comm_ts_E',       'committee, Thompson sampling, rule E')]


def load(name, seed):
    p = OUT / f'{name}_seed{seed}.npy'
    if not p.exists():
        return None, None
    stats = OUT / f'{name}_seed{seed}.json'
    return np.load(p).astype(np.float64), (json.loads(stats.read_text()) if stats.exists() else None)


print('=== Seed 0, 100k steps: NB2 committee as an ensemble ===')
print(f"{'agent':45s} {'regret':>8s}  {'last-20k acc':>12s}  trained")
for name, label in ROWS:
    r, st = load(name, 0)
    if r is None:
        print(f'{label:45s} (no file)')
        continue
    tr = f"{st['trained']:.1%}" if st else '–'
    print(f'{label:45s} {(REF - r).sum():>8,.0f}  {100 * r[-20_000:].mean():>11.1f}%  {tr}')

print('\n=== Seeds 0-4, 100k steps: regret vs the single network nb1_h100_lr1 ===')
for name in ['boot_ts', 'boot_avg']:
    d = []
    for s in range(5):
        a, _ = load(name, s)
        b, _ = load('nb1_h100_lr1', s)
        if a is not None and b is not None:
            d.append((REF - a).sum() - (REF - b).sum())
    if d:
        d = np.array(d)
        print(f'{name:10s} mean {d.mean():+7,.0f}, better on {int((d < 0).sum())}/{len(d)} seeds, '
              f'per seed {np.round(d).astype(int).tolist()}')
    else:
        print(f'{name:10s} (no files)')
