"""Replay stored runs with this repository's code and check that they match step for step.

    python tests/check_reproducibility.py            quick: 20k-step prefixes of one run per agent
                                                     family, plus single-network drift runs that
                                                     cross a rotation (about 3-4 min on one core)
    python tests/check_reproducibility.py --full     also ensemble and NB2 runs across a rotation
                                                     (about 15 min)

Every run is deterministic given its seed, and the first n steps of a run do not depend
on its length, so a short rerun must equal the prefix of the stored 2.5M-step file.
Also runs the committee-scorer self-checks from neuralbandit/committee.py.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuralbandit.bandit import run                                   # noqa: E402
from neuralbandit.agents import make_agent                            # noqa: E402
from neuralbandit.committee import check_scores, check_views          # noqa: E402
from neuralbandit.runner import RESULTS, DRIFT_PERIOD, load_data      # noqa: E402

Q = 20_000
U = 'update_rules/'
# (folder, agent name, file name, seed, steps, drift)
QUICK = [
    ('stationary', 'random', None, 0, Q, False),
    ('stationary', 'banditron', None, 1, Q, False),
    ('stationary', 'linucb', None, 2, Q, False),
    ('stationary', 'cts', None, 3, Q, False),
    ('stationary', 'nb2', None, 0, Q, False),
    ('stationary', 'nb3', None, 4, Q, False),
    ('single_models', 'nb1_h25_lr0.1', None, 0, Q, False),
    (U + 'stationary_ruleB', 'nb2_ruleB', 'nb2', 5, Q, False),
    (U + 'stationary_ruleC', 'nb3_ruleC', 'nb3', 6, Q, False),
    (U + 'singles_ruleC', 'nb1_ruleC_h100_lr0.1', 'nb1_h100_lr0.1', 0, Q, False),
    ('extension', 'ensce_g0.005_lr1', None, 0, Q, False),
    ('extension', 'boot_avg', None, 3, Q, False),
    ('extension', 'boot_avg_p1', None, 8, Q, False),
    ('extension', 'nucb_nu0.01_lam1.0', None, 1, Q, False),
    ('extension', 'nts_nu0.01_lam0.1', None, 2, Q, False),
    ('extension', 'nb1ce_g0_lr0.1', None, 9, Q, False),
    ('ablations', 'nb1s_h100_lr1', None, 100, Q, False),
    ('ablations', 'boot_avg_m5', None, 100, Q, False),
    ('ablations', 'boot_ts', None, 100, Q, False),
    ('tuning', 'ensp1_b0.1', None, 100, Q, False),
    # drift: cross the first rotation at 500k
    ('drift', 'banditron', None, 0, 600_000, True),
    ('drift', 'nb1g0_h100_lr1', None, 7, 600_000, True),
    ('drift_pilot', 'nb1ce_g0.005_lr0.1', None, 100, 600_000, True),
]
FULL = [
    ('drift', 'ensce_g0.005_lr1', None, 0, 600_000, True),
    ('drift', 'nb2', None, 1, 600_000, True),
    (U + 'drift_ruleB', 'nb3_ruleB', 'nb3', 2, 600_000, True),
]


def check(folder, name, file_name, seed, n, drift, X, y):
    path = RESULTS / folder / f'{file_name or name}_seed{seed}.npy'
    if not path.exists():
        return 'MISSING', path
    stored = np.load(path, mmap_mode='r')[:n].astype(np.uint8)
    rewards = run(make_agent(name, seed), X, y, n, seed=seed,
                  drift_every=DRIFT_PERIOD if drift else None).astype(np.uint8)
    if np.array_equal(rewards, stored):
        return 'ok', path
    first = int(np.argmax(rewards != stored))
    return f'DIFFERS at step {first:,}', path


if __name__ == '__main__':
    X, y = load_data()
    print('committee scorer self-checks:')
    scorer = check_scores(make_agent('nb2', 0), X)
    check_views(scorer, X)

    cases = QUICK + (FULL if '--full' in sys.argv else [])
    failures = 0
    for case in cases:
        t0 = time.time()
        status, path = check(*case, X, y)
        failures += status != 'ok'
        print(f'{status:22s} {case[1]:22s} seed {case[3]:<3d} {case[4]:>9,} steps  '
              f'{path.relative_to(RESULTS.parent)}  ({time.time() - t0:.0f} s)', flush=True)
    print(f'\n{len(cases) - failures}/{len(cases)} stored runs reproduced exactly')
    sys.exit(1 if failures else 0)
