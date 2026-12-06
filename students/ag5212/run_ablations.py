"""Part 3: ablations (paper, Section 6).

    python run_ablations.py --long          held-out seed 100, 2.5M steps, stationary -> results/ablations/
    python run_ablations.py --exploration   short (100k-step) exploration / update-rule
                                            ablations                                  -> results/ablations/exploration/

--long (seed 100, 2.5M steps):
  bootstrapping        boot_avg (p = 0.8) vs boot_avg_p1 (no bootstrap), 10 members
  ensemble size        boot_avg_m5, boot_avg_m5_p1 (5 members)
  capacity             nb1_h1000_lr{0.01, 0.1, 1}: one 1,000-unit network
                       nb1s_h1000_lr{0.1, 1}, nb1s_h100_lr1: fan-in scaled initial weights
  exploration          boot_ts (ensemble Thompson sampling), boot_ucb_b0.1 (ensemble UCB)
  references           nb1_h100_lr1 (single network), nb2
--exploration (100k steps):
  seed 0: NB2's 15-model committee used as an ensemble (comm_*): TS and UCB under rule A
          (train only when played = predicted)           and rule E (= Rule C, weight 1), UCB with
          beta in {0, 1, 2}; NB2 for reference. Also saves the share of rounds that trained.
  seeds 0-4: boot_ts vs boot_avg vs the single network nb1_h100_lr1.
Then: python analysis/analyze_extension.py and python analysis/exploration_ablation.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from neuralbandit.bandit import run
from neuralbandit.agents import make_agent
from neuralbandit.runner import RESULTS, TUNING_SEED, REF, base_parser, dispatch, load_data, save_atomic

LONG = ['nb1s_h1000_lr1', 'nb1s_h1000_lr0.1', 'nb1_h1000_lr0.01', 'nb1_h1000_lr1', 'nb1_h1000_lr0.1',
        'boot_avg', 'boot_avg_p1', 'boot_ts', 'boot_ucb_b0.1', 'boot_avg_m5', 'boot_avg_m5_p1',
        'nb2', 'nb1s_h100_lr1', 'nb1_h100_lr1']                       # slowest first

OUT_EXPL = RESULTS / 'ablations' / 'exploration'
N_STEPS_EXPL = 100_000
EXPL_SEED0 = ['comm_ts_A', 'comm_ts_E', 'comm_ucb_A_b0.0', 'comm_ucb_A_b1.0', 'comm_ucb_A_b2.0',
              'comm_ucb_E_b0.0', 'comm_ucb_E_b1.0', 'nb2']
EXPL_SEEDS = [0, 1, 2, 3, 4]
EXPL_MULTI = ['boot_ts', 'boot_avg', 'nb1_h100_lr1']


def exploration_run(name, seed):
    """Like runner.one_run, but also saves the share of rounds that trained (ensemble agents)."""
    path = OUT_EXPL / f'{name}_seed{seed}.npy'
    if path.exists():
        return name, seed, 'already done'
    X, y = load_data()
    t0 = time.time()
    agent = make_agent(name, seed)
    r = run(agent, X, y, N_STEPS_EXPL, seed=seed)
    save_atomic(path, r.astype(np.uint8))
    if hasattr(agent, 'stats'):
        trained, capped = agent.stats()
        (OUT_EXPL / f'{name}_seed{seed}.json').write_text(json.dumps({'trained': trained, 'capped': capped}))
    return name, seed, f'regret {(REF - r).sum():,.0f}', f'last-20k acc {r[-20_000:].mean():.4f}', \
        f'{time.time() - t0:.0f} s'


def run_exploration(workers):
    OUT_EXPL.mkdir(parents=True, exist_ok=True)
    jobs = [(n, 0) for n in EXPL_SEED0] + [(n, s) for n in EXPL_MULTI for s in EXPL_SEEDS]
    print(f'{len(jobs)} jobs of {N_STEPS_EXPL:,} steps, {workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(exploration_run, *j) for j in jobs]):
            print(*f.result(), sep=' | ', flush=True)


if __name__ == '__main__':
    ap = base_parser(__doc__)
    ap.add_argument('--long', action='store_true')
    ap.add_argument('--exploration', action='store_true')
    args = ap.parse_args()
    if not (args.long or args.exploration):
        ap.error('choose --long and/or --exploration')
    if args.long:
        dispatch([dict(name=n, seed=TUNING_SEED, out=RESULTS / 'ablations') for n in LONG], args)
    if args.exploration and not args.dry_run:
        run_exploration(args.workers)
