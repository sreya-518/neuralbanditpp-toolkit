"""Part 1: reproduce NeuralBandit (paper, Sections 3.2-3.5; Tables 2 and 4).

    python run_reproduction.py --stationary     6 agents x seeds 0-9           -> results/stationary/
    python run_reproduction.py --drift          same, labels rotate every 500k -> results/drift/
    python run_reproduction.py --singles        15 single NB1 models, seed 0   -> results/single_models/
    python run_reproduction.py --tune-baselines Banditron / LinUCB / CTS grids, seed 0 -> results/tuning_baselines/
    python run_reproduction.py --all            stationary, drift and singles

Agents: Random, Banditron (gamma 0.01), LinUCB (alpha 0.5), CTS (v 0.1), NB2 and NB3
(15 models: hidden {1, 5, 25, 50, 100} x lr {0.01, 0.1, 1}; gamma 0.005,
gamma_model 0.1; update rule A). 2.5M steps per run.

Approximate cost per run: Banditron 30 s, NB2 13 min, NB3 18 min. One full
setting (60 runs) takes about 1.5-2.5 h with 4 workers.
Then: python analysis/aggregate.py and python analysis/aggregate_drift.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from neuralbandit.agents import SIZES, LRS
from neuralbandit.runner import RESULTS, N_STEPS, base_parser, dispatch

AGENTS = ['nb3', 'nb2', 'cts', 'linucb', 'banditron', 'random']     # slowest first
BASELINE_GRID = ([f'banditron_g{g}' for g in [0.005, 0.01, 0.05, 0.1]]
                 + [f'linucb_a{a}' for a in [0.01, 0.05, 0.1, 0.5, 1]]
                 + [f'cts_v{v}' for v in [0.01, 0.05, 0.1, 0.5, 1]])


def build_jobs(args):
    jobs = []
    if args.stationary or args.all:
        jobs += [dict(name=n, seed=s, out=RESULTS / 'stationary') for n in AGENTS for s in args.seeds]
    if args.drift or args.all:
        jobs += [dict(name=n, seed=s, out=RESULTS / 'drift', drift=True) for n in AGENTS for s in args.seeds]
    if args.singles or args.all:
        singles = [f'nb1_h{h}_lr{lr}' for h in SIZES for lr in LRS][::-1]   # largest first
        jobs += [dict(name=n, seed=0, out=RESULTS / 'single_models') for n in singles]
    if args.tune_baselines:
        jobs += [dict(name=n, seed=0, out=RESULTS / 'tuning_baselines') for n in BASELINE_GRID]
    for j in jobs:
        j.setdefault('n_steps', N_STEPS)
    return jobs


if __name__ == '__main__':
    ap = base_parser(__doc__)
    ap.add_argument('--stationary', action='store_true')
    ap.add_argument('--drift', action='store_true')
    ap.add_argument('--singles', action='store_true')
    ap.add_argument('--tune-baselines', action='store_true')
    ap.add_argument('--all', action='store_true')
    args = ap.parse_args()
    if not (args.stationary or args.drift or args.singles or args.tune_baselines or args.all):
        ap.error('choose at least one of --stationary, --drift, --singles, --tune-baselines, --all')
    dispatch(build_jobs(args), args)
