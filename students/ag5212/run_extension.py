"""Part 2: NeuralBandit++ and the extension baselines (paper, Sections 4-5; Tables 5 and 6).

Tuning (held-out seed 100 only, never used for evaluation):
    python run_extension.py --tune           ensemble UCB bonus beta grid, 500k steps    -> results/tuning/
    python run_extension.py --tune-neural    Neural UCB / Neural TS nu x lambda, 500k     -> results/tuning/
    python run_extension.py --drift-pilot    cross-entropy / exploration variants under drift,
                                             2.5M steps                                   -> results/drift_pilot/
Evaluation (seeds 0-9, 2.5M steps):
    python run_extension.py --stationary     Table 5                                      -> results/extension/
    python run_extension.py --drift          Table 6 (extension agents; the reproduction
                                             agents come from run_reproduction.py --drift) -> results/drift/

Main method: ensce_g0.005_lr1 = NeuralBandit++ (Ens-CE): 10 networks (100 hidden, lr 1)
with different initial weights, averaged; cross-entropy; gamma 0.005; every member trains
the played action on every round with step lr (Rule C). See neuralbandit/agents.py for all names.
A 10-member ensemble run takes about 13.5 min.
Then: python analysis/analyze_extension.py, analysis/aggregate_drift.py, analysis/analyze_drift.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from neuralbandit.runner import RESULTS, TUNING_SEED, base_parser, dispatch

N_STEPS_TUNE = 500_000
BETAS = [0.0, 0.05, 0.1, 0.25, 0.5]
NUS, LAMS = [0.01, 0.1, 1.0, 10.0], [0.1, 1.0]
NEURAL_FINAL = ['nucb_nu0.01_lam1.0', 'nts_nu0.01_lam0.1']      # best of the seed-100 grid

STATIONARY = ['ensce_g0.005_lr1',          # NeuralBandit++ (Ens-CE)
              'boot_avg_p1',               # Ens-SE (squared error, gamma 0)
              'boot_avg',                  # Ens-SE, bootstrapped (p = 0.8)
              'nb1g0_h100_lr1',            # single NB1, gamma 0
              'nb1_h100_lr1',              # single NB1, gamma 0.005 (cost of gamma)
              'nb1ce_g0_lr0.1'] + NEURAL_FINAL
DRIFT = ['ensce_g0.005_lr1', 'ensce_g0.005_lr0.1', 'boot_avg_p1', 'boot_avg_p1_g0.005',
         'nucb_nu0.01_lam1.0', 'nb1ce_g0_lr0.1', 'nb1g0_h100_lr1']
DRIFT_PILOT = ['ensce_g0_lr1', 'ensce_g0.005_lr1', 'ensce_g0_lr0.1', 'ensce_g0.005_lr0.1',
               'boot_avg_p1', 'boot_avg_p1_g0.005', 'nb2',
               'nb1ce_g0_lr1', 'nb1ce_g0.005_lr1', 'nb1ce_g0_lr0.1', 'nb1ce_g0.005_lr0.1',
               'nb1g0_h100_lr1']


def build_jobs(args):
    jobs = []
    if args.tune:
        jobs += [dict(name=f'ensp1_b{b}', seed=TUNING_SEED, out=RESULTS / 'tuning', n_steps=N_STEPS_TUNE)
                 for b in BETAS]
    if args.tune_neural:
        names = [f'{k}_nu{nu}_lam{lam}' for k in ['nucb', 'nts'] for nu in NUS for lam in LAMS]
        names += ['nucb_nu0.0_lam1.0']        # nu = 0: identical to the greedy single network
        jobs += [dict(name=n, seed=TUNING_SEED, out=RESULTS / 'tuning', n_steps=N_STEPS_TUNE) for n in names]
    if args.drift_pilot:
        jobs += [dict(name=n, seed=TUNING_SEED, out=RESULTS / 'drift_pilot', drift=True) for n in DRIFT_PILOT]
    if args.stationary:
        jobs += [dict(name=n, seed=s, out=RESULTS / 'extension') for n in STATIONARY for s in args.seeds]
    if args.drift:
        jobs += [dict(name=n, seed=s, out=RESULTS / 'drift', drift=True) for n in DRIFT for s in args.seeds]
    return jobs


if __name__ == '__main__':
    ap = base_parser(__doc__)
    for flag in ['--tune', '--tune-neural', '--drift-pilot', '--stationary', '--drift']:
        ap.add_argument(flag, action='store_true')
    args = ap.parse_args()
    jobs = build_jobs(args)
    if not jobs:
        ap.error('choose at least one of --tune, --tune-neural, --drift-pilot, --stationary, --drift')
    dispatch(jobs, args)
