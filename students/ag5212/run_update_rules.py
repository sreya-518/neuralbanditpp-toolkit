"""Part 1b: the update-rule study (paper, Section 3.6, Table 3).

    python run_update_rules.py                       NB2 and NB3 under rules B and C,
                                                     stationary and drift, seeds 0-9 (120 runs)
    python run_update_rules.py --rules B             one rule only
    python run_update_rules.py --settings drift      one setting only
    python run_update_rules.py --singles             15 single NB1 models, seed 0, under rules B and C

Rule A is the main reproduction (run_reproduction.py). Results:
    results/update_rules/<stationary|drift>_rule<B|C>/<nb2|nb3>_seed<k>.npy
    results/update_rules/singles_rule<B|C>/nb1_h<C>_lr<lr>_seed0.npy
Each NB2/NB3 run takes 13-18 min; all 120 take roughly 9-10 h with 4 workers.
Then: python analysis/update_rule_table.py and python analysis/compare_rules.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from neuralbandit.agents import SIZES, LRS
from neuralbandit.runner import RESULTS, base_parser, dispatch

OUT = RESULTS / 'update_rules'


def build_jobs(args):
    jobs = []
    if args.singles:
        singles = [(h, lr) for h in SIZES for lr in LRS][::-1]           # largest first
        jobs += [dict(name=f'nb1_rule{r}_h{h}_lr{lr}', file_name=f'nb1_h{h}_lr{lr}', seed=0,
                      out=OUT / f'singles_rule{r}')
                 for r in args.rules if r in ('B', 'C') for h, lr in singles]
    else:
        jobs += [dict(name=f'{a}_rule{r}', file_name=a, seed=s, out=OUT / f'{setting}_rule{r}',
                      drift=(setting == 'drift'))
                 for r in args.rules for setting in args.settings
                 for a in ['nb3', 'nb2'] for s in args.seeds]                # slowest first
    return jobs


if __name__ == '__main__':
    ap = base_parser(__doc__)
    ap.add_argument('--rules', nargs='+', default=['B', 'C'], choices=['B', 'C'])
    ap.add_argument('--settings', nargs='+', default=['stationary', 'drift'], choices=['stationary', 'drift'])
    ap.add_argument('--singles', action='store_true', help='15 single NB1 models (seed 0) under rules B and C')
    args = ap.parse_args()
    dispatch(build_jobs(args), args)
