"""Score fixed predictions once. No fitting, selection, or learner feedback here."""
import gzip
import json

import numpy as np

from common import (HERE, STAGE1, STAGE2, RESULTS, digest, read_json, write_json,
                    write_csv, holdout_contexts, bounded_reward)

METRICS = ['match', 'cost_per_1000', 'utility']


def read_raw_scores(held, models, source):
    indices = {q['sample_id']: i for i, q in enumerate(held)}
    model_indices = {name: i for i, name in enumerate(models)}
    matches = np.full((len(held), len(models)), np.nan)
    costs = np.full_like(matches, np.nan)
    with gzip.open(source, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['split'] != 'test':
                continue
            i, j = indices[r['sample_id']], model_indices[r['model']]
            if np.isfinite(matches[i,j]) or r['numeric_match'] not in (0, 1):
                raise ValueError('Invalid or duplicate test feedback')
            matches[i,j], costs[i,j] = r['numeric_match'], r['historical_cost_usd']
    if not np.isfinite(matches).all() or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError('Incomplete or invalid test cache')
    return matches, costs


def read_compact_scores(held, models, source):
    """A score-only export for checkouts that omit the original answer texts."""
    with np.load(source, allow_pickle=False) as ds:
        if ds['ids'].tolist() != [q['sample_id'] for q in held] or ds['models'].tolist() != models:
            raise ValueError('Compact test cache IDs or model order differ from the frozen run')
        y, c = ds['matches'].astype(float), ds['costs'].copy()
    if y.shape != (len(held),len(models)) or c.shape != y.shape:
        raise ValueError('Invalid compact test cache shape')
    if not np.isin(y, [0,1]).all() or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError('Invalid compact test cache values')
    return y, c


def load_scores(held, models):
    raw = STAGE1/'data/evaluator_feedback.jsonl.gz'
    if raw.is_file():
        return read_raw_scores(held, models, raw)
    return read_compact_scores(held, models, RESULTS/'test_scores_only.npz')

def per_question(prob, y, c, r):
    return np.stack([(prob*y).sum(axis=-1), 1000*(prob*c).sum(axis=-1),
                     (prob*r).sum(axis=-1)], axis=-1)


def cases_from_actions(held, actions, matches, costs, models):
    """Run prespecified case search on frozen seed-zero predictions."""
    q = np.arange(len(held))
    selected = matches[q, actions]
    v2 = matches[:, 3]
    cheaper = costs[q, actions] < costs[:,3]
    cases = []
    for label, mask in [('Selected arm alone matches', (selected==1)&(v2==0)),
                        ('V2 alone matches', (selected==0)&(v2==1)),
                        ('Both match', (selected==1)&(v2==1))]:
        ix = np.flatnonzero(cheaper & mask)
        record = dict(case=label, qualifying_cases=int(len(ix)))
        if len(ix):
            i = int(ix[0])
            record.update(sample_id=held[i]['sample_id'], question=held[i]['question'],
                          selected_model=models[actions[i]], selected_match=int(selected[i]),
                          v2_match=int(v2[i]), selected_cost_usd=costs[i,actions[i]],
                          v2_cost_usd=costs[i,3])
        cases.append(record)
    return cases


def main():
    locked = read_json(RESULTS/'freeze.json')
    paths = [HERE/'protocol.json', HERE/'common.py', HERE/'freeze.py',
             STAGE2/'results/router_summary.json', RESULTS/'frozen_actions.npz']
    for path in paths:
        if digest(path) != locked['input_digests'][path.name]:
            raise ValueError(f'Freeze input changed: {path.name}')
    protocol = read_json(HERE/'protocol.json')
    held = holdout_contexts()
    cap, models = locked['cost_cap_usd'], locked['models']
    with np.load(RESULTS/'frozen_actions.npz', allow_pickle=False) as arr:
        if arr['ids'].tolist() != [q['sample_id'] for q in held]:
            raise ValueError('Test IDs differ from frozen prediction IDs')
        actions = {k: arr[k].copy() for k in arr.files if k != 'ids'}
    matches, costs = load_scores(held, models)
    n = len(held)
    per_q, summaries, shares, per_seed = {}, [], [], []
    for policy in locked['policies']:
        name, l = policy['policy'], policy['evaluation_lambda']
        r = bounded_reward(matches, costs, l, cap)
        if policy['kind'] == 'learned':
            act = actions[policy['key']]
            one_hot = np.eye(len(models))[act]
            seed_metrics = per_question(one_hot, matches, costs, r).mean(axis=1)
            for seed, metrics in zip(locked['training_seeds'], seed_metrics):
                per_seed.append(dict(policy=name, evaluation_lambda=l, seed=seed, **dict(zip(METRICS,metrics))))
            prob = one_hot.mean(axis=0)
            key_stats = {metric+'_seed_sd':float(sd) for metric,sd in zip(METRICS, np.std(seed_metrics,axis=0,ddof=1))}
        else:
            prob = np.broadcast_to(policy['weights'], (n,len(models)))
            key_stats = {metric+'_seed_sd':'' for metric in METRICS}
        per_q[(name,l)] = per_question(prob, matches, costs, r)
        means = per_q[(name,l)].mean(axis=0)
        summaries.append(dict(policy=name, evaluation_lambda=l, **dict(zip(METRICS,means)), **key_stats))
        shares.append(dict(policy=name, evaluation_lambda=l, **dict(zip(models,prob.mean(axis=0)))))
    write_csv(RESULTS/'test_summary.csv', summaries)
    write_csv(RESULTS/'test_runs.csv', per_seed)
    write_csv(RESULTS/'action_shares.csv', shares)
    rng = np.random.default_rng(7901)
    indices = rng.integers(n, size=(2000,n))
    contrasts = []
    for l in protocol['lambdas']:
        for comparator in ['NB1','LinUCB','Validation-best fixed','Validation-budget mixture']:
            diffs = per_q[('CA-NB1', l)] - per_q[(comparator, l)]
            draws = diffs[indices].mean(axis=1)
            lo,hi = np.quantile(draws, [.025,.975], axis=0)
            for metric, mean, lower, upper in zip(METRICS, diffs.mean(axis=0),lo,hi):
                contrasts.append(dict(policy='CA-NB1', comparator=comparator, evaluation_lambda=l,
                                      metric=metric, delta=mean, ci_low=lower, ci_high=upper))
    write_csv(RESULTS/'contrasts.csv', contrasts)
    reference = protocol['primary_lambda']
    factorial = [r for r in summaries if r['evaluation_lambda']==reference and
                 r['policy'] in ['NB1','CA-NB1','NB1-accuracy-only','CA-NB1-accuracy-only']]
    write_csv(RESULTS/'factorial.csv',factorial)
    diag = []
    yi,yv = matches[:,2:].mean(axis=0)
    ci,cv = costs[:,2:].mean(axis=0)*1000
    for l in protocol['lambdas']:
        y,c,_ = per_q[('CA-NB1', l)].mean(axis=0)
        p = (c-ci)/(cv-ci)
        feasible = 0 <= p <= 1
        baseline_y = yi*(1-p) + yv*p
        diag.append(dict(evaluation_lambda=l, target_cost_per_1000=c,
                         feasible=bool(feasible), v2_weight=p if feasible else '',
                         ca_match=y, mixture_match=baseline_y if feasible else '',
                         ca_minus_mixture_pp=(y-baseline_y)*100 if feasible else ''))
    write_csv(RESULTS/'matched_cost.csv',diag)
    primary = next(s for s in locked['policies'] if s['policy']=='CA-NB1' and s['evaluation_lambda']==reference)
    write_json(RESULTS/'cases.json',cases_from_actions(held, actions[primary['key']][0], matches, costs, models))
    print(f'Scored {n} held-out questions after confirming the prediction freeze.')


if __name__ == '__main__':
    main()
