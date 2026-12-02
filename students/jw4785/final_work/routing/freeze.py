"""Train policies and fix every test action using only train/validation scores."""
import json
import numpy as np

from common import (HERE, STAGE2, RESULTS, read_json, write_json, write_csv, digest,
                    load_sets, holdout_contexts, QuestionFeatures, CostAwareNB1,
                    NeuralBandit1, LinUCB, train_policy, frozen_actions,
                    optimal_validation_mixture, tag, bounded_reward)


def main():
    RESULTS.mkdir(exist_ok=True)
    protocol = read_json(HERE / 'protocol.json')
    conf, sets = load_sets()
    train, val = sets['train'], sets['validation']
    cap, models = conf['cost_normalization_cap_from_training'], conf['models']
    k = len(models)
    seeds = protocol['training_seeds']
    reference = protocol['primary_lambda']
    # Only question text, ID and split are available here for test.
    held = holdout_contexts()
    if set(r['question_sha256'] for r in held) & {r['question_sha256'] for ds in sets.values() for r in ds['rows']}:
        raise ValueError('Train/validation and held-out questions overlap')
    encoder = QuestionFeatures.load(STAGE2 / 'checkpoints')
    if not np.allclose(encoder.transform(val['questions'][:10]), val['X'][:10], atol=1e-12):
        raise ValueError('Stored feature pipeline does not reproduce validation features')
    test_x = encoder.transform([q['question'] for q in held])
    selected = read_json(STAGE2 / 'results/router_summary.json')['selected_configurations']
    params = {(r['family'], r['penalty']): r['parameters'] for r in selected}
    packets = {'ids': np.asarray([q['sample_id'] for q in held])}
    rows, roster, baselines = [], [], []
    runs = [(family, l, l, l, family) for l in protocol['lambdas']
            for family in ['NB1', 'CA-NB1', 'LinUCB']]
    # Accuracy-only training at the reference hyperparameters isolates reward design.
    for family in ['NB1', 'CA-NB1']:
        runs.append((family, 0., reference, reference, family + '-accuracy-only'))
    for family, train_l, eval_l, tune_l, out_name in runs:
        hyper = params[('LinUCB' if family == 'LinUCB' else 'NeuralBandit1', tune_l)]
        key = tag(out_name, eval_l)
        actions = []
        for seed in seeds:
            args = (train['X'].shape[1], k)
            if family == 'CA-NB1':
                agent = CostAwareNB1(*args, seed=seed, cost_settings=protocol['cost_exploration'], **hyper)
            elif family == 'NB1':
                agent = NeuralBandit1(*args, seed=seed, **hyper)
            else:
                agent = LinUCB(*args, seed=seed, **hyper)
            online = train_policy(agent, train, train_l, cap, seed)
            chosen = frozen_actions(agent, val['X'])
            actions.append(frozen_actions(agent, test_x))
            if out_name == 'CA-NB1' and eval_l == reference and seed == 0:
                np.savez_compressed(RESULTS/'primary_seed0.npz', **agent.state_dict())
            selected_y = val['matches'][np.arange(len(chosen)), chosen]
            selected_c = val['costs'][np.arange(len(chosen)), chosen]
            rows.append(dict(policy=out_name, seed=seed, training_lambda=train_l,
                             evaluation_lambda=eval_l, **online, validation_match=selected_y.mean(),
                             validation_cost_per_1000=selected_c.mean()*1000,
                             validation_utility=bounded_reward(selected_y, selected_c, eval_l, cap).mean()))
        packets[key] = np.asarray(actions)
        roster.append(dict(policy=out_name, key=key, training_lambda=train_l,
                           evaluation_lambda=eval_l, parameters=hyper, kind='learned'))
        print(key, flush=True)
    for l in protocol['lambdas']:
        val_rewards = bounded_reward(val['matches'], val['costs'], l, cap)
        weights = [('Fixed-' + name, w) for name,w in zip(['Mistral', 'Wizard', 'Instant', 'V2'], np.eye(k))]
        weights += [('Uniform', np.full(k, 1/k)),
                    ('Validation-best fixed', np.eye(k)[np.argmax(val_rewards.mean(axis=0))])]
        for w in [.25, .5, .75]:
            weights.append((f'Mix-V2-{int(w*100)}pct', np.array([0., 0., 1-w, w])))
        budget = np.mean([r['validation_cost_per_1000'] for r in rows if r['policy']=='CA-NB1' and r['evaluation_lambda']==l])
        mix, feasible = optimal_validation_mixture(val['costs'].mean(axis=0)*1000, val['matches'].mean(axis=0), budget)
        weights.append(('Validation-budget mixture', mix))
        baselines.append(dict(evaluation_lambda=l, target_val_cost_per_1000=budget,
                              validation_budget_feasible=bool(feasible), mixture_weights=mix.tolist()))
        for name, w in weights:
            roster.append(dict(policy=name, evaluation_lambda=l, kind='static', weights=w.tolist()))
    write_csv(RESULTS/'validation_runs.csv', rows)
    np.savez_compressed(RESULTS/'frozen_actions.npz', **packets)
    read_set = [HERE/'protocol.json', HERE/'common.py', HERE/'freeze.py',
                STAGE2/'results/router_summary.json', RESULTS/'frozen_actions.npz']
    write_json(RESULTS/'freeze.json', dict(models=models, training_questions=len(train['ids']),
        validation_questions=len(val['ids']), test_questions=len(held), cost_cap_usd=cap,
        training_seeds=seeds, policies=roster, budget_mixtures=baselines,
        input_digests={p.name:digest(p) for p in read_set},
        procedure='All test predictions and all static mixture weights fixed without reading test outcomes.'))
    print('Locked predictions and validation mixture weights.', flush=True)


if __name__ == '__main__':
    main()
