"""Train all committee baselines; record actions before accessing any test labels."""
import json
from pathlib import Path
import sys

import numpy as np

from committee import NeuralCommittee
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'routing'))
from common import (QuestionFeatures, STAGE2, bounded_reward, digest, holdout_contexts,
                    load_sets, tag, train_policy, write_csv, write_json)


def main():
    plan = json.loads((HERE / 'protocol.json').read_text())
    cfg, sets = load_sets()
    val = sets['validation']
    holdout = holdout_contexts()
    encoder = QuestionFeatures.load(STAGE2 / 'checkpoints')
    test_features = encoder.transform([q['question'] for q in holdout])
    cap = cfg['cost_normalization_cap_from_training']
    predictions = {'ids': np.array([q['sample_id'] for q in holdout])}
    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    validation = []
    for penalty in plan['lambdas']:
        epsilon = 0.05 if penalty == .1 else .1
        for family in plan['families']:
            test_actions = []
            for seed in plan['seeds']:
                agent = NeuralCommittee(family, val['X'].shape[1], len(cfg['models']),
                                        plan['members'], plan['gamma_model'], epsilon, seed)
                online = train_policy(agent, sets['train'], penalty, cap, seed)
                v = agent.frozen_actions(val['X'])
                ix = (np.arange(len(v)), v)
                matches, costs = val['matches'][ix], val['costs'][ix]
                validation.append(dict(family=family, penalty=penalty, seed=seed,
                                       match=float(matches.mean()), cost_per_1000=float(1000*costs.mean()),
                                       utility=float(bounded_reward(matches, costs, penalty, cap).mean()), **online))
                test_actions.append(agent.frozen_actions(test_features))
            predictions[tag(family, penalty)] = np.stack(test_actions)
            print(f'Locked actions for {family}, lambda={penalty}', flush=True)
    np.savez_compressed(results / 'locked_actions.npz', **predictions)
    write_csv(results / 'validation.csv', validation)
    write_json(results / 'freeze_manifest.json', {
        'protocol_sha256': digest(HERE / 'protocol.json'),
        'predictions_sha256': digest(results / 'locked_actions.npz'),
        'seed_count': len(plan['seeds']), 'test_questions': len(holdout),
        'test_outcomes_used': False,
    })


if __name__ == '__main__':
    main()
