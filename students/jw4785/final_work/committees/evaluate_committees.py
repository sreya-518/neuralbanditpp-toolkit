"""Score the locked committee actions with the same evaluator used by the extension."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'routing'))
from common import digest, holdout_contexts, read_json, bounded_reward, tag, write_csv
from evaluate import load_scores


def main():
    results = HERE / 'results'
    manifest = read_json(results / 'freeze_manifest.json')
    for path, key in [(HERE / 'protocol.json', 'protocol_sha256'),
                      (results / 'locked_actions.npz', 'predictions_sha256')]:
        if digest(path) != manifest[key]:
            raise ValueError(f'Freeze integrity check failed for {path.name}')
    protocol = read_json(HERE / 'protocol.json')
    main_freeze = read_json(HERE.parent / 'routing/results/freeze.json')
    held = holdout_contexts()
    y, c = load_scores(held, main_freeze['models'])
    per_seed, summary = [], []
    with np.load(results / 'locked_actions.npz', allow_pickle=False) as arrays:
        if arrays['ids'].tolist() != [q['sample_id'] for q in held]:
            raise ValueError('Score IDs do not match locked prediction IDs')
        for penalty in protocol['lambdas']:
            for family in protocol['families']:
                choices = arrays[tag(family, penalty)]
                if choices.shape != (len(protocol['seeds']), len(held)):
                    raise ValueError('Invalid action array shape')
                ix = (np.arange(len(held)), choices)
                match, cost = y[ix], c[ix]
                reward = bounded_reward(match, cost, penalty, main_freeze['cost_cap_usd'])
                m = np.column_stack((match.mean(axis=1), 1000 * cost.mean(axis=1), reward.mean(axis=1)))
                columns = ['match', 'cost_per_1000', 'utility']
                for seed, scores in zip(protocol['seeds'], m):
                    per_seed.append(dict(policy=family, evaluation_lambda=penalty, seed=seed,
                                         **dict(zip(columns, scores))))
                summary.append(dict(policy=family, evaluation_lambda=penalty,
                                    **dict(zip(columns, m.mean(axis=0))),
                                    **dict(zip([k+'_seed_sd' for k in columns], m.std(axis=0, ddof=1)))))
    write_csv(results / 'test_by_seed.csv', per_seed)
    write_csv(results / 'test_summary.csv', summary)


if __name__ == '__main__':
    main()
