"""Export minimal final evaluator inputs from the already scored course cache."""
import numpy as np

from common import STAGE1, RESULTS, holdout_contexts, read_json
from evaluate import read_compact_scores, read_raw_scores


def main():
    rows = holdout_contexts()
    models = read_json(RESULTS/'freeze.json')['models']
    source = STAGE1/'data/evaluator_feedback.jsonl.gz'
    y, c = read_raw_scores(rows, models, source)
    target = RESULTS/'test_scores_only.npz'
    np.savez_compressed(target, ids=np.asarray([q['sample_id'] for q in rows]),
                        models=np.asarray(models), matches=y.astype(np.uint8), costs=c)
    packed_y, packed_c = read_compact_scores(rows, models, target)
    np.testing.assert_array_equal(y, packed_y)
    np.testing.assert_array_equal(c, packed_c)
    print(f'Checked {y.size:,} score and cost pairs against the original evaluator cache.')


if __name__ == '__main__':
    main()
