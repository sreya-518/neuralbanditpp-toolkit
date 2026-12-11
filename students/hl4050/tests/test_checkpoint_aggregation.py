import numpy as np

from ncb.runner import RunSpec, stack_by_label


def test_aggregate_sparse_and_ragged_diagnostics():
    specs = [RunSpec("method", "committee", {}, seed=seed) for seed in (1, 0, 2)]
    records = [
        dict(cum_reward=np.array([seed]), event=np.arange(seed))
        for seed in (1, 0, 2)
    ]
    records[0]["timing"] = np.array(7)
    result = stack_by_label(specs, records)["method"]
    np.testing.assert_array_equal(result["cum_reward"].ravel(), [0, 1, 2])
    np.testing.assert_array_equal(result["event@seed=2"], [0, 1])
    assert result["timing@seed=1"] == 7
