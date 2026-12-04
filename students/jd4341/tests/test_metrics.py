import numpy as np

from nb import metrics


def blocks(*segments):
    """Per-1,000-round correct counts from (number of blocks, accuracy) segments."""
    return np.concatenate([np.full(n, round(acc * 1000)) for n, acc in segments]).astype(np.int32)


def test_regrets():
    c = blocks((3, 1.0), (2, 0.0))
    assert list(metrics.oracle_regret(c)) == [0, 0, 0, 1000, 2000]
    assert np.allclose(metrics.reference_regret(c), [-70, -140, -210, 720, 1650])
    assert metrics.window_regret(c, 2000, 5000) == 2000
    assert metrics.last_accuracy(c, n=2000) == 0.0


def test_excess_regret_subtracts_the_stationary_run_over_the_same_rounds():
    drift, stationary = blocks((2, 0.8), (2, 0.5), (1, 0.8)), blocks((5, 0.9))
    # Rounds 2,000-4,000: 1,000 mistakes with drift, 200 without.
    assert metrics.excess_regret(drift, stationary, 2000, 4000) == 800
    assert metrics.excess_regret(drift, drift, 0, 5000) == 0


def test_drift_recovery_after_a_step_dip():
    c = blocks((500, 0.8), (30, 0.0), (470, 0.8))
    assert metrics.drift_recovery(c, 500_000) == 40_000


def test_drift_recovery_is_at_least_one_full_window():
    assert metrics.drift_recovery(blocks((1000, 0.8)), 500_000) == 10_000


def test_drift_recovery_tolerance_and_not_recovered():
    assert metrics.drift_recovery(blocks((500, 0.80), (500, 0.78)), 500_000) == 10_000
    assert metrics.drift_recovery(blocks((500, 0.80), (500, 0.779)), 500_000) == np.inf


def test_drift_recovery_limit_is_500k():
    late = blocks((500, 0.8), (491, 0.0), (9, 0.8))
    assert metrics.drift_recovery(late, 500_000) == np.inf
    just_in_time = blocks((500, 0.8), (490, 0.0), (10, 0.8))
    assert metrics.drift_recovery(just_in_time, 500_000) == 500_000


def test_drift_recovery_from_the_end_of_a_gradual_drift():
    # Pre-drift 0.8, a 100k phase-in from 500k that barely dips, a dip after it, then back.
    c = blocks((500, 0.8), (100, 0.79), (30, 0.0), (370, 0.8))
    assert metrics.drift_recovery(c, 500_000) == 10_000
    assert metrics.drift_recovery(c, 500_000, start=600_000) == 40_000
    assert metrics.drift_recovery(c, 500_000, start=600_000, limit=39_000) == np.inf
    assert metrics.recovery_outcome(c, 500_000, 0.65, start=600_000) == ("recovered", 40_000)
    assert metrics.recovery_outcome(c, 500_000, 0.65, start=600_000, limit=39_000) == ("not recovered", None)


def test_recovery_outcome_classes():
    back = blocks((500, 0.70), (30, 0.0), (470, 0.70))
    assert metrics.recovery_outcome(back, 500_000, 0.65) == ("recovered", 40_000)
    assert metrics.recovery_outcome(blocks((500, 0.70), (500, 0.60)), 500_000, 0.65) == ("not recovered", None)
    assert metrics.recovery_outcome(blocks((500, 0.64), (500, 0.70)), 500_000, 0.65) == ("not learned", None)
    assert metrics.recovery_outcome(blocks((1000, 0.65)), 500_000, 0.65) == ("recovered", 10_000)


def test_compare_recovery():
    fast, slow = ("recovered", 20_000), ("recovered", 90_000)
    lost, weak = ("not recovered", None), ("not learned", None)
    assert metrics.compare_recovery(fast, slow) == 1 and metrics.compare_recovery(slow, fast) == -1
    assert metrics.compare_recovery(slow, lost) == 1 and metrics.compare_recovery(weak, slow) == -1
    assert metrics.compare_recovery(lost, weak) == 0 and metrics.compare_recovery(fast, fast) == 0


def test_collapse_flag():
    assert metrics.collapsed(blocks((900, 0.7), (100, 0.49)))
    assert not metrics.collapsed(blocks((900, 0.4), (100, 0.5)))
    dips_before_drift = blocks((400, 0.7), (100, 0.49), (500, 0.7))
    assert metrics.collapsed(dips_before_drift, 500_000) and not metrics.collapsed(dips_before_drift)


def test_c1_criteria():
    clip = {"regret": [100] * 5, "accuracy": [0.70] * 5,
            "recovery": [("recovered", 50_000)] * 3 + [("not recovered", None)] * 2}
    c1 = {"regret": [90, 90, 90, 110, 110], "accuracy": [0.695] * 5,
          "recovery": [("recovered", 40_000)] * 2 + [("not recovered", None)] * 3}
    # Regret: the mean and 3 of 5 seeds favor C1. Recovery: 2 wins, 1 loss, 2 ties, and fewer recoveries.
    assert metrics.c1_criteria(c1, clip) == {"regret": True, "recovery": False, "stationary": True, "pass": True}
    c1["accuracy"] = [0.685] * 5
    assert not metrics.c1_criteria(c1, clip)["pass"]
    c1["accuracy"], c1["regret"] = [0.70] * 5, [90, 90, 110, 110, 60]
    c1["recovery"] = [("recovered", 40_000)] * 3 + [("not learned", None)] * 2
    assert metrics.c1_criteria(c1, clip) == {"regret": True, "recovery": True, "stationary": True, "pass": True}


def test_c1_recovery_needs_the_mean_when_every_run_recovers():
    clip = {"regret": [100] * 5, "accuracy": [0.70] * 5, "recovery": [("recovered", 100_000)] * 5}
    c1 = {"regret": [110] * 5, "accuracy": [0.70] * 5,
          "recovery": [("recovered", t) for t in (90_000, 90_000, 90_000, 200_000, 200_000)]}
    # 3 of 5 seeds favor C1, but the mean paired difference (+34k rounds) favors NB3-clip.
    assert metrics.c1_criteria(c1, clip) == {"regret": False, "recovery": False, "stationary": True, "pass": False}
    c1["recovery"] = [("recovered", t) for t in (90_000, 90_000, 90_000, 105_000, 105_000)]
    assert metrics.c1_criteria(c1, clip)["recovery"]


def test_drift_selection_rule():
    summaries = {
        "a": {"pre_drift_accuracy": 0.750, "post_drift_regret": 100_000, "drift_recovery": 90_000},
        "b": {"pre_drift_accuracy": 0.745, "post_drift_regret": 100_500, "drift_recovery": 50_000},
        "c": {"pre_drift_accuracy": 0.730, "post_drift_regret": 80_000, "drift_recovery": 10_000},
        "d": {"pre_drift_accuracy": 0.748, "post_drift_regret": 103_000, "drift_recovery": 20_000},
    }
    # c fails the 1-point guardrail, d is not within 1% of the lowest regret, b recovers faster than a.
    assert metrics.select_drift_config(summaries) == "b"
    summaries["b"]["drift_recovery"] = 90_000
    assert metrics.select_drift_config(summaries) == "a"


def test_paired_differences():
    result = metrics.paired([3.0, 5.0, 4.0], [1.0, 2.0, 2.0])
    assert np.allclose(result["diffs"], [2.0, 3.0, 2.0]) and np.isclose(result["mean"], 7 / 3)
    assert 0 < result["p"] < 0.05
