"""Forest Cover full-model pieces (plan forest-full-model.md §4): per-step surprise, the controller without masks, the paired
verdict, the rough Phase 4 measure, the [N] rule, the threshold extension rule and the fade pick."""

import json

import numpy as np
import pandas as pd

from algorithms.neuralbandit import NeuralBandit1Ctrl
from evaluation.metrics import paired_clear, paired_verdict, rough_recovery, trailing_mean
from scripts.check_spikes import n_rule, surprise_dip
from scripts.forest_checks import pick_fade
from scripts.measure_ph import STEP, pick

from tests.toy import D, K, play

KW = dict(rho=1e-3, d=D, hidden=3, lam=0.5, gamma=0.2, seed=1)


def test_save_surprise_matches_surprises_and_changes_nothing():
    a, b = NeuralBandit1Ctrl(K, threshold=5.0, controller="probe", save_surprise=True, **KW), \
        NeuralBandit1Ctrl(K, threshold=5.0, controller="probe", **KW)
    ra, rb = play(a, 2000, mask=False), play(b, 2000, mask=False)
    assert ra == rb  # the option only adds a diagnostic
    da, db = a.diagnostics(), b.diagnostics()
    assert "surprise" not in db and len(da["surprise"]) == 2000
    np.testing.assert_allclose(da["surprise"], a.surprises(), rtol=1e-6)
    np.testing.assert_array_equal(da["alarm_steps"], db["alarm_steps"])


def test_controller_summary_without_masks():
    p = NeuralBandit1Ctrl(K, threshold=5.0, controller="probe", **KW)
    play(p, 3000, mask=False)  # Forest: every arm always available
    assert p.alarms
    s = json.loads(p.alarms[0]["summary"])
    assert {r["arm"] for r in s["arms"]} <= {f"arm_{k}" for k in range(K)}
    assert sum(r["play_share"]["recent"] for r in s["arms"]) <= 1.0 + 1e-6


def test_paired_verdict():
    lost_b = np.array([100, 120, 90, 110.0])
    total_b = np.array([500, 520, 480, 510.0])
    assert paired_verdict(lost_b - 50, lost_b, total_b, total_b) == "better"  # fewer lost, same total
    assert paired_verdict(lost_b - 50, lost_b, total_b - 40, total_b) == "trades performance for robustness"
    assert paired_verdict(lost_b + 50, lost_b, total_b, total_b) == "worse"
    assert paired_verdict(lost_b + [1, -1, 2, -2], lost_b, total_b, total_b) == "no clear difference"
    assert paired_clear([2, 3, 4], [1, 2, 3]) == 1 and paired_clear([1, 2, 3], [1, 2, 3]) == 0


def test_rough_recovery():
    c = np.r_[np.full(200_000, 0.8), np.full(30_000, 0.5), np.full(270_000, 0.8)]
    t = rough_recovery(c, 200_000, 500_000)
    assert 30_000 <= t <= 40_000  # falls below after the drift, back once the 10k window clears the dip
    assert rough_recovery(np.full(500_000, 0.8), 200_000, 500_000) == 0  # never below
    assert rough_recovery(np.r_[np.full(200_000, 0.8), np.full(300_000, 0.5)], 200_000, 500_000) is None  # not back


def test_surprise_dip_and_n_rule():
    s = np.zeros(60_000)
    s[30_000:35_000] = -1.0  # a dip; the alarm fires at step 33,000
    tr = trailing_mean(s, 3_000)
    d = surprise_dip(s, 33_000, tr)
    assert d == 5_000  # the first trailing window without the dip ends at step 38,000
    assert n_rule(8_671) == 10_000 and n_rule(10_000) == 10_000 and n_rule(0) == 5_000
    assert np.isnan(surprise_dip(s, 2_500, tr))  # an alarm in the first 3k steps has no 'before' window


def test_threshold_extension_rule():
    worst = pd.Series([0.5, 0.4, 0.35], index=[10.0, 20.0, 40.0])
    assert pick(worst, 0.4, lambda lam: 0.0) == 20.0  # a grid value qualifies, not the smallest
    assert pick(worst, 0.3, lambda lam: 0.2) == round(40.0 * STEP, 1)  # none qualifies: extend upward
    low = pd.Series([0.1, 0.05], index=[10.0, 20.0])
    seen = []
    assert pick(low, 0.3, lambda lam: seen.append(lam) or (0.1 if lam > 7 else 0.5)) == round(10.0 / STEP, 1)
    assert seen  # the smallest qualified: extended downward until a value fails, took the one above


def test_pick_fade_ties_go_faster():
    acc = {"NB1-Fade_100k": 0.80, "NB1-Fade_250k": 0.81, "NB1-Fade_500k": 0.81, "NB1-Fade_1M": 0.805}
    assert pick_fade(acc) == "NB1-Fade_250k"


def test_warmup_ignores_early_alarms_and_default_is_unchanged():
    base = NeuralBandit1Ctrl(K, threshold=2.0, controller="probe", **KW)
    zero = NeuralBandit1Ctrl(K, threshold=2.0, controller="probe", warmup=0, **KW)
    late = NeuralBandit1Ctrl(K, threshold=2.0, controller="probe", warmup=1500, **KW)
    r = [play(p, 3000, mask=False) for p in (base, zero, late)]
    assert r[0] == r[1] == r[2]  # the probe never boosts, so the play is identical
    assert [a["step"] for a in base.alarms] == [a["step"] for a in zero.alarms]  # warmup=0 = the old behaviour
    assert base.alarms and all(a["step"] > 1500 for a in late.alarms)
