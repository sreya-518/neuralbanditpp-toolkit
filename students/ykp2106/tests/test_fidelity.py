import copy

import numpy as np
import pytest

from src.algorithms.original.banditron import Banditron
from src.algorithms.original.common import explore_probs
from src.algorithms.original.cts import ContextualTS
from src.algorithms.original.exp3 import Exp3
from src.algorithms.original.linucb import LinUCB
from src.algorithms.original.mlp import MLPBank
from src.algorithms.original.nb1 import NeuralBandit1
from src.algorithms.original.nb2 import MODEL_GRID, NeuralBandit2
from src.algorithms.original.nb3 import NeuralBandit3
from src.algorithms.original.random import RandomPolicy
from src.algorithms.registry import ALGOS, make_policy
from src.metrics import cumulative_regret, last_window_accuracy
from src.envs.covertype import (
    CovertypeStream,
    encode_features,
    equal_frequency_onehot,
    make_stream,
)

# --- Data & environment (REPRODUCTION D1–D11) ---
@pytest.mark.data
def test_D1_row_count(covertype_data):
    """REPRODUCTION D1"""
    assert covertype_data.X.shape[0] == covertype_data.y.shape[0] == 581_012

def test_D2_shuffle_is_seeded_permutation(tiny):
    """REPRODUCTION D2"""
    rows = lambda s: [CovertypeStream(tiny, np.random.default_rng(s)).perm[i] for i in range(10)]
    assert sorted(rows(0)) == list(range(10))
    assert rows(0) == rows(0) and rows(0) != rows(1)

def test_D3_equal_frequency_five_bins():
    """REPRODUCTION D3"""
    col = np.random.default_rng(0).normal(size=1003)
    oh = equal_frequency_onehot(col, 5)
    assert oh.shape == (1003, 5) and oh.dtype == np.uint8 and (oh.sum(1) == 1).all()
    assert set(oh.sum(0)) <= {200, 201}
    b = oh.argmax(1)
    assert all(col[b == j].max() <= col[b == j + 1].min() for j in range(4))

def test_D4_binary_columns_passed_through():
    """REPRODUCTION D4"""
    rng = np.random.default_rng(0)
    raw = np.hstack([rng.normal(size=(50, 10)),
                     np.eye(4)[rng.integers(4, size=50)], np.eye(40)[rng.integers(40, size=50)]])
    enc = encode_features(raw)
    assert (enc[:, 50:] == raw[:, 10:]).all()
    assert (enc[:, :50].reshape(50, 10, 5).sum(2) == 1).all()

@pytest.mark.data
def test_D5_94_binary_features_12_active(covertype_data):
    """REPRODUCTION D5"""
    X, act = covertype_data.X, covertype_data.active
    assert X.shape[1] == 94 and set(np.unique(X)) <= {0, 1}
    assert (X.sum(1) == 12).all() and act.shape == (581_012, 12)
    i = np.arange(0, 581_012, 997)
    assert (np.take_along_axis(X[i], act[i].astype(np.int64), 1) == 1).all()

@pytest.mark.data
def test_D6_seven_actions(covertype_data):
    """REPRODUCTION D6"""
    assert (np.unique(covertype_data.y) == np.arange(7)).all()
    assert make_stream("covertype", covertype_data, np.random.default_rng(0)).n_actions == 7

def test_D7_reward_is_correct_class(tiny):
    """REPRODUCTION D7"""
    s = CovertypeStream(tiny, np.random.default_rng(0))
    for t in range(20):
        assert [s.reward(t, a) for a in range(7)] == [int(a == s.label(t)) for a in range(7)]

def test_D8_loop_wraps_from_any_start(tiny):
    """REPRODUCTION D8 — also Review Focus 1"""
    for seed in range(20):
        s = CovertypeStream(tiny, np.random.default_rng(seed))
        for t in range(25):
            assert s.row(t) == s.perm[(s.start + t) % 10] == s.row(t + 10)

def test_D9_random_start_from_seed(tiny):
    """REPRODUCTION D9"""
    starts = {CovertypeStream(tiny, np.random.default_rng(s)).start for s in range(30)}
    assert len(starts) > 1 and starts <= set(range(10))

def test_D10_shift_by_step_and_wraps(tiny):
    """REPRODUCTION D10 — also Review Focus 3"""
    s = CovertypeStream(tiny, np.random.default_rng(0), drift=True)
    assert [s.label_shift(t) for t in (0, 499_999, 500_000, 1_000_000, 3_499_999, 3_500_000)] == [0, 0, 1, 2, 6, 0]
    for t in (0, 499_999, 500_000, 2_250_000):
        assert s.label(t) == (tiny.y[s.row(t)] + t // 500_000) % 7
    st = CovertypeStream(tiny, np.random.default_rng(0), drift=False)
    assert st.label_shift(2_000_000) == 0

def test_D11_heavy_ties_still_five_nonempty_bins():
    """REPRODUCTION D11"""
    col = np.r_[np.zeros(900), np.arange(1, 101)].astype(float)
    oh = equal_frequency_onehot(col, 5)
    assert (oh.sum(0) == 200).all()
    b = oh.argmax(1)
    assert all(col[b == j].max() <= col[b == j + 1].min() for j in range(4))


# --- NeuralBandit1 and EXP3 (REPRODUCTION N1–N13, E1–E3) ---
sig = lambda z: 1.0 / (1.0 + np.exp(-z))
def ref_forward(W1, w2, x): return sig(sig(x @ W1) @ w2)          # no biases (N3), sigmoid both layers (N4, N5)
def ref_loss(W1, w2, x, r): return 0.5 * (r - ref_forward(W1, w2, x)) ** 2   # N6
def bin_x(rng, d=6): x = (rng.random(d) < 0.5).astype(float); x[0] = 1; return x

def test_N1_N2_N3_one_hidden_net_per_action_no_bias():
    """REPRODUCTION N1, N2, N3"""
    bank = MLPBank(94, 7, (1, 5, 25, 50, 100), (0.1,) * 5, np.random.default_rng(0))
    for m, C in enumerate((1, 5, 25, 50, 100)):
        assert bank.n_params(m) == 94 * C + C
        for k in range(7):
            W1, w2 = bank.get_weights(m, k)
            assert W1.shape == (94, C) and w2.shape == (C,)

def test_N4_N5_forward_is_sigmoid_sigmoid():
    """REPRODUCTION N4, N5"""
    rng = np.random.default_rng(1); bank = MLPBank(6, 3, (4,), (0.1,), rng); x = bin_x(rng)
    out = bank.predict(np.zeros(3, np.int64), np.flatnonzero(x).astype(np.int32))
    assert np.allclose(out, [ref_forward(*bank.get_weights(0, k), x) for k in range(3)])

def test_N6_N11_update_is_importance_weighted_sgd():
    """REPRODUCTION N6, N11 — Δ = −(λ/P)·∇½(y−ŷ)² (Eq. (1)), checked by central differences"""
    rng = np.random.default_rng(2); bank = MLPBank(6, 3, (4,), (0.5,), rng); x = bin_x(rng)
    W1, w2 = bank.get_weights(0, 1); P, r, eps = 0.25, 1.0, 1e-6
    g1 = np.zeros_like(W1); g2 = np.zeros_like(w2)
    for idx in np.ndindex(W1.shape):
        d = np.zeros_like(W1); d[idx] = eps
        g1[idx] = (ref_loss(W1 + d, w2, x, r) - ref_loss(W1 - d, w2, x, r)) / (2 * eps)
    for i in range(len(w2)):
        d = np.zeros_like(w2); d[i] = eps
        g2[i] = (ref_loss(W1, w2 + d, x, r) - ref_loss(W1, w2 - d, x, r)) / (2 * eps)
    bank.update(1, np.flatnonzero(x).astype(np.int32), r, 1 / P)
    nW1, nw2 = bank.get_weights(0, 1)
    assert np.allclose(nW1 - W1, -(0.5 / P) * g1, atol=1e-7)
    assert np.allclose(nw2 - w2, -(0.5 / P) * g2, atol=1e-7)

def test_N7_init_uniform_half():
    """REPRODUCTION N7"""
    bank = MLPBank(94, 7, (100,), (0.1,), np.random.default_rng(3))
    w = np.concatenate([np.r_[W1.ravel(), w2] for W1, w2 in (bank.get_weights(0, k) for k in range(7))])
    assert w.min() > -0.5 and w.max() < 0.5 and abs(w.mean()) < 0.01 and abs(w.std() - 12 ** -0.5) < 0.01

def test_N8_N9_explore_probs_exact():
    """REPRODUCTION N8, N9"""
    p = explore_probs(np.array([0.2, 0.9, 0.9, 0.1, 0, 0, 0]), 0.005)
    assert p[1] == pytest.approx(0.995 + 0.005 / 7)
    assert np.allclose(np.delete(p, 1), 0.005 / 7) and p.sum() == pytest.approx(1.0)

def test_N10_default_gamma():
    """REPRODUCTION N10"""
    assert NeuralBandit1(6, 3, 4, 0.1, np.random.default_rng(0)).gamma == 0.005

def test_N11_extreme_updates_stay_finite():
    """REPRODUCTION N11 — 1/P up to K/γ=1400 with λ=1 (Review Focus 2)"""
    rng = np.random.default_rng(4); bank = MLPBank(94, 7, (100,), (1.0,), rng)
    act = rng.choice(94, 12, replace=False).astype(np.int32)
    for i in range(10_000):
        bank.update(i % 7, act, float(i % 2), 1400.0)
    out = bank.predict(np.zeros(7, np.int64), act)
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()

def test_N12_bank_update_touches_only_that_action():
    """REPRODUCTION N12 — MLPBank.update changes only the given action's network, in every model (policies choose that action per Eq. (1))"""
    rng = np.random.default_rng(5); bank = MLPBank(6, 3, (4, 2), (0.1, 1.0), rng); x = bin_x(rng)
    before = {(m, k): bank.get_weights(m, k) for m in range(2) for k in range(3)}
    bank.update(2, np.flatnonzero(x).astype(np.int32), 1.0, 2.0)
    for (m, k), (W1, w2) in before.items():
        new_W1, new_w2 = bank.get_weights(m, k)
        assert (not np.allclose(new_w2, w2)) == (k == 2)
        assert (not np.allclose(new_W1, W1)) == (k == 2)

# --- N12 — Eq. (1) predicted-arm update ---
def _n12_policies():
    return [cls(6, 3, 4, 0.5, np.random.default_rng(10)) if cls is NeuralBandit1 else cls(6, 3, np.random.default_rng(10))
            for cls in (NeuralBandit1, NeuralBandit2, NeuralBandit3)]

def _all_weights(bank):
    return [bank.get_weights(m, k) for m in range(bank.n_models) for k in range(3)]

def test_N12_no_network_update_when_exploring():
    """REPRODUCTION N12 — a played arm ≠ k̂_t updates no network; EXP3 (Eq. (3)) still updates"""
    rng = np.random.default_rng(11); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    for p in _n12_policies():
        p.select(act, x); a = (p.last_best + 1) % 3
        before = copy.deepcopy(_all_weights(p.bank))
        e3 = [e.log_weights.copy() for e in (p.exp3s if isinstance(p, NeuralBandit3) else [p.exp3])] if not isinstance(p, NeuralBandit1) else None
        p.update(act, x, a, 1.0)
        for (W1, w2), (nW1, nw2) in zip(before, _all_weights(p.bank)):
            assert np.array_equal(W1, nW1) and np.array_equal(w2, nw2)
        if isinstance(p, NeuralBandit2):
            assert not np.allclose(p.exp3.log_weights, e3[0])
        if isinstance(p, NeuralBandit3):
            assert not np.allclose(p.exp3s[a].log_weights, e3[a])

def test_N12_update_on_predicted_arm_matches_eq1():
    """REPRODUCTION N12 — playing k̂_t applies Eq. (1) with weight 1/P_t(k̂_t) to that network in every model"""
    rng = np.random.default_rng(12); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    for p in _n12_policies():
        p.select(act, x); b = p.last_best; ref = copy.deepcopy(p.bank)
        ref.update(b, act, 1.0, 1.0 / p.last_probs[b]); p.update(act, x, b, 1.0)
        for (W1, w2), (rW1, rw2) in zip(_all_weights(p.bank), _all_weights(ref)):
            assert np.array_equal(W1, rW1) and np.array_equal(w2, rw2)

def test_N12_last_best_is_argmax_of_scores():
    """REPRODUCTION N12 — with γ=0 the chosen action is k̂_t = last_best"""
    rng = np.random.default_rng(13)
    pols = [NeuralBandit1(6, 3, 4, 0.5, rng, gamma=0.0), NeuralBandit2(6, 3, rng, gamma=0.0), NeuralBandit3(6, 3, rng, gamma=0.0)]
    for p in pols:
        for _ in range(50):
            x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
            a = p.select(act, x)
            assert a == p.last_best
            p.update(act, x, a, float(a == 0))

def test_N13_lr_must_be_in_0_1():
    """REPRODUCTION N13"""
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            MLPBank(6, 3, (4,), (bad,), np.random.default_rng(0))

def test_nb1_select_update_roundtrip():
    rng = np.random.default_rng(0); pol = NeuralBandit1(6, 2, 4, 0.5, rng); got = []
    for t in range(5000):
        x = bin_x(rng); active = np.flatnonzero(x).astype(np.int32)
        a = pol.select(active, x)
        r = 1.0 if a == 0 else 0.0
        pol.update(active, x, a, r)
        got.append(r)
    assert np.mean(got[4000:]) >= 0.95

def test_E1_E3_initial_probs_uniform_and_formula():
    """REPRODUCTION E1, E3 — Eq. (2), weights init 1"""
    e = Exp3(4, 0.1, np.random.default_rng(0))
    assert np.allclose(e.log_weights, 0) and np.allclose(e.probs(), 0.25)

def test_E2_update_exact():
    """REPRODUCTION E2 — Eq. (3)"""
    e = Exp3(3, 0.1, np.random.default_rng(0)); e.update(0, 1.0)
    assert e.log_weights[0] == pytest.approx(0.1 * 1.0 / ((1 / 3) * 3)) and np.allclose(e.log_weights[1:], 0)
    w = np.exp(e.log_weights)
    assert np.allclose(e.probs(), 0.9 * w / w.sum() + 0.1 / 3)

def test_E2_log_weights_stable_over_1e6_updates():
    """REPRODUCTION E2 — log-weight form never overflows (Review Focus 2)"""
    e = Exp3(15, 0.1, np.random.default_rng(0))
    for _ in range(1_000_000):
        e.update(e.draw(), 1.0)
    p = e.probs()
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0) and p.min() >= 0.1 / 15 - 1e-12

# --- NeuralBandit2 and NeuralBandit3 (REPRODUCTION E4, E5, B2-*, B3-*) ---
def test_E4_E5_grid_and_gamma_model_defaults():
    """REPRODUCTION E4, E5"""
    assert len(MODEL_GRID) == 15 and set(MODEL_GRID) == {(h, l) for h in (1, 5, 25, 50, 100) for l in (0.01, 0.1, 1.0)}
    for cls in (NeuralBandit2, NeuralBandit3):
        p = cls(6, 3, np.random.default_rng(0))
        assert p.gamma == 0.005 and p.gamma_model == 0.1 and p.bank.n_models == 15

def test_B2_1_chosen_model_picks_action():
    """REPRODUCTION B2-1 — with γ=0 the action is the argmax of the EXP3-chosen model"""
    rng = np.random.default_rng(1); p = NeuralBandit2(6, 3, rng, gamma=0.0); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    for _ in range(50):
        a = p.select(act, x)
        assert a == int(np.argmax(p.bank.predict(np.full(3, p.last_model), act)))
        p.update(act, x, a, 1.0)

def test_B2_2_B3_5_played_net_updated_in_every_model():
    """REPRODUCTION B2-2, B3-5"""
    for cls in (NeuralBandit2, NeuralBandit3):
        rng = np.random.default_rng(2); p = cls(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
        before = [[p.bank.get_weights(m, k)[1] for k in range(3)] for m in range(15)]
        p.select(act, x); a = p.last_best; p.update(act, x, a, 1.0)   # N12: updates happen on k̂_t
        for m in range(15):
            for k in range(3):
                assert (not np.allclose(p.bank.get_weights(m, k)[1], before[m][k])) == (k == a)

def test_B2_3_importance_weight_is_actual_play_probability():
    """REPRODUCTION B2-3 — every model uses 1/P_t(k̃) of the acting model"""
    rng = np.random.default_rng(3); p = NeuralBandit2(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    p.select(act, x); a = p.last_best; ref = copy.deepcopy(p.bank)   # N12: updates happen on k̂_t
    ref.update(a, act, 1.0, 1.0 / p.last_probs[a]); p.update(act, x, a, 1.0)
    for m in range(15):
        assert np.allclose(p.bank.get_weights(m, a)[0], ref.get_weights(m, a)[0])

def test_B2_4_exp3_receives_observed_reward():
    """REPRODUCTION B2-4 — Eq. (3) with y ∈ {0,1}"""
    rng = np.random.default_rng(4); p = NeuralBandit2(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    a = p.select(act, x); m = p.last_model; P = p.exp3.probs()[m]; lw = p.exp3.log_weights.copy()
    p.update(act, x, a, 1.0)
    expected = lw.copy(); expected[m] += 0.1 * 1.0 / (P * 15)
    assert np.allclose(p.exp3.log_weights, expected)

def test_B3_1_B3_4_one_exp3_per_action():
    """REPRODUCTION B3-1, B3-4"""
    p = NeuralBandit3(6, 7, np.random.default_rng(5))
    assert len(p.exp3s) == 7 and all(e.gamma == 0.1 and len(e.log_weights) == 15 for e in p.exp3s)

def test_B3_2_B3_3_action_scored_by_its_drawn_model():
    """REPRODUCTION B3-2, B3-3"""
    rng = np.random.default_rng(6); p = NeuralBandit3(6, 3, rng, gamma=0.0); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    for _ in range(50):
        a = p.select(act, x)
        s = p.bank.predict(p.last_models, act)
        assert a == int(np.argmax(s)) and np.allclose(p.last_probs, explore_probs(s, 0.0))
        p.update(act, x, a, 0.0)

def test_B3_2_mixed_models_predict_and_update_match_reference():
    """REPRODUCTION B3-2 — predict with mixed model indices and update of a model m > 0 match the reference"""
    rng = np.random.default_rng(8); bank = MLPBank(6, 3, (4, 2, 3), (0.1, 0.5, 0.9), rng)
    x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32); models = np.array([2, 0, 1])
    out = bank.predict(models, act)
    assert np.allclose(out, [ref_forward(*bank.get_weights(int(models[k]), k), x) for k in range(3)])
    m, k, P, r, eps = 2, 1, 0.25, 1.0, 1e-6
    W1, w2 = bank.get_weights(m, k)
    g1 = np.zeros_like(W1); g2 = np.zeros_like(w2)
    for idx in np.ndindex(W1.shape):
        d = np.zeros_like(W1); d[idx] = eps
        g1[idx] = (ref_loss(W1 + d, w2, x, r) - ref_loss(W1 - d, w2, x, r)) / (2 * eps)
    for i in range(len(w2)):
        d = np.zeros_like(w2); d[i] = eps
        g2[i] = (ref_loss(W1, w2 + d, x, r) - ref_loss(W1, w2 - d, x, r)) / (2 * eps)
    bank.update(k, act, r, 1 / P)
    nW1, nw2 = bank.get_weights(m, k)
    assert np.allclose(nW1 - W1, -(0.9 / P) * g1, atol=1e-7)
    assert np.allclose(nw2 - w2, -(0.9 / P) * g2, atol=1e-7)

def test_B3_6_only_played_action_exp3_updated():
    """REPRODUCTION B3-6"""
    rng = np.random.default_rng(7); p = NeuralBandit3(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    a = p.select(act, x); before = [e.log_weights.copy() for e in p.exp3s]
    p.update(act, x, a, 1.0)
    for k, e in enumerate(p.exp3s):
        assert (not np.allclose(e.log_weights, before[k])) == (k == a)

def test_nb2_nb3_learn_toy_problem():
    for cls in (NeuralBandit2, NeuralBandit3):
        rng = np.random.default_rng(0); pol = cls(6, 2, rng); got = []
        for t in range(10000):
            x = bin_x(rng); active = np.flatnonzero(x).astype(np.int32)
            a = pol.select(active, x)
            r = 1.0 if a == 0 else 0.0
            pol.update(active, x, a, r)
            got.append(r)
        assert np.mean(got[8000:]) >= 0.9

# --- Baselines (REPRODUCTION BL1–BL6) ---
def test_BL1_BL2_baselines_registered():
    """REPRODUCTION BL1, BL2"""
    assert {"random", "banditron", "linucb", "cts"} <= set(ALGOS)

def test_N12_bank_rejects_out_of_range_inputs():
    """REPRODUCTION N12 — MLPBank input validation (no behavioural change)"""
    rng = np.random.default_rng(0); bank = MLPBank(6, 3, (4, 2), (0.1, 1.0), rng)
    act = np.array([0, 3], np.int32); ok = np.zeros(3, np.int64)
    for a in (-1, 3):
        with pytest.raises(ValueError):
            bank.update(a, act, 1.0, 1.0)
    for bad in (np.array([0, 6], np.int32), np.array([-1, 2], np.int32)):
        with pytest.raises(ValueError):
            bank.update(0, bad, 1.0, 1.0)
        with pytest.raises(ValueError):
            bank.predict(ok, bad)
    for bad_m in (np.zeros(2, np.int64), np.zeros(4, np.int64), np.array([0, 0, 2]), np.array([0, -1, 0])):
        with pytest.raises(ValueError):
            bank.predict(bad_m, act)
    assert bank.predict(ok, act).shape == (3,)

def test_BL3_registry_rejects_unknown_hparams():
    """REPRODUCTION BL3 — a mistyped hyperparameter name raises instead of being ignored"""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="gama"):
        make_policy("nb2", 4, 2, rng, gama=0.01)
    with pytest.raises(ValueError, match="alpa"):
        make_policy("linucb", 4, 2, rng, alpa=0.1)
    with pytest.raises(ValueError, match="x"):
        make_policy("random", 4, 2, rng, x=1)
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(Path("experiments/configs/reproduction.yaml").read_text())
    for name, hp in cfg["algos"].items():
        make_policy(name, 4, 2, rng, **hp)

def test_BL3_registry_requires_hparams():
    """REPRODUCTION BL3 — required hyperparameters are explicit"""
    rng = np.random.default_rng(0)
    for name in ("banditron", "linucb", "cts"):
        with pytest.raises(ValueError):
            make_policy(name, 4, 2, rng)
    assert isinstance(make_policy("random", 4, 2, rng), RandomPolicy)
    assert isinstance(make_policy("banditron", 4, 2, rng, gamma=0.005), Banditron)
    assert isinstance(make_policy("linucb", 4, 2, rng, alpha=0.1), LinUCB)
    assert isinstance(make_policy("cts", 4, 2, rng, v=0.1), ContextualTS)

def test_BL6_banditron_update_exact():
    """REPRODUCTION BL6 — Kakade et al. 2008: W += x ⊗ (1[y=ỹ]·e_ỹ/P(ỹ) − e_ŷ)"""
    b = Banditron(2, 3, 0.3, np.random.default_rng(0)); x = np.array([1.0, 0.0]); act = np.array([0], np.int32)
    a = b.select(act, x); P = b.last_probs[a]; assert b.last_best == 0
    b.update(act, x, a, 1.0)
    expected = np.zeros((3, 2)); expected[a] += x / P; expected[0] -= x
    assert np.allclose(b.W, expected)

def test_BL4_linucb_matches_closed_form():
    """REPRODUCTION BL4 — disjoint LinUCB, A_k = I + Σ x xᵀ (Sherman–Morrison exact)"""
    rng = np.random.default_rng(1); p = LinUCB(5, 3, alpha=0.7); xs = rng.random((20, 5)); rs = rng.integers(0, 2, 20)
    for x, r in zip(xs, rs): p.update(None, x, 1, float(r))
    A = np.eye(5) + xs.T @ xs; theta = np.linalg.solve(A, xs.T @ rs)
    x = rng.random(5)
    assert np.allclose(p.scores(x)[1], theta @ x + 0.7 * np.sqrt(x @ np.linalg.solve(A, x)))
    assert np.allclose(p.scores(x)[0], 0.7 * np.sqrt(x @ x))

def test_BL5_cts_score_distribution():
    """REPRODUCTION BL5 — score_k ~ N(xᵀμ̂_k, v² xᵀB_k⁻¹x)"""
    rng = np.random.default_rng(2); p = ContextualTS(4, 2, v=0.5, rng=rng); xs = rng.random((10, 4))
    for x in xs: p.update(None, x, 0, 1.0)
    x = rng.random(4); B = np.eye(4) + xs.T @ xs
    draws = np.array([p.sample_scores(x)[0] for _ in range(20_000)])
    assert np.allclose(p.mean(0), np.linalg.solve(B, xs.sum(0)))
    assert draws.mean() == pytest.approx(x @ p.mean(0), abs=0.01)
    assert draws.var() == pytest.approx(0.25 * x @ np.linalg.solve(B, x), rel=0.05)

def test_baselines_toy_problem():
    makers = {
        "random": lambda r: RandomPolicy(2, r),
        "banditron": lambda r: Banditron(6, 2, 0.05, r),
        "linucb": lambda r: LinUCB(6, 2, alpha=0.1),
        "cts": lambda r: ContextualTS(6, 2, v=0.1, rng=r),
    }
    for name, mk in makers.items():
        rng = np.random.default_rng(0); pol = mk(rng); got = []
        for t in range(2000):
            x = bin_x(rng); active = np.flatnonzero(x).astype(np.int32)
            a = pol.select(active, x)
            assert 0 <= a < 2
            r = 1.0 if a == 0 else 0.0
            pol.update(active, x, a, r)
            got.append(r)
        if name != "random":
            assert np.mean(got[1500:]) >= 0.9, name

# --- Metrics (REPRODUCTION P3, P4) ---
def test_P3_regret_vs_93pct_offline():
    """REPRODUCTION P3"""
    assert np.allclose(cumulative_regret(np.array([1, 0, 1], np.uint8)), [0.93 - 1, 1.86 - 1, 2.79 - 2])

def test_P4_last_100k_accuracy():
    """REPRODUCTION P4"""
    r = np.r_[np.zeros(50_000), np.ones(100_000)].astype(np.uint8)
    assert last_window_accuracy(r) == 1.0 and last_window_accuracy(r, 150_000) == pytest.approx(2 / 3)

def test_P4_window_longer_than_run():
    """REPRODUCTION P4 — smoke horizons (Review Focus 5)"""
    assert last_window_accuracy(np.array([1, 0, 1, 1], np.uint8)) == 0.75


def test_P1_P2_config_horizon_and_seeds():
    """REPRODUCTION P1, P2"""
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(Path("experiments/configs/reproduction.yaml").read_text())
    assert cfg["T"] == 2_250_000 and cfg["drift_period"] == 500_000 and len(cfg["seeds"]) in (10, 5)


# --- Golden regression against the stored full study ---
GOLDEN_START = 284319
GOLDEN_HASH = "79f1e790192e24b2"
GOLDEN_SUM = 915


@pytest.mark.data
def test_D2_D9_golden_seed0_nb2_prefix(covertype_data):
    """REPRODUCTION D2, D9 — golden: seed-0 stream order and NB2 behaviour match the stored full study"""
    import hashlib
    from src.simulate import make_rngs, run_policy

    env_rng, pol_rng = make_rngs(0)
    stream = make_stream("covertype", covertype_data, env_rng)
    policy = make_policy("nb2", stream.dim, stream.n_actions, pol_rng, gamma=0.005, gamma_model=0.1)
    res = run_policy(policy, stream, 2000)
    assert stream.start == GOLDEN_START
    assert hashlib.sha256(res.rewards.tobytes()).hexdigest()[:16] == GOLDEN_HASH
    assert int(res.rewards.sum()) == GOLDEN_SUM
