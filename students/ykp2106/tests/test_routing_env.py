"""Routing replay environment (EXTENSION X9, X10, X12)."""
import numpy as np
import pytest

from src.envs import routerbench as rb
from src.envs.routerbench_data import RouterBenchData
from src.envs.routerbench_features import RoutingFeatures
from src.simulate import make_rngs

N = 100
MODELS = ("big", "small", "mid")  # dataset order is deliberately not cost order


def _data() -> RouterBenchData:
    rng = np.random.default_rng(123)
    cat = np.repeat(np.arange(4), [40, 30, 20, 10]).astype(np.int16)
    correct = (rng.random((N, 3)) < 0.5).astype(np.uint8)
    cost = rng.random((N, 3)) * np.array([10.0, 1.0, 3.0]) + 0.1  # small < mid < big
    return RouterBenchData(sample_ids=tuple(map(str, range(N))), prompts=tuple(f"p{i}" for i in range(N)),
                           category=cat, category_names=("a", "b", "c", "d"), models=MODELS,
                           correct=correct, cost=cost)


def _feats() -> RoutingFeatures:
    rng = np.random.default_rng(7)
    X = (rng.random((N, 12)) < 0.3).astype(np.uint8)
    active = np.stack([np.flatnonzero(r)[:3] if r.sum() >= 3 else np.arange(3) for r in X]).astype(np.int32)
    return RoutingFeatures(X=X, active=active, dim=12, kind="embed+cat")


def test_X10_shift_groups_greedy():
    """EXTENSION X10 — categories by size desc, greedy to the smaller group, A gets the first"""
    a, b = rb.shift_groups(_data())
    assert a == frozenset({0, 3}) and b == frozenset({1, 2})


def test_X9_iid_is_permutation_single_pass():
    """EXTENSION X9 — iid stream is a single pass over a seeded permutation; reward is correct[row, arm]"""
    d, f = _data(), _feats()
    s = rb.make_routing_stream("iid", d, f, MODELS, make_rngs(3)[0])
    assert s.arms == ("small", "mid", "big") and s.n_actions == 3 and s.dim == 12 and s.n == N
    assert sorted(s.order.tolist()) == list(range(N))
    for t in (0, 17, N - 1):
        r = int(s.order[t])
        act, x = s.context(t)
        assert np.array_equal(act, f.active[r]) and act.dtype == np.int32
        assert np.array_equal(x, f.X[r]) and x.dtype == np.float64
        for a, m in enumerate(s.arms):
            j = MODELS.index(m)
            assert s.reward(t, a) == d.correct[r, j] and s.cost(t, a) == d.cost[r, j]
        assert np.array_equal(s.correct_all(t), d.correct[r, [s.arm_idx[a] for a in range(3)]])
        assert s.correct_all(t).dtype == np.uint8 and s.cost_all(t).dtype == np.float64
    with pytest.raises(IndexError):
        s.context(N)
    with pytest.raises(IndexError):
        s.reward(N, 0)
    with pytest.raises(IndexError):
        s.cost(N, 0)
    s2 = rb.make_routing_stream("iid", d, f, MODELS, make_rngs(3)[0])
    assert np.array_equal(s.order, s2.order)
    assert s.cost_scale == pytest.approx(d.cost[:, 0].mean())


def test_X9_same_order_across_methods():
    """EXTENSION X9 — fresh env_rng from the same seed gives the same prompt order"""
    d, f = _data(), _feats()
    o1 = rb.make_routing_stream("iid", d, f, MODELS, make_rngs(5)[0]).order
    o2 = rb.make_routing_stream("iid", d, f, MODELS, make_rngs(5)[0]).order
    assert np.array_equal(o1, o2)
    assert not np.array_equal(o1, rb.make_routing_stream("iid", d, f, MODELS, make_rngs(6)[0]).order)


def test_X10_shift_halves_have_target_mix():
    """EXTENSION X10 — shift stream: 80% group A in the first half, 20% in the second; each row once"""
    d, f = _data(), _feats()
    s = rb.make_routing_stream("shift", d, f, MODELS, make_rngs(1)[0])
    in_a = np.isin(d.category[s.order], [0, 3])
    assert sorted(s.order.tolist()) == list(range(N))
    assert in_a[:50].sum() == 40 and in_a[50:].sum() == 10
    assert s.achieved_first_half_frac == pytest.approx(0.8) and s.mode == "shift"


def test_X10_shift_caps_at_group_size():
    """EXTENSION X10 — if shift_frac asks for more A rows than exist, the first half takes all of A"""
    d, f = _data(), _feats()
    s = rb.make_routing_stream("shift", d, f, MODELS, make_rngs(1)[0], shift_frac=1.0)
    assert s.achieved_first_half_frac == 1.0
    assert np.isin(d.category[s.order[:50]], [0, 3]).all()
    with pytest.raises(ValueError):
        rb.make_routing_stream("nope", d, f, MODELS, make_rngs(1)[0])


def test_X12_budget_target_interpolates():
    """EXTENSION X12 — B = c_cheap + q (c_exp - c_cheap) on normalized mean stream cost"""
    d, f = _data(), _feats()
    s = rb.make_routing_stream("iid", d, f, MODELS, make_rngs(2)[0])
    cbar = d.cost.mean(0) / d.cost.mean(0).max()
    lo, hi = cbar.min(), cbar.max()
    assert rb.budget_target(s, 0.0) == pytest.approx(lo)
    assert rb.budget_target(s, 1.0) == pytest.approx(1.0)
    assert rb.budget_target(s, 0.5) == pytest.approx((lo + hi) / 2)


@pytest.mark.routerbench
def test_routing_stream_real_data():
    from src.envs.routerbench_data import load_routerbench
    from src.envs.routerbench_features import build_features
    from src.envs.routerbench_select import CHOSEN_TRIO

    d = load_routerbench()
    f = build_features(d, "embed+cat")
    for mode in ("iid", "shift"):
        s = rb.make_routing_stream(mode, d, f, CHOSEN_TRIO, make_rngs(0)[0])
        assert s.n == len(d.prompts) and s.dim == f.dim and s.n_actions == 3
        assert s.arms == CHOSEN_TRIO
