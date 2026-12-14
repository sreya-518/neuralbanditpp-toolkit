"""Budget controller, cost tracking, Oracle and single-LLM policies (EXTENSION X5-X7)."""
import numpy as np
import pytest

from src.algorithms.extension.budget_controller import BudgetController, FixedLambda
from src.algorithms.extension.costs import CostEstimator
from src.algorithms.extension.oracle import oracle_choice
from src.algorithms.extension.single_llm import AlwaysArm


def test_X5_cost_estimator_unseen_arms_are_zero():
    """EXTENSION X5 — optimistic 0 before observations; normalized by the most expensive running mean"""
    ce = CostEstimator(3)
    assert ce.normalized().tolist() == [0, 0, 0] and ce.normalize(1.0) == 0.0
    ce.update(0, 1.0); ce.update(2, 4.0); ce.update(2, 2.0)
    assert np.allclose(ce.means(), [1.0, 0.0, 3.0]) and np.allclose(ce.normalized(), [1/3, 0, 1])
    assert ce.normalize(1.5) == pytest.approx(0.5)


def test_X6_controller_dual_update_exact():
    """EXTENSION X6 — λ ← clip(λ + η(c̄ − B), 0, λ_max), c̄ running mean (PLAN 4.2)"""
    bc = BudgetController(target=0.5, eta=0.1)
    bc.update(1.0); assert bc.mean_cost == 1.0 and bc.lam == pytest.approx(0.05)
    bc.update(0.0); assert bc.mean_cost == 0.5 and bc.lam == pytest.approx(0.05)


def test_X6_controller_saturates_and_floors():
    """EXTENSION X6 — Review Focus 2"""
    hi = BudgetController(target=0.1, eta=1.0, lambda_max=2.0); lo = BudgetController(target=0.9, eta=1.0)
    for _ in range(100): hi.update(1.0); lo.update(0.0)
    assert hi.lam == 2.0 and lo.lam == 0.0
    with pytest.raises(ValueError): hi.update(float("nan"))


def test_X6_ema_variant():
    """EXTENSION X6 — EMA mean with weight 0.5 starting from 0: inputs 1, 0 give 0.5 then 0.25"""
    bc = BudgetController(target=0.5, eta=0.1, ema=0.5)
    bc.update(1.0); assert bc.mean_cost == pytest.approx(0.5)
    bc.update(0.0); assert bc.mean_cost == pytest.approx(0.25)


def test_X6_fixed_lambda_is_constant():
    """EXTENSION X6 — FixedLambda has the controller interface but never moves"""
    fl = FixedLambda(0.7)
    fl.update(1.0); fl.update(0.0)
    assert fl.lam == 0.7


def test_X7_oracle_cheapest_correct_else_cheapest():
    """EXTENSION X7 — Review Focus 3"""
    assert oracle_choice(np.array([0, 1, 1]), np.array([1.0, 5.0, 2.0])) == 2
    assert oracle_choice(np.array([0, 0, 0]), np.array([3.0, 1.0, 2.0])) == 1


def test_always_arm():
    p = AlwaysArm(3, 2)
    x = np.zeros(4); active = np.array([], dtype=int)
    assert p.select(active, x) == 2 and p.uses_cost is True
    p.update(active, x, 2, 1.0, 0.5)
    assert p.select(active, x) == 2


def test_X5_cost_estimator_rejects_bad_cost():
    """EXTENSION X5 — non-finite or negative costs are refused and leave the estimator unchanged"""
    ce = CostEstimator(2)
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            ce.update(0, bad)
    assert ce.means().tolist() == [0, 0]


def test_X6_controller_rejects_bad_args():
    """EXTENSION X6 — invalid parameters and non-finite inputs raise ValueError; FixedLambda mirrors lambda_max"""
    for kw in (dict(eta=0.0), dict(eta=-1.0), dict(lambda_max=-1.0), dict(ema=0.0), dict(ema=1.5),
               dict(target=-0.1), dict(target=float("nan")), dict(target=float("inf"))):
        args = dict(target=0.5, eta=0.1); args.update(kw)
        with pytest.raises(ValueError):
            BudgetController(**args)
    bc = BudgetController(target=0.5, eta=0.1, ema=1.0)
    with pytest.raises(ValueError):
        bc.update(float("inf"))
    with pytest.raises(ValueError):
        FixedLambda(-0.1)
    assert FixedLambda(0.7).lambda_max == 0.7
    assert FixedLambda(0.25, lambda_max=2.0).lambda_max == 2.0 and FixedLambda(0.25, lambda_max=2.0).lam == 0.25
    for bad in (0.1, float("nan"), float("inf")):  # lambda_max must be finite and >= lam
        with pytest.raises(ValueError):
            FixedLambda(0.25, lambda_max=bad)


# ---- Cost-aware NeuralBandit (EXTENSION X13-X15) ----
import copy

from src.algorithms.extension.cost_aware import CostAwareNeuralBandit
from src.algorithms.original.nb2 import NeuralBandit2


def _toy_ctx(rng, dim=8):
    x = (rng.random(dim) < 0.4).astype(float)
    return np.flatnonzero(x), x


def test_X13_zero_lambda_matches_original_nb2():
    """EXTENSION X13 — with λ = 0 and correctness EXP3 reward the router equals original NeuralBandit2"""
    dim, K = 8, 3
    orig = NeuralBandit2(dim, K, np.random.default_rng(5))
    ca = CostAwareNeuralBandit(dim, K, np.random.default_rng(5), FixedLambda(0.0), base="nb2",
                               exp3_reward="correctness")
    crng = np.random.default_rng(99)
    for _ in range(300):
        active, x = _toy_ctx(crng, dim)
        a_o = orig.select(active, x)
        a_c = ca.select(active, x)
        assert a_o == a_c
        r = float(crng.random() < (0.3 + 0.2 * a_o))
        c = float(1 + 5 * a_o)
        orig.update(active, x, a_o, r)
        ca.update(active, x, a_c, r, c)
    assert np.array_equal(orig.bank.W1, ca.bank.W1) and np.array_equal(orig.bank.W2, ca.bank.W2)


def test_X13_cost_term_shifts_choice():
    """EXTENSION X13 — scores s = p̂ − λ·ĉ: the cost term moves the argmax to the cheap arm"""
    dim, K = 4, 3
    active = np.array([0, 1])
    x = np.zeros(dim)

    def build(lam, boost):
        ca = CostAwareNeuralBandit(dim, K, np.random.default_rng(0), FixedLambda(lam), base="nb2",
                                   gamma=0.0, grid=((1, 0.1),))
        for k in range(K):
            ca.bank.set_weights(0, k, np.zeros((dim, 1)), np.array([0.8 if (k == 2 and boost) else 0.0]))
        for k, c in enumerate([1.0, 2.0, 3.0]):
            ca.costs.update(k, c)
        return ca

    assert build(1.0, False).select(active, x) == 0
    assert build(0.0, False).select(active, x) == 0
    ca = build(0.0, True)
    assert ca.select(active, x) == 2  # predictions favour arm 2 when λ = 0
    ca = build(1.0, True)
    assert ca.select(active, x) == 0 and ca.last_lam == 1.0


@pytest.mark.parametrize("lam", [0.0, 2.0])
@pytest.mark.parametrize("cost", [0.0, 1.0, 5.0])  # after one prior cost of 1: c̃ = 2c/(1+c) = 0, 1, 1.67
@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_X14_scalarized_exp3_reward_in_unit_interval(lam, cost, reward):
    """EXTENSION X14 — EXP3 reward (r − λ·min(c̃,1) + λ_max)/(1 + λ_max) is in [0, 1]; controller gets raw c̃"""
    dim = 4
    ctrl = FixedLambda(lam)
    seen = []
    ctrl.update = seen.append
    ca = CostAwareNeuralBandit(dim, 1, np.random.default_rng(1), ctrl, base="nb2", grid=((1, 0.1), (5, 0.1)))
    active = np.array([0]); x = np.zeros(dim)
    ca.costs.update(0, 1.0)
    ca.select(active, x)
    m, p, before = ca.last_model, ca.exp3.probs()[ca.last_model], ca.exp3.log_weights.copy()
    ca.update(active, x, 0, reward, cost)
    ct = 2 * cost / (1 + cost)
    r_exp = (ca.exp3.log_weights[m] - before[m]) * p * ca.exp3.n_arms / ca.exp3.gamma
    assert 0.0 <= r_exp <= 1.0 + 1e-12
    assert r_exp == pytest.approx((reward - lam * min(ct, 1.0) + lam) / (1 + lam))
    assert seen == [pytest.approx(ct)]


def test_X18_fixed_lambda_with_lambda_max_gives_same_exp3_reward_as_budget_controller():
    """EXTENSION X18 — fixed λ with lambda_max = 2 feeds EXP3 the same scalarized reward as the budget
    controller at the same λ (the fair controller on/off variant)"""
    def exp3_reward(ctrl):
        ca = CostAwareNeuralBandit(4, 1, np.random.default_rng(1), ctrl, base="nb2", grid=((1, 0.1), (5, 0.1)))
        active = np.array([0]); x = np.zeros(4)
        ca.costs.update(0, 1.0)
        ca.select(active, x)
        m, p, before = ca.last_model, ca.exp3.probs()[ca.last_model], ca.exp3.log_weights.copy()
        ca.update(active, x, 0, 1.0, 0.5)
        return (ca.exp3.log_weights[m] - before[m]) * p * ca.exp3.n_arms / ca.exp3.gamma, ca.last_lam
    r_b, lam_b = exp3_reward(BudgetController(target=0.5, eta=0.01, lambda_max=2.0, lambda0=0.25))
    r_f, lam_f = exp3_reward(FixedLambda(0.25, lambda_max=2.0))
    r_old, _ = exp3_reward(FixedLambda(0.25))
    assert lam_b == lam_f == 0.25
    assert r_f == pytest.approx(r_b)
    assert r_old != pytest.approx(r_b)  # the old fixed-λ rescale (λ_max = λ) differs


def test_X15_network_update_follows_n12():
    """EXTENSION X15 — networks learn correctness only, on rounds where the played arm is the cost-aware k̂ (N12)"""
    dim, K = 6, 3
    active = np.array([1, 3]); x = np.zeros(dim)
    ca = CostAwareNeuralBandit(dim, K, np.random.default_rng(2), FixedLambda(0.5), base="nb2", grid=((5, 0.1),))
    ca.select(active, x)
    other = (ca.last_best + 1) % K
    before = copy.deepcopy(ca.bank)
    ca.update(active, x, other, 1.0, 3.0)
    assert np.array_equal(ca.bank.W1, before.W1) and np.array_equal(ca.bank.W2, before.W2)
    ca.select(active, x)
    ref = copy.deepcopy(ca.bank)
    ref.update(ca.last_best, active, 1.0, 1.0 / ca.last_probs[ca.last_best])
    ca.update(active, x, ca.last_best, 1.0, 3.0)
    assert np.allclose(ca.bank.W1, ref.W1) and np.allclose(ca.bank.W2, ref.W2)
    assert not np.array_equal(ca.bank.W1, before.W1)


def test_X6_unreachable_budget_prefers_cheapest():
    """EXTENSION X6 — with an unreachable target λ saturates at λ_max and the router settles on the cheapest arm"""
    dim, K = 4, 3
    costs = [1.0, 10.0, 100.0]
    bc = BudgetController(target=0.001, eta=0.5)
    ca = CostAwareNeuralBandit(dim, K, np.random.default_rng(3), bc, base="nb2", grid=((5, 0.1),))
    active = np.array([0, 1]); x = np.zeros(dim)
    picks = []
    for _ in range(2000):
        a = ca.select(active, x)
        picks.append(a)
        ca.update(active, x, a, 1.0, costs[a])
    assert bc.lam == bc.lambda_max
    assert np.mean(np.array(picks[-500:]) == 0) >= 0.9


def test_ca_nb3_and_nb1_run():
    """Both other bases run; nb1 needs hidden and lr; bad options are refused"""
    dim, K = 6, 3
    active = np.array([0, 2]); x = np.zeros(dim)
    for kw in (dict(base="nb3", grid=((5, 0.1), (25, 0.1))), dict(base="nb1", hidden=5, lr=0.1)):
        ca = CostAwareNeuralBandit(dim, K, np.random.default_rng(4), BudgetController(0.5, 0.1), **kw)
        for t in range(500):
            a = ca.select(active, x)
            ca.update(active, x, a, float(t % 2), 1.0 + a)
        assert ca.uses_cost is True
    with pytest.raises(ValueError):
        CostAwareNeuralBandit(dim, K, np.random.default_rng(4), FixedLambda(0.1), base="nb1")
    with pytest.raises(ValueError):
        CostAwareNeuralBandit(dim, K, np.random.default_rng(4), FixedLambda(0.1), base="nb9")
    with pytest.raises(ValueError):
        CostAwareNeuralBandit(dim, K, np.random.default_rng(4), FixedLambda(0.1), exp3_reward="x")


# ---- Task 9C: cost-aware linear policies and the routing registry ----
from src.algorithms.extension.linear import CostAwareLinear
from src.algorithms.extension.registry import make_routing_policy
from src.algorithms.original.cts import ContextualTS
from src.algorithms.original.linucb import LinUCB


def test_X16_linear_zero_lambda_matches_original():
    """EXTENSION X16 — FixedLambda(0) cost-aware LinUCB / linear TS pick exactly what the originals pick"""
    dim, K = 8, 3
    for kind, orig in (("linucb", LinUCB(dim, K, 0.5)),
                       ("lints", ContextualTS(dim, K, 0.3, np.random.default_rng(7)))):
        kw = dict(alpha=0.5) if kind == "linucb" else dict(v=0.3)
        ca = CostAwareLinear(kind, dim, K, np.random.default_rng(7), FixedLambda(0.0), **kw)
        crng = np.random.default_rng(11)
        for _ in range(300):
            active, x = _toy_ctx(crng, dim)
            a_o, a_c = orig.select(active, x), ca.select(active, x)
            assert a_o == a_c
            r = float(crng.random() < 0.3 + 0.2 * a_o)
            orig.update(active, x, a_o, r)
            ca.update(active, x, a_c, r, float(1 + 5 * a_o))
        assert ca.uses_cost is True


def test_X16_cost_penalty_applies():
    """EXTENSION X16 — argmax(base score − λĉ): a large λ moves the pick to the cheap arm"""
    dim, K = 4, 3
    x = np.ones(dim); active = np.arange(dim)
    picks = {}
    for lam in (0.0, 5.0):
        ca = CostAwareLinear("linucb", dim, K, np.random.default_rng(0), FixedLambda(lam), alpha=0.0)
        for _ in range(50):
            for k in range(K):  # arm k: reward rises with k, cost rises with k (1, 2, 4)
                ca.base.update(active, x, k, 0.2 + 0.3 * k)
                ca.costs.update(k, float(2 ** k))
        picks[lam] = ca.select(active, x)
    assert picks[0.0] == 2 and picks[5.0] == 0


def test_X16_controller_gets_normalized_cost():
    """EXTENSION X16 — controller.update receives c̃ = cost / max running arm mean"""
    ca = CostAwareLinear("lints", 3, 2, np.random.default_rng(0), BudgetController(0.5, 0.1), v=0.1)
    x = np.zeros(3); active = np.array([], dtype=int)
    ca.select(active, x); ca.update(active, x, 0, 1.0, 2.0)
    assert ca.controller.mean_cost == pytest.approx(1.0)


def test_X16_rejects_bad_args():
    """EXTENSION X16 — kind must be known and its exploration parameter (alpha / v) given"""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError): CostAwareLinear("linucb", 3, 2, rng, FixedLambda(0.1))
    with pytest.raises(ValueError): CostAwareLinear("lints", 3, 2, rng, FixedLambda(0.1))
    with pytest.raises(ValueError): CostAwareLinear("xx", 3, 2, rng, FixedLambda(0.1), alpha=1.0)


_FIXED = dict(controller="fixed", lam=0.1)
_BUDGET = dict(controller="budget", eta=0.05)


def test_registry_builds_every_name():
    rng = np.random.default_rng(0)
    cases = {
        "random": ({}, False), "nb2": ({}, False), "nb3": ({}, False),
        "always_cheap": ({}, True), "always_mid": ({}, True), "always_exp": ({}, True),
        "ca_nb1": (dict(hidden=5, lr=0.1, gamma=0.01, **_BUDGET), True),
        "ca_nb2": (dict(gamma=0.01, gamma_model=0.1, exp3_reward="correctness", **_FIXED), True),
        "ca_nb3": (dict(lambda_max=1.0, **_BUDGET), True),
        "ca_linucb": (dict(alpha=0.5, **_BUDGET), True),
        "ca_lints": (dict(v=0.3, **_FIXED), True),
    }
    x = np.zeros(6); active = np.array([1, 3])
    for name, (hp, cost_aware) in cases.items():
        p = make_routing_policy(name, 6, 3, rng, 0.5, cost_scale=1.0, **hp)
        assert getattr(p, "uses_cost", False) is cost_aware, name
        a = p.select(active, x)
        assert 0 <= a < 3
        if cost_aware:
            p.update(active, x, a, 1.0, 2.0)
        else:
            p.update(active, x, a, 1.0)
    assert [make_routing_policy(n, 6, 3, rng, None).select(active, x)
            for n in ("always_cheap", "always_mid", "always_exp")] == [0, 1, 2]
    assert make_routing_policy("ca_linucb", 6, 3, rng, None, alpha=0.5, **_FIXED).controller.lam == 0.1
    assert make_routing_policy("ca_linucb", 6, 3, rng, 0.4, cost_scale=1.0, alpha=0.5, **_BUDGET).controller.target == 0.4


def test_registry_rejects_unknown_and_missing():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError): make_routing_policy("nope", 6, 3, rng, 0.5)
    with pytest.raises(ValueError): make_routing_policy("nb2", 6, 3, rng, 0.5, gamma=0.1)
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0, etaa=0.1, **_BUDGET)
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, None, alpha=1.0, **_BUDGET)  # no B
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0, controller="budget")  # no eta
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0, controller="fixed")  # no lam
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0, controller="zzz", lam=0.1)
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, **_BUDGET)  # no alpha
    with pytest.raises(ValueError): make_routing_policy("ca_nb1", 6, 3, rng, 0.5, **_BUDGET)  # no hidden/lr
    with pytest.raises(ValueError): make_routing_policy("always_exp", 6, 2, rng, None)  # arm 2 does not exist
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0)  # controller required
    with pytest.raises(ValueError): make_routing_policy("ca_nb2", 6, 3, rng, 0.5, eta=0.1)  # controller required
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0, lam=0.1, **_BUDGET)
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0, eta=0.1, **_FIXED)
    with pytest.raises(ValueError): make_routing_policy("ca_linucb", 6, 3, rng, 0.5, alpha=1.0, lambda_max=0.05, **_FIXED)  # < lam
    p = make_routing_policy("ca_linucb", 6, 3, rng, None, alpha=1.0, lambda_max=2.0, **_FIXED)
    assert (p.controller.lam, p.controller.lambda_max) == (0.1, 2.0)  # EXTENSION X18: fair on/off variant
    with pytest.raises(ValueError): make_routing_policy("ca_nb1", 6, 3, rng, 0.5, hidden=5, lr=0.1, exp3_reward="correctness", **_BUDGET)


def test_X6_budget_scale_controller_gets_dataset_units():
    """EXTENSION X6 — with budget_scale set, the controller receives cost / budget_scale (B's units),
    while the score's ĉ and the EXP3 reward keep the router's own running normalization"""
    x = np.zeros(3); active = np.array([0], dtype=np.int32)
    lin = CostAwareLinear("lints", 3, 2, np.random.default_rng(0), BudgetController(0.5, 0.1), v=0.1,
                          budget_scale=4.0)
    lin.select(active, x); lin.update(active, x, 0, 1.0, 2.0)
    assert lin.controller.mean_cost == pytest.approx(0.5)  # 2 / 4, not c̃ = 2 / 2 = 1
    assert np.allclose(lin.costs.normalized(), [1.0, 0.0])
    nb = CostAwareNeuralBandit(3, 2, np.random.default_rng(0), BudgetController(0.5, 0.1), base="nb2",
                               budget_scale=4.0)
    nb.select(active, x); nb.update(active, x, 0, 1.0, 2.0)
    assert nb.controller.mean_cost == pytest.approx(0.5)
    nb0 = CostAwareNeuralBandit(3, 2, np.random.default_rng(0), BudgetController(0.5, 0.1), base="nb2")
    nb0.select(active, x); nb0.update(active, x, 0, 1.0, 2.0)
    assert nb0.controller.mean_cost == pytest.approx(1.0)  # unset -> old c̃


def test_X6_registry_requires_cost_scale_for_budget():
    """EXTENSION X6 — controller 'budget' needs cost_scale (passed as budget_scale); others ignore it"""
    rng = np.random.default_rng(0)
    for name, hp in (("ca_nb2", {}), ("ca_linucb", {"alpha": 0.5})):
        with pytest.raises(ValueError):
            make_routing_policy(name, 6, 3, rng, 0.5, **hp, **_BUDGET)
        p = make_routing_policy(name, 6, 3, rng, 0.5, cost_scale=3.0, **hp, **_BUDGET)
        assert p.budget_scale == 3.0
        assert make_routing_policy(name, 6, 3, rng, None, **hp, **_FIXED).budget_scale is None
        assert make_routing_policy(name, 6, 3, rng, None, cost_scale=3.0, **hp, **_FIXED).budget_scale is None
    assert make_routing_policy("nb2", 6, 3, rng, None, cost_scale=3.0) is not None
