"""Ported from the archived marginal-probability checks."""
import itertools
import numpy as np
import pytest

from ncb import committee as C
from ncb.data import BanditDataset, dense_to_csr
from ncb.runner import RunSpec, run_one

CHECKS = {}
SELECTORS = ("exp3", "exp3_per_arm")
HISTORIES = ("cum_reward", "cum_regret", "cum_explore", "member_hits", "weight_log",
             "sel_counts", "agg_sq_loss", "member_sq_loss")


def enumerate_actions(scores, probs, gamma):
    """Calculate every draw's probability directly, with the first maximum winning ties."""
    members, arms = scores.shape
    mass = np.zeros(arms)
    for draw in itertools.product(range(members), repeat=len(probs)):
        chosen = np.repeat(draw, arms) if len(draw) == 1 else draw
        winner = np.argmax(scores[chosen, np.arange(arms)])
        mass[winner] += np.prod(probs[np.arange(len(probs)), draw])
    return gamma / arms + (1 - gamma) * mass


def kernel_distribution(scores, p, gamma):
    mode = C.SEL_EXP3_JOINT if len(p) == 1 else C.SEL_EXP3_PER_ARM
    return np.array([C.marginal_action_probability(scores, p, a, gamma, mode)
                     for a in range(scores.shape[1])])


def test_hand_computed_mass():
    scores = np.array([[3., 3., 0.], [1., 2., 4.], [0., 0., 0.]])
    probs = np.array([[.2, .5, .3]])
    # Models 0 and 2 choose action 0, model 1 chooses action 2.
    nb2 = kernel_distribution(scores, probs, .15)
    np.testing.assert_allclose(nb2, [.475, .05, .475], atol=1e-15)
    # A draw with scores (1,1) goes to the first arm. Arm 1 wins only on (0,1).
    scores = np.array([[0., 0.], [1., 1.]])
    per_arm = np.array([[.25, .75], [.4, .6]])
    nb3 = kernel_distribution(scores, per_arm, .2)
    np.testing.assert_allclose(nb3, [.78, .22], atol=1e-15)
    CHECKS["hand_computed"] = {"nb2": nb2.tolist(), "nb3": nb3.tolist()}


@pytest.mark.parametrize("selector", SELECTORS)
def test_exact_probabilities(selector):
    rng = np.random.default_rng(2718)
    comparisons = 0
    max_error = 0.
    for members, arms in ((1, 3), (2, 2), (2, 4), (3, 3), (4, 3)):
        rows = 1 if selector == "exp3" else arms
        for trial in range(12):
            scores = rng.integers(0, 4, (members, arms)).astype(float)
            probs = rng.dirichlet(np.ones(members), size=rows)
            if trial == 0:
                scores.fill(1)
            if trial == 1:
                # A point mass can select a different member on each arm in NB3.
                probs[:] = np.eye(members)[rng.integers(members, size=rows)]
            if trial == 2:
                scores[:] = scores[0]
            for gamma in (0., .005, .3, 1.):
                actual = kernel_distribution(scores, probs, gamma)
                expected = enumerate_actions(scores, probs, gamma)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
                np.testing.assert_allclose(actual.sum(), 1., rtol=0, atol=2e-15)
                assert np.all(actual >= gamma / arms)
                if members == 1 or trial <= 2:
                    chosen = np.argmax(probs, axis=1)
                    models = np.repeat(chosen, arms) if rows == 1 else chosen
                    winner = np.argmax(scores[models, np.arange(arms)])
                    conditional = gamma / arms + (1 - gamma) * np.eye(arms)[winner]
                    np.testing.assert_allclose(actual, conditional, atol=2e-15)
                comparisons += len(actual)
                max_error = max(max_error, float(np.max(abs(actual - expected))))
    CHECKS["exhaustive_" + selector] = {"action_probabilities": comparisons,
                                        "max_absolute_error": max_error, "seed": 2718}


def toy_dataset():
    rng = np.random.default_rng(189)
    x = rng.integers(-1, 2, (48, 4)).astype(float)
    labels = rng.integers(3, size=len(x), dtype=np.int64)
    return BanditDataset("toy", *dense_to_csr(x), labels, x.shape[1], 3)


def softmax(weights):
    values = np.exp(weights - np.max(weights, axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def oracle(ds, spec):
    """Dense NumPy backpropagation, independent categorical sampling, full draw enumeration."""
    x = ds.dense()
    p = spec.params
    members, arms, width = len(p["lrs"]), ds.n_arms, sum(p["hidden"])
    rows = 1 if p["select"] == "exp3" else arms
    xi = np.random.RandomState(20000 + spec.seed)
    w1 = np.empty((arms, ds.n_features, width))
    w2 = np.empty((arms, width))
    for a in range(arms):
        w1[a] = xi.random_sample((ds.n_features, width)) - .5
        w2[a] = xi.random_sample(width) - .5
    rng = np.random.RandomState(30000 + spec.seed)
    start = int(np.random.default_rng(10000 + spec.seed).integers(ds.n))
    logw = np.zeros((rows, members))
    offsets = np.cumsum([0, *p["hidden"]])
    blocks = [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]
    records = {k: [] for k in HISTORIES}
    trace = []
    for t in range(spec.horizon):
        row = (start + t) % ds.n
        context = x[row]
        hidden = sigmoid(np.einsum("d,kdh->kh", context, w1))
        scores = np.array([sigmoid((hidden[:, sl] * w2[:, sl]).sum(axis=1)) for sl in blocks])
        probs = (1 - p["gamma_model"]) * softmax(logw) + p["gamma_model"] / members
        drawn = [int(np.searchsorted(np.cumsum(q), rng.rand(), side="right")) for q in probs]
        models = np.repeat(drawn, arms) if rows == 1 else drawn
        selected = scores[models, np.arange(arms)]
        winner = np.argmax(selected)
        pc = p["gamma"] / arms + (1 - p["gamma"]) * np.eye(arms)[winner]
        played = int(np.searchsorted(np.cumsum(pc), rng.rand(), side="right"))
        shift = t // spec.drift_period if spec.drift_period else 0
        true_arm = (ds.labels[row] + shift) % arms
        reward = int(true_arm == played)
        pm = enumerate_actions(scores, probs, p["gamma"])
        obs = pm[played] if p["ipw"] == "marginal" else pc[played]
        for r, model in enumerate(drawn):
            logw[r, model] += p["gamma_model"] * reward / (members * probs[r, model])
        post_probs = (1 - p["gamma_model"]) * softmax(logw) + p["gamma_model"] / members
        post = enumerate_actions(scores, post_probs, p["gamma"])[played]
        trace.append((row, played, reward, float(pm[played]), float(pc[played]), float(post)))
        records["cum_reward"].append(reward)
        records["cum_regret"].append(1 - reward)
        records["cum_explore"].append(int(played != winner))
        records["member_hits"].append(np.argmax(scores, axis=1) == true_arm)
        records["weight_log"].append(softmax(logw))
        records["sel_counts"].append(np.eye(members)[models[played]])
        records["agg_sq_loss"].append((selected[played] - reward) ** 2)
        records["member_sq_loss"].append((scores[:, played] - reward) ** 2)
        for m, sl in enumerate(blocks):
            h = hidden[played, sl]
            o = scores[m, played]
            d = (o - reward) * o * (1 - o)
            step = p["lrs"][m] / obs
            grad_hidden = d * w2[played, sl] * h * (1 - h)
            w1[played, :, sl] -= step * np.outer(context, grad_hidden)
            w2[played, sl] -= step * d * h
    cumulative = ("cum_reward", "cum_regret", "cum_explore", "agg_sq_loss", "member_sq_loss")
    return {k: np.cumsum(v, axis=0) if k in cumulative else np.array(v)
            for k, v in records.items()}, trace


@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize("ipw", ("literal", "marginal"))
def test_online_trace(selector, ipw):
    ds = toy_dataset()
    params = dict(select=selector, ipw=ipw, hidden=[2, 3, 2], lrs=[.06, .11, .07],
                  gamma=.19, gamma_model=.23, nb3_update_all=True)
    spec = RunSpec("oracle", "committee", params, horizon=ds.n, drift_period=13, seed=0, log_every=1)
    expected, trace = oracle(ds, spec)
    actual = run_one(ds, spec)
    max_error = max(float(np.max(abs(actual[k] - expected[k]))) for k in HISTORIES)
    for k in HISTORIES:
        np.testing.assert_allclose(actual[k], expected[k], atol=1e-12, rtol=0, err_msg=k)
    pre_post_gap = max(abs(pre - post) for _, _, _, pre, _, post in trace)
    conditional_gap = max(abs(pre - cond) for _, _, _, pre, cond, _ in trace)
    assert pre_post_gap > .001 and conditional_gap > .1
    # Each row occurs exactly once. Change the true class for every miss to another
    # unplayed class (subtract the stream's rotation to recover its stored label).
    relabelled = ds.labels.copy()
    misses = 0
    for t, (row, played, reward, *_) in enumerate(trace):
        if reward == 0:
            shift = t // spec.drift_period
            old = (ds.labels[row] + shift) % ds.n_arms
            new = next(a for a in range(ds.n_arms) if a not in (played, old))
            relabelled[row] = (new - shift) % ds.n_arms
            misses += 1
    changed = BanditDataset("relabelled", *ds.csr(), relabelled, ds.n_features, ds.n_arms)
    rerun = run_one(changed, spec)
    for k in HISTORIES:
        if k != "member_hits":
            np.testing.assert_array_equal(rerun[k], actual[k], err_msg=k)
    assert misses > 0 and np.any(rerun["member_hits"] != actual["member_hits"])
    CHECKS[f"trace_{selector}_{ipw}"] = dict(
        rounds=ds.n, network_seed=20000, sampling_seed=30000, context_seed=189,
        max_history_error=max_error, changed_unchosen_labels=misses,
        max_pre_vs_post_probability_gap=pre_post_gap, max_marginal_vs_conditional_gap=conditional_gap,
        final_reward=int(actual["cum_reward"][-1]),
        trace_columns=["row", "played_arm", "reward", "pre_feedback_marginal",
                       "conditional_on_draw", "marginal_if_selector_already_updated"],
        trace_first_three=trace[:3])


