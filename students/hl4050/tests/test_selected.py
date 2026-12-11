"""Selected-only SGD checks against the archived dense NumPy reference."""
import pytest
import numpy as np

KEYS = ("cum_reward", "cum_regret", "cum_explore", "member_hits", "sel_counts",
        "weight_log", "agg_sq_loss", "member_sq_loss")


def example_data():
    from ncb.data import BanditDataset, dense_to_csr

    rng = np.random.default_rng(5)
    x = rng.normal(size=(241, 4))
    labels = rng.integers(3, size=len(x))
    return BanditDataset("fixture", *dense_to_csr(x), labels, x.shape[1], 3)


def variant(mode):
    from ncb.runner import RunSpec

    gamma, ipw = {"T1": (0., "none"), "T2": (.005, "literal"), "T3": (.005, "marginal")}[mode]
    params = dict(select="exp3", selected_only=True, hidden=[1, 4, 2], lrs=[.04, .12, .3],
                  gamma=gamma, ipw=ipw, gamma_model=.1)
    # Seed 13 has nongreedy actions even at the paper's small arm-exploration rate.
    return RunSpec(mode, "committee", params, horizon=241, drift_period=51, seed=13, log_every=1)


def normalized(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def reference(ds, spec):
    """Dense reference that stores separate model blocks and only trains the chosen block."""
    p = spec.params
    num_models, arms = len(p["hidden"]), ds.n_arms
    start = np.random.default_rng(10000 + spec.seed).integers(ds.n)
    weights_rng = np.random.RandomState(20000 + spec.seed)
    rng = np.random.RandomState(30000 + spec.seed)
    edges = np.cumsum([0] + p["hidden"])
    blocks = [slice(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
    w1 = np.empty((arms, ds.n_features, edges[-1]))
    w2 = np.empty((arms, edges[-1]))
    for arm in range(arms):
        w1[arm] = weights_rng.random_sample(w1[arm].shape) - .5
        w2[arm] = weights_rng.random_sample(w2[arm].shape) - .5
    x = ds.dense()
    logw = np.zeros(num_models)
    histories = {key: [] for key in KEYS}
    actions = []
    for t in range(spec.horizon):
        row = (start+t) % ds.n
        hidden = 1 / (1 + np.exp(-np.einsum("d,kdh->kh", x[row], w1)))
        logits = np.stack([np.sum(w2[:, b] * hidden[:, b], axis=1) for b in blocks])
        score = 1 / (1 + np.exp(-logits))
        top = score.argmax(axis=1)
        model_probs = (1-p["gamma_model"]) * normalized(logw) + p["gamma_model"]/num_models
        model = rng.choice(num_models, p=model_probs)
        policy = np.full(arms, p["gamma"]/arms)
        policy[top[model]] += 1 - p["gamma"]
        arm = rng.choice(arms, p=policy)
        truth = (ds.labels[row] + t//spec.drift_period) % arms
        reward = int(arm == truth)
        actions.append((row, int(arm), reward, int(truth)))
        if p["ipw"] == "none":
            divisor = 1.
        elif p["ipw"] == "literal":
            divisor = policy[arm]
        else:
            divisor = p["gamma"]/arms + (1-p["gamma"]) * model_probs[top == arm].sum()
        logw[model] += p["gamma_model"] * reward/(num_models * model_probs[model])
        # The block slice and index of the played arm are the only trainable entries accessed.
        b = blocks[model]
        o = score[model, arm]
        h = hidden[arm, b]
        scale = p["lrs"][model] * (o-reward)*o*(1-o) / divisor
        w1[arm, :, b] -= np.outer(x[row], scale * w2[arm, b] * h*(1-h))
        w2[arm, b] -= scale * h
        losses = (score[:,arm] - reward)**2
        histories["cum_reward"].append(reward)
        histories["cum_regret"].append(1-reward)
        histories["cum_explore"].append(int(arm != top[model]))
        histories["member_hits"].append(top == truth)
        histories["sel_counts"].append(np.eye(num_models)[model])
        histories["weight_log"].append(normalized(logw)[None,:])
        histories["agg_sq_loss"].append(losses[model])
        histories["member_sq_loss"].append(losses)
    cumulative = {"cum_reward","cum_regret","cum_explore","agg_sq_loss","member_sq_loss"}
    expected = {k: np.cumsum(rows, axis=0) if k in cumulative else np.asarray(rows)
                for k,rows in histories.items()}
    expected["final_log_weights"] = logw
    return expected, actions


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_variants(seed):
    from ncb.data import BanditDataset
    from ncb.runner import run_one

    ds = example_data()
    checks = {}
    for name in ("T1", "T2", "T3"):
        spec = variant(name)
        spec.seed = seed
        expected, actions = reference(ds, spec)
        observed = run_one(ds, spec)
        for key, values in expected.items():
            np.testing.assert_allclose(observed[key], values, rtol=0., atol=2e-12, err_msg=key)
        np.testing.assert_allclose(normalized(observed["final_log_weights"]),observed["weight_log"][-1,0],atol=1e-14)
        labels = ds.labels.copy()
        altered = 0
        for t, (row, arm, reward, truth) in enumerate(actions):
            if not reward:
                alternate = next(a for a in range(ds.n_arms) if a not in (arm, truth))
                labels[row] = (alternate - t//spec.drift_period) % ds.n_arms
                altered += 1
        alt = BanditDataset("same scalar rewards", *ds.csr(), labels, ds.n_features, ds.n_arms)
        counterfactual = run_one(alt, spec)
        for key in expected:
            if key != "member_hits":
                np.testing.assert_array_equal(counterfactual[key], observed[key])
        assert altered and not np.array_equal(observed["member_hits"],counterfactual["member_hits"])
        if name == "T1":
            assert observed["cum_explore"][-1] == 0
        # Higher epsilon in a separate fixture below exercises uncommon exploratory steps.
        checks[name] = {"oracle_decisions":len(actions), "off_action_labels_altered":altered,
                        "cumulative_reward":int(observed["cum_reward"][-1]),
                        "non_greedy_plays":int(observed["cum_explore"][-1]),
                        "max_abs_oracle_difference":max(float(np.abs(observed[k]-v).max()) for k,v in expected.items())}
        if name != "T1":
            spec.params["gamma"] = .24
            stress = run_one(ds, spec)
            want, _ = reference(ds, spec)
            for key, val in want.items():
                np.testing.assert_allclose(stress[key], val, rtol=0., atol=2e-12, err_msg=key)
            assert stress["cum_explore"][-1] > 15
            checks[name]["stress_non_greedy_plays"] = int(stress["cum_explore"][-1])
    assert len(checks) == 3


def test_disjoint_gradient():
    from ncb.committee import backward_arm, forward_all

    rng = np.random.default_rng(61)
    boundaries = np.array([0, 2, 7, 10])
    indices = np.arange(4)
    values = rng.normal(size=4)
    w1, w2 = rng.uniform(-.5, .5, size=(3,4,10)), rng.uniform(-.5, .5, size=(3,10))
    before1, before2 = w1.copy(), w2.copy()
    out, hid = np.empty((3,3)), np.empty((3,10))
    forward_all(w1,w2,boundaries,indices,values,0,4,np.empty(10),hid,out)
    backward_arm(w1,w2,boundaries,indices,values,0,4,hid,out,2,1.,np.array([.1,.2,.3]),
                 np.zeros(3,dtype=np.int64),np.full(10,np.nan),1)
    mask = np.zeros((3,10), dtype=bool)
    mask[2,2:7] = True
    np.testing.assert_array_equal(w1 != before1, np.broadcast_to(mask[:,None,:], w1.shape))
    np.testing.assert_array_equal(w2 != before2, mask)
