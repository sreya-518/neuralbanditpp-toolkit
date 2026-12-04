import copy
import os
import subprocess
import sys
import tempfile
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neuralbandit_policy as nb  # noqa: E402


# ── helpers ─────────────────────────────────────────────────────────────────

def run_stream(policy, contexts, labels):
    """Feed a policy a stream; reward 1 if it picks the label. Returns the 0/1 reward array."""
    out = np.empty(len(labels))
    for t, (x, y) in enumerate(zip(contexts, labels)):
        a = policy.act(x)
        r = float(a == y)
        policy.learn(r)
        out[t] = r
    return out


def linear_problem(n=15000, d=20, k=4, seed=0):
    """Sparse binary contexts; the correct arm is argmax of a hidden linear score."""
    rng = np.random.default_rng(seed)
    X = (rng.random((n, d)) < 0.3).astype(float)
    X = np.hstack([X, np.ones((n, 1))])                     # bias feature
    W = rng.normal(size=(k, d + 1))
    return X, (X @ W.T).argmax(1)


def xor_problem(n=20000, seed=0):
    """Two bits a, b; correct arm = a XOR b. No linear model can solve this."""
    rng = np.random.default_rng(seed)
    ab = rng.integers(0, 2, size=(n, 2))
    X = np.hstack([ab, np.ones((n, 1))]).astype(float)
    return X, ab[:, 0] ^ ab[:, 1]


def all_weights(policy):
    """Every weight array inside a policy, for NaN / inf checks."""
    if hasattr(policy, "committee"):
        return [a for b in policy.committee.banks for a in (b.W1, b.W2)]
    if hasattr(policy, "bank"):
        return [policy.bank.W1, policy.bank.W2]
    if hasattr(policy, "A_inv"):
        return [policy.A_inv, policy.theta]
    return [policy.W]


# ── 1. the maths of a single update ─────────────────────────────────────────

def test_backprop_matches_numerical_gradient():
    """The update must equal −λ·∂E/∂W with E = ½(y − N(x))², checked by finite differences."""
    rng = np.random.default_rng(1)
    bank = nb.MLPBank(n_models=2, n_actions=3, dim=8, hidden=4, lrs=[1.0, 1.0], rng=rng)
    x = rng.random(8)
    x[[2, 5]] = 0.0                                          # make it sparse like real contexts
    nz, action, y = np.flatnonzero(x), 1, 1.0

    def loss():
        o = bank.forward(x, nz)[:, action]
        return 0.5 * np.sum((y - o) ** 2)

    grads = []
    for W in (bank.W1, bank.W2):
        g = np.zeros_like(W)
        for idx in np.ndindex(W.shape):
            v = W[idx]
            W[idx] = v + 1e-6; lp = loss()
            W[idx] = v - 1e-6; lm = loss()
            W[idx] = v
            g[idx] = (lp - lm) / 2e-6
        grads.append(g)

    W1, W2 = bank.W1.copy(), bank.W2.copy()
    bank.forward(x, nz)
    bank.backward(action, y, 1.0)
    assert np.allclose(bank.W1 - W1, -grads[0], atol=1e-7), "hidden-layer update ≠ −gradient"
    assert np.allclose(bank.W2 - W2, -grads[1], atol=1e-7), "output-layer update ≠ −gradient"


def test_only_played_arm_is_updated():
    """Partial feedback: only the network of the played arm may change."""
    rng = np.random.default_rng(2)
    bank = nb.MLPBank(3, 5, 10, 6, [0.1, 0.1, 0.1], rng)
    x = np.ones(10)
    W1, W2 = bank.W1.copy(), bank.W2.copy()
    bank.forward(x, np.flatnonzero(x))
    bank.backward(action=2, target=1.0, iw=3.0)
    others = [0, 1, 3, 4]
    assert np.array_equal(bank.W1[:, others], W1[:, others]), "other arms' W₁ changed"
    assert np.array_equal(bank.W2[others], W2[others]), "other arms' W₂ changed"
    assert not np.array_equal(bank.W2[2], W2[2]), "played arm was not updated"


def test_theorem1_importance_weighting_is_unbiased():
    """Theorem 1: with k̃ ~ Pₜ and weight 1/Pₜ(k̃), E[Δ̃] = Δ (the full-information update).
    Checked by Monte Carlo with the uncapped weight on a tiny network."""
    rng = np.random.default_rng(3)
    K, gamma = 3, 0.3
    base = nb.MLPBank(1, K, 4, 3, [0.1], rng)
    x = np.array([1.0, 0.0, 1.0, 1.0]); nz = np.flatnonzero(x)
    y = np.array([1.0, 0.0, 1.0])                            # reward of every arm (for the check)
    P = np.full(K, gamma / K); P[0] += 1 - gamma             # arm 0 is the greedy arm

    full = np.zeros_like(base.W2)                            # full information: update every arm
    for k in range(K):
        b = copy.deepcopy(base); b.forward(x, nz); b.backward(k, y[k], 1.0)
        full += b.W2 - base.W2

    per_arm = []                                             # bandit update if arm k is drawn
    for k in range(K):
        b = copy.deepcopy(base); b.forward(x, nz); b.backward(k, y[k], 1.0 / P[k])
        per_arm.append(b.W2 - base.W2)
    draws = rng.choice(K, size=200_000, p=P)
    mc = sum(per_arm[k] * np.mean(draws == k) for k in range(K))
    assert np.allclose(mc, full, rtol=0.03, atol=1e-4), "E[Δ̃] ≠ Δ"


def test_importance_weight_cap():
    assert nb.importance_weight(0.5, 5.0) == 2.0
    assert nb.importance_weight(1e-3, 5.0) == 5.0            # capped
    assert nb.importance_weight(1e-3, 0) == 1000.0           # clip 0 = paper-literal, uncapped


# ── 2. the exploration and model-selection rules ────────────────────────────

def test_epsilon_greedy_distribution_and_propensity():
    """Pₜ(k) = (1 − γ)·1[k = k̂] + γ/K, and the returned propensity must be that number."""
    rng = np.random.default_rng(4)
    K, gamma, k_hat, n = 4, 0.2, 2, 100_000
    draws = [nb.epsilon_greedy(k_hat, K, gamma, rng) for _ in range(n)]
    freq = np.bincount([k for k, _ in draws], minlength=K) / n
    expected = np.full(K, gamma / K); expected[k_hat] += 1 - gamma
    assert np.allclose(freq, expected, atol=0.01), f"frequencies {freq} ≠ {expected}"
    for k, p in draws[:1000]:
        assert np.isclose(p, expected[k]), "returned propensity is wrong"


def test_exp3_probabilities_and_update():
    exp3 = nb.EXP3(n_inst=2, n_arms=5, gamma=0.1)
    P = exp3.probs()
    assert np.allclose(P.sum(1), 1.0) and np.allclose(P, 0.2), "fresh EXP3 should be uniform"
    exp3.update(0, 3, reward=1.0, p=P[0, 3])
    P2 = exp3.probs()
    assert P2[0, 3] > P[0, 3], "rewarded arm's probability did not rise"
    assert np.allclose(P2[1], P[1]), "the other EXP3 instance changed"
    assert np.all(P2 >= 0.1 / 5 - 1e-12), "probability fell below the γ/M floor"
    exp3.logw[0, 1] = 1e6                                    # millions of rounds of reward
    assert np.all(np.isfinite(exp3.probs())), "EXP3 weights overflowed"


def test_nb2_mixture_propensity():
    """NB2's propensity must be the probability that the whole system plays k̃."""
    pol = nb.NeuralBandit2(3, 6, nb.model_grid(), gamma=0.1, seed=5)
    x = np.ones(6)
    disagreements = 0
    for _ in range(50):
        k = pol.act(x)
        S = pol.committee.forward(x)                          # forward is deterministic
        q = pol.exp3.probs()[0]
        disagreements += len(set(S.argmax(1))) > 1            # models must disagree for this to bite
        expected = sum(q[m] * ((1 - 0.1) * (S[m].argmax() == k) + 0.1 / 3) for m in range(len(q)))
        assert np.isclose(pol._p, expected), "NB2 propensity is not the mixture probability"
        pol.learn(1.0)
    assert disagreements > 0, "models never disagreed, so the check above proved nothing"


# ── 3. the policies actually learn ──────────────────────────────────────────

def test_every_policy_learns_a_linear_problem():
    """All learners must beat random (25 %) clearly, with finite weights."""
    X, y = linear_problem()
    K, D = 4, X.shape[1]
    policies = [nb.Banditron(K, D, 0.05, seed=0), nb.LinUCB(K, D, 0.1, seed=0),
                nb.ContextualTS(K, D, 0.1, seed=0), nb.NeuralBandit1(K, D, 25, 0.1, 0.05, seed=0),
                nb.NeuralBandit2(K, D, nb.model_grid(), 0.05, 0.1, seed=0),
                nb.NeuralBandit3(K, D, nb.model_grid(), 0.05, 0.1, seed=0)]
    rand = run_stream(nb.RandomPolicy(K, seed=0), X, y)[-5000:].mean()
    for pol in policies:
        acc = run_stream(pol, X, y)[-5000:].mean()
        assert acc > 0.55, f"{pol.name} only reached {acc:.2f} (random = {rand:.2f})"
        assert all(np.all(np.isfinite(w)) for w in all_weights(pol)), f"{pol.name} has NaN/inf"


def test_neural_bandit_solves_xor_but_linear_cannot():
    """The point of the paper: an MLP per arm learns a non-linear reward, LinUCB cannot.
    The ceiling with γ = 0.05 and 2 arms is 1 − γ/2 = 0.975."""
    X, y = xor_problem()
    nb1 = run_stream(nb.NeuralBandit1(2, 3, 5, 1.0, 0.05, seed=0), X, y)[-5000:].mean()
    lin = run_stream(nb.LinUCB(2, 3, 0.1, seed=0), X, y)[-5000:].mean()
    assert nb1 > 0.95, f"NB1 reached only {nb1:.3f} on XOR"
    assert lin < 0.8, f"LinUCB reached {lin:.3f} on XOR — the XOR test is not discriminating"


def test_same_seed_same_result():
    X, y = linear_problem(n=2000)
    make = lambda: nb.NeuralBandit3(4, X.shape[1], nb.model_grid(), seed=7)
    assert np.array_equal(run_stream(make(), X, y), run_stream(make(), X, y)), "not reproducible"


# ── 4. data pipeline and simulation ─────────────────────────────────────────

def test_equal_frequency_binning():
    rng = np.random.default_rng(6)
    col = rng.normal(size=10_000)
    oh = nb.equal_frequency_onehot(col, 5)
    assert oh.shape == (10_000, 5) and np.all(oh.sum(1) == 1), "not a one-hot encoding"
    assert np.allclose(oh.mean(0), 0.2, atol=0.01), f"bins not equal-frequency: {oh.mean(0)}"
    lo = col.argmin(); hi = col.argmax()
    assert oh[lo, 0] == 1 and oh[hi, 4] == 1, "bins are not ordered low → high"
    tied = nb.equal_frequency_onehot(np.r_[np.zeros(500), rng.normal(size=500)], 5)
    assert len({tuple(r) for r in tied[:500]}) == 1, "tied values landed in different bins"


def test_concept_drift_rotates_classes():
    """With every label = 0, an 'always play 0' policy is right only in the first
    drift block of every 7 (classes rotate 0→1→…→6→0), so accuracy = 1/7."""
    n, drift, K = 700, 10, 7
    X = np.ones((n, 3), dtype=np.uint8)
    Y = np.zeros(n, dtype=int); Y[-1] = K - 1                 # so the run sees K classes
    nb._init_worker(X, Y)
    args = types.SimpleNamespace(seed=0, steps=n, drift_every=drift, log_every=100, ref_acc=0.93)

    class AlwaysZero(nb.Policy):
        def act(self, x): return 0
        def learn(self, r): pass

    original = nb.make_policy
    nb.make_policy = lambda *a, **k: AlwaysZero()
    try:
        out = nb.run_one("dummy", "nonstationary", 0, args)
    finally:
        nb.make_policy = original
    acc = out[5]
    assert abs(acc - 1 / 7) < 0.02, f"accuracy under rotation = {acc:.3f}, expected ≈ 0.143"


def test_covtype_preprocessing_on_real_data():
    path = os.environ.get("COVTYPE")
    if not path:
        print("      (skipped: set COVTYPE=path/to/covtype.data to check the real file)")
        return
    X, y = nb.load_covtype(path)
    assert X.shape == (581_012, 95), f"shape {X.shape} — expected 94 features + bias"
    assert np.all(X.sum(1) == 13), "each row should have 10 bins + 1 wilderness + 1 soil + bias = 13 ones"
    assert set(np.unique(y)) == set(range(7)), "labels should be 0..6"


def test_command_line_end_to_end():
    """Runs the real CLI on a tiny synthetic file in Covertype format; checks the outputs."""
    rng = np.random.default_rng(8)
    n = 3000
    cont = rng.normal(size=(n, 10)) * 100
    wild = np.eye(4)[rng.integers(4, size=n)]
    soil = np.eye(40)[rng.integers(40, size=n)]
    label = (cont[:, 0] > 0).astype(int) + 1 + 2 * (cont[:, 1] > 0)    # classes 1..4, rest unused
    label[:3] = [5, 6, 7]
    data = np.column_stack([cont, wild, soil, label])
    with tempfile.TemporaryDirectory() as tmp:
        csv = os.path.join(tmp, "fake_covtype.csv")
        np.savetxt(csv, data, delimiter=",", fmt="%g")
        out = os.path.join(tmp, "results")
        cmd = [sys.executable, os.path.join(HERE, "neuralbandit_policy.py"), "--data", csv,
               "--steps", "3000", "--runs", "2", "--drift-every", "1000", "--log-every", "500",
               "--algos", "random,banditron,linucb,cts,nb1,nb2,nb3", "--jobs", "2", "--out", out]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, f"CLI failed:\n{res.stderr[-2000:]}"
        for f in ("summary.csv", "regret_stationary.csv", "regret_nonstationary.csv", "figure1.png"):
            assert os.path.exists(os.path.join(out, f)), f"missing output {f}"
        rows = open(os.path.join(out, "summary.csv")).read().strip().splitlines()
        assert len(rows) == 1 + 2 * 7, "summary.csv should have one row per (setting, algorithm)"


# ── runner ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}  ({time.time() - t0:.1f}s)\n      {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} checks passed in {time.time() - t_all:.0f}s")
    sys.exit(1 if failed else 0)