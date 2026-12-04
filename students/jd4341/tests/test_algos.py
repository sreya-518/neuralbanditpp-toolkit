import math

import numpy as np
import pytest

from nb import algos
from nb.algos.exp3 import EXP3
from nb.algos.linucb import DisjointRidge
from nb.algos.neuralbandit import Committee
from nb.data.covtype import N_FEATURES
from nb.env import BanditEnv, seed_rngs
from nb.run import merge, play, read_config

K, GAMMA = 7, 0.005


@pytest.fixture(scope="module")
def hp():
    """base.yaml with fixed values for the tuned hyperparameters, so tests do not depend on tuning."""
    return merge(read_config("base"), {"banditron": {"gamma": 0.01}, "linucb": {"alpha": 0.1},
                                       "cts": {"v": 0.1}, "nb3_clip": {"c": 10, "gamma_model": 0.1},
                                       "c1": {"eta": 1.0, "alpha": 1e-3},
                                       "exp3_fs": {"gamma_model": 0.1, "alpha": 1e-3}})


def test_exp3_probabilities_sum_to_one():
    exp3 = EXP3(n_instances=K, n_experts=15, gamma=0.1)
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = exp3.probs()
        assert np.allclose(p.sum(axis=1), 1.0) and p.min() >= 0.1 / 15 - 1e-15
        k, m = rng.integers(K), rng.integers(15)
        exp3.update(k, m, 1.0, p[k, m])
    exp3.logw[0, 0] = 1e6
    assert np.isfinite(exp3.probs()).all() and np.allclose(exp3.probs().sum(axis=1), 1.0)


def test_exp3_fixed_share_step():
    gamma, alpha, M = 0.3, 1e-2, 15
    exp3 = EXP3(n_instances=K, n_experts=M, gamma=gamma, alpha=alpha)
    rng = np.random.default_rng(0)
    for _ in range(300):
        k, m, r = rng.integers(K), rng.integers(M), float(rng.random() < 0.5)
        before = exp3.logw.copy()
        p = exp3.probs()
        exp3.update(k, m, r, p[k, m])
        w = np.exp(before[k] - before[k].max())
        w[m] *= np.exp(gamma * r / (p[k, m] * M))
        q = np.exp(exp3.logw[k] - exp3.logw[k].max())
        assert np.allclose(q / q.sum(), (1 - alpha) * w / w.sum() + alpha / M)
        others = np.arange(K) != k
        assert np.array_equal(exp3.logw[others], before[others])
        assert exp3.probs().min() >= (1 - gamma) * alpha / M + gamma / M - 1e-15


def test_eq1_update_matches_hand_computation():
    net = Committee(n_arms=2, n_features=3, hidden=[2], lr=[0.5], init_scale=0.5, rng=np.random.default_rng(0))
    net.W1[:] = 0.0
    net.w2[:] = 1.0
    x = np.array([0, 2])
    p = 0.25
    net.forward(x)
    net.update(x, arm=1, reward=1.0, weight=1 / p)
    # By hand: z = 0, h = 1/2, o = 2 * 1/2 = 1, y = sigmoid(1); step = lr / P_t(arm).
    y = 1 / (1 + math.exp(-1))
    d_out = (y - 1) * y * (1 - y)
    step = 0.5 / p
    assert np.allclose(net.w2[1], 1 - step * d_out * 0.5)
    assert np.allclose(net.W1[1][[0, 2]], -step * d_out * 1.0 * 0.25)
    assert np.all(net.W1[1][1] == 0) and np.all(net.W1[0] == 0) and np.all(net.w2[0] == 1)


def test_saturation_is_tracked_per_learning_step():
    net = Committee(n_arms=2, n_features=3, hidden=[2, 2], lr=[0.01, 1.0], init_scale=0.5,
                    rng=np.random.default_rng(0))
    net.w2[0, 2:] = 100.0
    for x in ([0, 1], [1, 2], [0, 2]):
        net.forward(np.array(x))
    assert net.saturation() == {"saturation_lr0.01": 0.0, "saturation_lr1": 0.5}


def test_nb3_clip_at_or_above_K_over_gamma_matches_raw(covtype, hp):
    env = BanditEnv(*covtype, seed=999, T=5_000)
    hp = merge(hp, {"nb3_clip": {"c": 2 * K / GAMMA, "gamma_model": 0.1}})
    raw = algos.make("NB3-raw", hp, seed_rngs(1)[1], K, N_FEATURES)
    clip = algos.make("NB3-clip", hp, seed_rngs(1)[1], K, N_FEATURES)
    assert np.array_equal(play(env, raw)[0], play(env, clip)[0])
    assert np.array_equal(raw.net.W1, clip.net.W1) and np.array_equal(raw.net.w2, clip.net.w2)
    assert np.array_equal(raw.weighting.logw, clip.weighting.logw)


def test_nb3_clip_below_K_over_gamma_changes_the_updates(covtype, hp):
    env = BanditEnv(*covtype, seed=999, T=5_000)
    raw = algos.make("NB3-raw", hp, seed_rngs(1)[1], K, N_FEATURES)
    clip = algos.make("NB3-clip", hp, seed_rngs(1)[1], K, N_FEATURES)
    play(env, raw)
    play(env, clip)
    assert not np.array_equal(raw.net.W1, clip.net.W1)


def test_nb1_clip_at_or_above_K_over_gamma_matches_raw(covtype, hp):
    env = BanditEnv(*covtype, seed=999, T=5_000)
    hp = merge(hp, {"nb3_clip": {"c": 2 * K / GAMMA}})
    raw = algos.make("NB1-h5-lr1", hp, seed_rngs(1)[1], K, N_FEATURES)
    clip = algos.make("NB1-clip-h5-lr1", hp, seed_rngs(1)[1], K, N_FEATURES)
    assert np.array_equal(play(env, raw)[0], play(env, clip)[0])
    assert np.array_equal(raw.net.W1, clip.net.W1) and np.array_equal(raw.net.w2, clip.net.w2)


def test_nb1_clip_uses_the_nb3_clip_c(covtype, hp):
    names = algos.expand(["NB1-clip"], hp)
    assert len(names) == 15 and names[0] == "NB1-clip-h1-lr0.01" and names[-1] == "NB1-clip-h100-lr1"
    assert algos.make(names[4], hp, seed_rngs(1)[1], K, N_FEATURES).clip == hp["nb3_clip"]["c"]
    assert algos.make("NB1-h5-lr0.1", hp, seed_rngs(1)[1], K, N_FEATURES).clip is None
    assert "clip" not in algos.hyperparameters("NB1-h5-lr0.1", hp)
    env = BanditEnv(*covtype, seed=999, T=5_000)
    raw = algos.make("NB1-h5-lr1", hp, seed_rngs(1)[1], K, N_FEATURES)
    clip = algos.make("NB1-clip-h5-lr1", hp, seed_rngs(1)[1], K, N_FEATURES)
    play(env, raw)
    play(env, clip)
    assert not np.array_equal(raw.net.W1, clip.net.W1)


def test_random_accuracy_is_one_seventh(covtype, hp):
    env = BanditEnv(*covtype, seed=999, T=50_000)
    correct = play(env, algos.make("Random", hp, seed_rngs(999)[1], K, N_FEATURES))[0]
    assert abs(correct.sum() / env.T - 1 / 7) < 0.01


def test_ridge_inverse_matches_direct_inverse():
    ridge = DisjointRidge(n_arms=2, n_features=10)
    rng = np.random.default_rng(0)
    A, b = np.eye(10), np.zeros(10)
    for _ in range(300):
        x = np.sort(rng.choice(10, 3, replace=False))
        r = float(rng.random() < 0.5)
        ridge.update(x, 1, r)
        A[np.ix_(x, x)] += 1
        b[x] += r
    assert np.allclose(ridge.A_inv[1], np.linalg.inv(A))
    assert np.allclose(ridge.theta[1], np.linalg.solve(A, b))
    assert np.array_equal(ridge.A_inv[0], np.eye(10))


class Recorder:
    """Forwards to an algorithm and records what its update receives."""

    def __init__(self, algo):
        self.algo, self.arms, self.rewards = algo, [], []

    def act(self, x):
        return self.algo.act(x)

    def update(self, x, arm, reward):
        self.arms.append(arm)
        self.rewards.append(reward)
        self.algo.update(x, arm, reward)


@pytest.mark.parametrize("name", algos.expand(algos.NAMES, read_config("base")))
def test_updates_receive_rewards_of_the_drifted_labels(covtype, hp, name):
    env = BanditEnv(*covtype, seed=100, T=10_000, drift_every=5_000)
    recorder = Recorder(algos.make(name, hp, seed_rngs(100)[1], K, N_FEATURES))
    play(env, recorder)
    arms = np.array(recorder.arms)
    assert np.array_equal(np.array(recorder.rewards), (arms == env.labels).astype(float))
