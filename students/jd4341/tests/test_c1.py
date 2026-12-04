import numpy as np

from nb import algos
from nb.algos.ours import NB3C1, FixedShareHedge
from nb.data.covtype import N_FEATURES
from nb.env import BanditEnv, seed_rngs
from nb.run import merge, play, read_config

K, M = 7, 15
HP = merge(read_config("base"), {"nb3_clip": {"c": 3, "gamma_model": 0.3}, "c1": {"eta": 1.0, "alpha": 1e-2}})


def test_probabilities_sum_to_one():
    hedge = FixedShareHedge(K, M, eta=1.0, alpha=1e-3)
    rng = np.random.default_rng(0)
    for _ in range(500):
        hedge.update(rng.integers(K), rng.random(M))
        assert np.allclose(hedge.probs().sum(axis=1), 1.0)
        assert hedge.probs().min() >= 1e-3 / M - 1e-15


def test_alpha_zero_is_plain_hedge():
    hedge = FixedShareHedge(1, M, eta=0.5, alpha=0.0)
    losses = np.random.default_rng(0).random((50, M))
    for loss in losses:
        hedge.update(0, loss)
    w = np.exp(-0.5 * losses.sum(axis=0))
    assert np.allclose(hedge.probs()[0], w / w.sum())


def test_always_correct_model_gains_weight():
    hedge = FixedShareHedge(1, M, eta=1.0, alpha=1e-3)
    rng = np.random.default_rng(0)
    weight = [hedge.probs()[0, 3]]
    for _ in range(100):
        losses = rng.random(M)
        losses[3] = 0.0
        hedge.update(0, losses)
        weight.append(hedge.probs()[0, 3])
    assert weight[10] > weight[0] and weight[-1] > 0.9


def test_only_the_played_arm_is_rescored_with_pre_update_predictions(covtype):
    env = BanditEnv(*covtype, seed=100, T=200)
    algo = algos.make("NB3-clip+C1", HP, seed_rngs(100)[1], K, N_FEATURES)
    eta, alpha = HP["c1"]["eta"], HP["c1"]["alpha"]
    for t in range(env.T):
        x = env.context(t)
        arm = algo.act(x)
        before = algo.weighting.probs().copy()
        predictions = algo.net.out[arm].copy()
        reward = env.reward(t, arm)
        algo.update(x, arm, reward)
        after = algo.weighting.probs()
        unplayed = np.arange(K) != arm
        assert np.array_equal(after[unplayed], before[unplayed])
        expected = before[arm] * np.exp(-eta * (reward - predictions) ** 2)
        assert np.allclose(after[arm], (1 - alpha) * expected / expected.sum() + alpha / M)


def test_exp3_fs_with_alpha_zero_is_nb3_clip(covtype):
    env = BanditEnv(*covtype, seed=100, T=5_000)
    hp = merge(HP, {"exp3_fs": {"gamma_model": HP["nb3_clip"]["gamma_model"], "alpha": 0.0}})
    clip = algos.make("NB3-clip", hp, seed_rngs(100)[1], K, N_FEATURES)
    fs = algos.make("NB3-clip+EXP3-FS", hp, seed_rngs(100)[1], K, N_FEATURES)
    assert np.array_equal(play(env, clip)[0], play(env, fs)[0])
    assert np.array_equal(clip.weighting.logw, fs.weighting.logw) and np.array_equal(clip.net.W1, fs.net.W1)


def test_c1_grid_is_the_other_tuning_configurations():
    names = algos.expand(["NB3-clip+C1-grid"], HP)
    grid = HP["tuning"]["drift"]["grids"]["NB3-clip+C1"]
    assert len(names) == len(grid["eta"]) * len(grid["alpha"]) - 1
    assert algos.c1_grid_name(HP["c1"]["eta"], HP["c1"]["alpha"]) not in names
    for name in names:
        algo = algos.make(name, HP, seed_rngs(100)[1], K, N_FEATURES)
        assert isinstance(algo, NB3C1) and algo.clip == 3
        assert name == algos.c1_grid_name(algo.weighting.eta, algo.weighting.alpha)
