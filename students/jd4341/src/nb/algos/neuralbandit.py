"""NeuralBandit (Allesiardo, Féraud & Bouneffouf, 2014): NB1, NB2, and NB3."""
import numpy as np
from scipy.special import expit as sigmoid

from nb.algos.exp3 import EXP3, sample_rows
from nb.algos.policy import egreedy


class Committee:
    """M models x K arms of networks d -> C_m -> 1: sigmoid units, no biases, squared loss.

    Model m's network for arm k is W1[k][:, seg_m], w2[k][seg_m], where seg_m are model m's
    columns; packing all models' hidden units per arm lets one gather compute every network.
    """

    def __init__(self, n_arms, n_features, hidden, lr, init_scale, rng):
        self.sizes = np.asarray(hidden)
        self.lr = np.asarray(lr, dtype=float)
        self.starts = np.r_[0, np.cumsum(self.sizes)[:-1]]
        n_hidden = int(self.sizes.sum())
        self.W1 = rng.uniform(-init_scale, init_scale, (n_arms, n_features, n_hidden))
        self.w2 = rng.uniform(-init_scale, init_scale, (n_arms, n_hidden))
        self.lr_hidden = np.repeat(self.lr, self.sizes)
        self.in_range = np.zeros((n_arms, len(self.lr)), dtype=bool)

    def forward(self, x):
        """(K, M) outputs for the context whose active features are x; caches activations."""
        self.h = sigmoid(self.W1[:, x, :].sum(axis=1))
        self.out = sigmoid(np.add.reduceat(self.h * self.w2, self.starts, axis=1))
        self.in_range |= (self.out >= 0.01) & (self.out <= 0.99)
        return self.out

    def update(self, x, arm, reward, weight):
        """One backprop step of 1/2 (reward - output)^2 on every model's network for `arm`.

        Each model steps by its own learning rate times `weight` (the importance weight).
        """
        y = self.out[arm]
        d_out = np.repeat((y - reward) * y * (1 - y), self.sizes)
        h = self.h[arm]
        d_hidden = d_out * self.w2[arm] * h * (1 - h)
        step = self.lr_hidden * weight
        self.w2[arm] -= step * d_out * h
        self.W1[arm, x, :] -= step * d_hidden

    def saturation(self):
        """Per learning step: the fraction of its networks with no output in [0.01, 0.99] since the last call.

        `saturation_lr1` is the saturation metric of DEVIATIONS entry 10; the others add detail.
        """
        stats = {f"saturation_lr{lr:g}": 1.0 - self.in_range[:, self.lr == lr].mean()
                 for lr in np.unique(self.lr)}
        self.in_range[:] = False
        return stats


class NB1:
    """One model; gamma-greedy exploration; importance-weighted update of Eq. (1).

    clip=None is the paper's NB1; a number c clips the importance weight to min(1/P, c), as in `NB3-clip`.
    """

    def __init__(self, n_arms, n_features, hidden, lr, gamma, init_scale, rng, clip=None):
        self.net = Committee(n_arms, n_features, [hidden], [lr], init_scale, rng)
        self.n_arms = n_arms
        self.gamma = gamma
        self.clip = clip
        self.rng = rng

    def act(self, x):
        greedy = int(np.argmax(self.net.forward(x)[:, 0]))
        arm, self.p = egreedy(self.rng, greedy, self.n_arms, self.gamma)
        return arm

    def update(self, x, arm, reward):
        weight = 1.0 / self.p
        self.net.update(x, arm, reward, weight if self.clip is None else min(weight, self.clip))

    def block_stats(self):
        return self.net.saturation()


class NB2:
    """One EXP3 over the M models; the sampled model's gamma-greedy policy picks the arm."""

    def __init__(self, n_arms, n_features, hidden, lr, gamma, gamma_model, init_scale, rng):
        self.net = Committee(n_arms, n_features, hidden, lr, init_scale, rng)
        self.exp3 = EXP3(1, len(hidden), gamma_model)
        self.n_arms = n_arms
        self.gamma = gamma
        self.rng = rng

    def act(self, x):
        out = self.net.forward(x)
        self.p_model = self.exp3.probs()[0]
        self.model = int(sample_rows(self.p_model[None], self.rng)[0])
        arm, self.p = egreedy(self.rng, int(np.argmax(out[:, self.model])), self.n_arms, self.gamma)
        return arm

    def update(self, x, arm, reward):
        self.net.update(x, arm, reward, 1.0 / self.p)
        self.exp3.update(0, self.model, reward, self.p_model[self.model])

    def block_stats(self):
        return self.net.saturation()


class NB3:
    """One distribution over the M models per arm (`weighting`); arm k is scored by the model sampled from it.

    In the paper `weighting` is EXP3(K, M, gamma_model). clip=None is `NB3-raw`; a number c clips the
    importance weight to min(1/P, c), which is `NB3-clip` (our stabilized baseline, not from the paper).
    """

    def __init__(self, n_arms, n_features, hidden, lr, gamma, weighting, init_scale, rng, clip=None):
        self.net = Committee(n_arms, n_features, hidden, lr, init_scale, rng)
        self.weighting = weighting
        self.n_arms = n_arms
        self.gamma = gamma
        self.clip = clip
        self.rng = rng

    def act(self, x):
        out = self.net.forward(x)
        self.p_model = self.weighting.probs()
        self.models = sample_rows(self.p_model, self.rng)
        scores = out[np.arange(self.n_arms), self.models]
        arm, self.p = egreedy(self.rng, int(np.argmax(scores)), self.n_arms, self.gamma)
        return arm

    def importance_weight(self):
        return 1.0 / self.p if self.clip is None else min(1.0 / self.p, self.clip)

    def update(self, x, arm, reward):
        self.update_weighting(arm, reward)
        self.net.update(x, arm, reward, self.importance_weight())

    def update_weighting(self, arm, reward):
        """Eq. (3) for the played arm's EXP3, crediting only the model that arm sampled."""
        model = self.models[arm]
        self.weighting.update(arm, model, reward, self.p_model[arm, model])

    def block_stats(self):
        return self.net.saturation()
