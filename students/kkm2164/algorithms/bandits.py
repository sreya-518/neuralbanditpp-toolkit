import itertools
import torch


def paper_model_grid():
    """5 hidden sizes x 3 learning rates = 15 models"""
    sizes, lrs = zip(*itertools.product([1, 5, 25, 50, 100], [0.01, 0.1, 1.0]))
    return list(sizes), list(lrs)


class MLPBank:
    """M models x K arms of one-hidden-layer sigmoid MLPs, stored as stacked tensors.

    Model m has hidden_sizes[m] hidden units and learning rate lrs[m]. All models are padded
    to the largest hidden size and masked, so they share one tensor. No biases, weights
    initialised Uniform(-0.5, 0.5), as in the paper (N = dim * C + C connections per network).
    Backprop is written by hand (quadratic loss, sigmoid activations): no autograd.
    """

    def __init__(self, hidden_sizes, lrs, n_arms, dim, seed=0):
        assert len(hidden_sizes) == len(lrs)
        g = torch.Generator().manual_seed(seed)
        self.M, self.K, self.d = len(hidden_sizes), n_arms, dim
        self.Cmax = max(hidden_sizes)
        self.lr = torch.tensor(lrs, dtype=torch.float32)                       # [M]
        self.mask = (torch.arange(self.Cmax)[None, :]
                     < torch.tensor(hidden_sizes)[:, None]).float()            # [M, Cmax]
        W1 = torch.rand(self.M, self.K, dim, self.Cmax, generator=g) - 0.5
        W2 = torch.rand(self.M, self.K, self.Cmax, generator=g) - 0.5
        self.W1 = W1 * self.mask[:, None, None, :]                             # [M, K, d, Cmax]
        self.W2 = W2 * self.mask[:, None, :]                                   # [M, K, Cmax]

    @torch.no_grad()
    def scores(self, x):
        """Predicted reward of every arm under every model. x: [d] -> [M, K]."""
        h = torch.sigmoid(torch.einsum("d,mkdc->mkc", x, self.W1)) * self.mask[:, None, :]
        return torch.sigmoid((h * self.W2).sum(-1))

    @torch.no_grad()
    def update(self, x, arm, reward, weight):
        """One SGD step on the network of `arm` in every model (eq. 1):
        delta = lr * input * backprop_gradient * weight, with weight = 1 / P_t(arm).
        x: [d], reward: float, weight: [M] (one importance weight per model)."""
        W1k, W2k = self.W1[:, arm], self.W2[:, arm]                            # views: [M,d,C], [M,C]
        h = torch.sigmoid(torch.einsum("d,mdc->mc", x, W1k)) * self.mask      # [M, C]
        out = torch.sigmoid((h * W2k).sum(-1))                                 # [M]
        d_out = (reward - out) * out * (1 - out)                               # [M]
        d_h = d_out[:, None] * W2k * h * (1 - h)                               # [M, C] (uses old W2)
        step = (self.lr * weight)[:, None]                                     # [M, 1]
        W2k += step * d_out[:, None] * h
        W1k += (step * d_h)[:, None, :] * x[None, :, None]


class NeuralBandit1:
    """One model, K networks, epsilon-greedy exploration (gamma) and the
    importance-weighted update that keeps the gradient unbiased (Theorem 1)."""

    def __init__(self, dim, n_arms, hidden_size=25, lr=0.1, gamma=0.005, weight_clip=10.0, seed=0):
        # weight_clip: cap on the importance weight 1/P_t(k). DEVIATION FROM THE PAPER.
        # With gamma=0.005 and K=7 an exploratory pick has 1/P ~ 1400, which makes the SGD
        # step ~1400x too large and training collapses (accuracy stays near/below random).
        # weight_clip=None gives the literal eq. (1) update.
        self.bank = MLPBank([hidden_size], [lr], n_arms, dim, seed)
        self.K, self.gamma, self.weight_clip = n_arms, gamma, weight_clip
        self.g = torch.Generator().manual_seed(seed + 1)
        self._probs = None

    def act(self, x):
        k_hat = int(self.bank.scores(x)[0].argmax())
        probs = torch.full((self.K,), self.gamma / self.K)
        probs[k_hat] += 1 - self.gamma
        self._probs = probs                      # remembered for the update
        return int(torch.multinomial(probs, 1, generator=self.g))

    def update(self, x, arm, reward):
        w = 1.0 / float(self._probs[arm])
        if self.weight_clip is not None:
            w = min(w, self.weight_clip)
        self.bank.update(x, arm, reward, torch.tensor([w]))

class EXP3:
    """Exponential-weight algorithm for adversarial bandits, over `n_models` choices.
    Holds `n_instances` independent copies (1 for NB2, K for NB3). Works on log-weights
    so millions of exponentiated updates cannot overflow."""

    def __init__(self, n_models, gamma_model=0.1, n_instances=1, seed=0):
        self.M, self.gm = n_models, gamma_model
        self.logw = torch.zeros(n_instances, n_models)
        self.g = torch.Generator().manual_seed(seed)

    def probs(self):
        """[n_instances, M]: (1 - gamma) * softmax(logw) + gamma / M  (eq. 2)."""
        return (1 - self.gm) * torch.softmax(self.logw, -1) + self.gm / self.M

    def sample(self, probs):
        """One model per instance, drawn from `probs` [n_instances, M] -> LongTensor [n_instances]."""
        return torch.multinomial(probs, 1, generator=self.g).squeeze(1)

    def update(self, instance, model, reward, p):
        """Importance-weighted update (eq. 3) of one instance; p = probability that model had."""
        self.logw[instance, model] += self.gm * (reward / p) / self.M
        self.logw[instance] -= self.logw[instance].max()          # keep numbers bounded


def _eps_greedy(scores, gamma):
    """scores [..., K] -> epsilon-greedy distribution [..., K]: (1-gamma) on argmax + gamma/K uniform."""
    K = scores.shape[-1]
    onehot = torch.nn.functional.one_hot(scores.argmax(-1), K).float()
    return (1 - gamma) * onehot + gamma / K


class NeuralBandit2:
    """M NeuralBandit1 models; ONE EXP3 picks which model acts each round.
    All models learn from every played arm.

    Importance weight for every model's update is 1 / P(k), where
    P(k) = sum_m P_model(m) * P_m(k) is the true probability the played arm was chosen under
    the whole mixture (this keeps the update unbiased). The paper does not specify which
    propensity the non-selected models use, so this is an implementation choice."""

    def __init__(self, dim, n_arms, hidden_sizes=None, lrs=None, gamma=0.005, gamma_model=0.1,
                 weight_clip=10.0, seed=0):
        if hidden_sizes is None:
            hidden_sizes, lrs = paper_model_grid()
        self.bank = MLPBank(hidden_sizes, lrs, n_arms, dim, seed)
        self.exp3 = EXP3(len(hidden_sizes), gamma_model, 1, seed + 2)
        self.K, self.gamma, self.weight_clip = n_arms, gamma, weight_clip
        self.g = torch.Generator().manual_seed(seed + 1)
        self.last_model = None

    def act(self, x):
        p_model = self.exp3.probs()                                      # [1, M]
        m = int(self.exp3.sample(p_model)[0])
        p_arm = _eps_greedy(self.bank.scores(x), self.gamma)             # [M, K]  P_m(k)
        self._p_model, self._p_mix = p_model[0], p_model[0] @ p_arm      # [M], [K]
        self.last_model = m
        return int(torch.multinomial(p_arm[m], 1, generator=self.g))

    def update(self, x, arm, reward):
        w = 1.0 / float(self._p_mix[arm])
        if self.weight_clip is not None:
            w = min(w, self.weight_clip)
        self.bank.update(x, arm, reward, torch.full((self.bank.M,), w))
        self.exp3.update(0, self.last_model, reward, float(self._p_model[self.last_model]))


class NeuralBandit3:
    """M models and ONE EXP3 PER ARM: each arm gets to choose its own best model.
    Round: each arm's EXP3 picks a model, that model scores the arm, then argmax + epsilon-greedy
    (as in NeuralBandit1). Updates: every model trains the played arm's network (weight 1/P_t(k)).

    credit="all" (default, Algorithm 3 of the paper: "update each EXP3 weight vector"): every EXP3
        is updated each round with the observed reward, crediting the model it chose for its own arm.
        A model that over-scores its arm hijacks the argmax and lowers the round's reward, so it is
        penalised. Stable across seeds.
    credit="played": only the EXP3 of the played arm is updated. An over-scoring model gets its arm
        played more often and collects more credit, so the EXP3s can lock onto bad models and some
        runs never learn. Kept for the ablation."""

    def __init__(self, dim, n_arms, hidden_sizes=None, lrs=None, gamma=0.005, gamma_model=0.1,
                 weight_clip=10.0, credit="all", seed=0):
        if hidden_sizes is None:
            hidden_sizes, lrs = paper_model_grid()
        assert credit in ("all", "played")
        self.bank = MLPBank(hidden_sizes, lrs, n_arms, dim, seed)
        self.exp3 = EXP3(len(hidden_sizes), gamma_model, n_arms, seed + 2)
        self.K, self.gamma, self.weight_clip, self.credit = n_arms, gamma, weight_clip, credit
        self.g = torch.Generator().manual_seed(seed + 1)
        self.last_models = None

    def act(self, x):
        p_model = self.exp3.probs()                                      # [K, M]
        m = self.exp3.sample(p_model)                                    # [K]: model chosen per arm
        scores = self.bank.scores(x)[m, torch.arange(self.K)]            # [K]: arm k scored by m[k]
        self._p_model, self.last_models = p_model, m
        self._probs = _eps_greedy(scores, self.gamma)
        return int(torch.multinomial(self._probs, 1, generator=self.g))

    def update(self, x, arm, reward):
        w = 1.0 / float(self._probs[arm])
        if self.weight_clip is not None:
            w = min(w, self.weight_clip)
        self.bank.update(x, arm, reward, torch.full((self.bank.M,), w))
        for k in (range(self.K) if self.credit == "all" else [arm]):
            m = int(self.last_models[k])
            self.exp3.update(k, m, reward, float(self._p_model[k, m]))


ALGOS = {"nb1": NeuralBandit1, "nb2": NeuralBandit2, "nb3": NeuralBandit3}

if __name__ == "__main__":
    # Sanity check on the stationary Forest Cover stream:  python bandits.py [nb1|nb2|nb3]
    # Random play gets ~14% reward; accuracy should climb well above that.
    import sys
    import time
    from data.data import get_dataset, Stream

    name = sys.argv[1] if len(sys.argv) > 1 else "nb1"
    X, y = get_dataset()
    stream = Stream(X, y, seed=0)
    agent = ALGOS[name](stream.dim, stream.n_arms)
    print("running", name)
    T, window, t0 = 500_000, 0.0, time.time()
    for t in range(T):
        x = stream.context(t)
        arm = agent.act(x)
        r = stream.reward(t, arm)
        agent.update(x, arm, r)
        window += r
        if (t + 1) % 10_000 == 0:
            print(f"t={t + 1:>7}  accuracy (last 10k) = {window / 10_000:.3f}  "
                  f"[{time.time() - t0:.0f}s]")
            window = 0.0