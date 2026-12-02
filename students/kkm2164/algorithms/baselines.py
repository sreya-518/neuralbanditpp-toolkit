"""
baselines.py
Comparison methods from the NeuralBandit paper: Random, Banditron, LinUCB, Contextual Thompson Sampling.
Same interface as bandits.py:
    act(x)                    -> arm (int)
    update(x, arm, reward)    -> None
"""
import torch


class RandomPolicy:
    """Uniform random arm. Expected accuracy is 1/K (~14% on Forest Cover)."""

    def __init__(self, dim, n_arms, seed=0):
        self.K = n_arms
        self.g = torch.Generator().manual_seed(seed)

    def act(self, x):
        return int(torch.randint(0, self.K, (1,), generator=self.g))

    def update(self, x, arm, reward):
        pass


class Banditron:
    """Banditron (Kakade et al., 2008): multiclass perceptron trained with bandit feedback.

    Prediction y_hat = argmax_k W[k] . x. With probability gamma the played arm is uniform, otherwise y_hat.
    Update uses only what was observed: with P(k) the probability of the played arm,
        U[k, :] = 1[reward == 1] * 1[k == played] / P(played) * x   (estimate of the true-label term)
                  - 1[k == y_hat] * x
    and W += U. The paper does not give the baseline's gamma; default 0.05 is a common choice.
    """

    def __init__(self, dim, n_arms, gamma=0.05, seed=0):
        self.K, self.gamma = n_arms, gamma
        self.W = torch.zeros(n_arms, dim)
        self.g = torch.Generator().manual_seed(seed)
        self._yhat, self._probs = None, None

    def act(self, x):
        yhat = int((self.W @ x).argmax())
        probs = torch.full((self.K,), self.gamma / self.K)
        probs[yhat] += 1 - self.gamma
        self._yhat, self._probs = yhat, probs
        return int(torch.multinomial(probs, 1, generator=self.g))

    def update(self, x, arm, reward):
        if reward > 0:                       # played arm was the true class
            self.W[arm] += x / self._probs[arm]
        self.W[self._yhat] -= x


class LinUCB:
    """Disjoint LinUCB (Li et al., 2010): one ridge regression per arm and an optimistic bonus.
    score_k = theta_k . x + alpha * sqrt(x^T A_k^{-1} x),  A_k = I + sum x x^T,  b_k = sum r x.
    A_k^{-1} is maintained with Sherman-Morrison (no matrix inversion per step), in float64.
    alpha is a tuning parameter the paper does not list; default 0.5."""

    def __init__(self, dim, n_arms, alpha=0.5, seed=0):
        self.K, self.alpha = n_arms, alpha
        self.Ainv = torch.eye(dim, dtype=torch.float64).repeat(n_arms, 1, 1)   # [K, d, d]
        self.b = torch.zeros(n_arms, dim, dtype=torch.float64)                 # [K, d]

    def act(self, x):
        x = x.double()
        Ax = self.Ainv @ x                                    # [K, d]
        theta = torch.einsum("kij,kj->ki", self.Ainv, self.b)
        mean = theta @ x                                      # [K]
        bonus = self.alpha * torch.sqrt((Ax @ x).clamp_min(0))
        return int((mean + bonus).argmax())

    def update(self, x, arm, reward):
        x = x.double()
        Ainv = self.Ainv[arm]
        Ax = Ainv @ x
        self.Ainv[arm] = Ainv - torch.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[arm] += reward * x


class ContextualThompson:
    """Linear contextual Thompson sampling (Agrawal & Goyal, 2013), one model per arm (float64).
    Posterior over each arm's weights: N(theta_k, v^2 A_k^{-1}). Each round sample a weight vector per
    arm and play the argmax of sampled_theta_k . x. v is a tuning parameter the paper does not list;
    default 0.25. For speed, only the one-dimensional marginal of the sampled score is drawn:
    score_k ~ N(theta_k . x, v^2 x^T A_k^{-1} x), which has exactly the same distribution as
    sampling the full weight vector and projecting it on x."""

    def __init__(self, dim, n_arms, v=0.25, seed=0):
        self.K, self.v = n_arms, v
        self.Ainv = torch.eye(dim, dtype=torch.float64).repeat(n_arms, 1, 1)
        self.b = torch.zeros(n_arms, dim, dtype=torch.float64)
        self.g = torch.Generator().manual_seed(seed)

    def act(self, x):
        x = x.double()
        Ax = self.Ainv @ x                                    # [K, d]
        theta = torch.einsum("kij,kj->ki", self.Ainv, self.b)
        mean = theta @ x
        var = (Ax @ x).clamp_min(0)
        noise = torch.randn(self.K, generator=self.g, dtype=torch.float64)
        return int((mean + self.v * torch.sqrt(var) * noise).argmax())

    def update(self, x, arm, reward):
        x = x.double()
        Ainv = self.Ainv[arm]
        Ax = Ainv @ x
        self.Ainv[arm] = Ainv - torch.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[arm] += reward * x


BASELINES = {"random": RandomPolicy, "banditron": Banditron, "linucb": LinUCB, "cts": ContextualThompson}


if __name__ == "__main__":
    # Sanity check on the stationary Forest Cover stream:  python baselines.py [random|banditron|linucb|cts]
    import sys
    import time
    from data.data import get_dataset, Stream

    name = sys.argv[1] if len(sys.argv) > 1 else "linucb"
    X, y = get_dataset()
    stream = Stream(X, y, seed=0)
    agent = BASELINES[name](stream.dim, stream.n_arms)
    print("running", name)
    T, window, t0 = 50_000, 0.0, time.time()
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