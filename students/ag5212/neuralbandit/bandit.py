"""Reproduction agents (paper, Section 3) and the shared run() loop.

Random, Banditron, LinUCB (disjoint), Contextual Thompson Sampling (CTS),
NeuralBandit1 (one sigmoid network per action, no biases, squared error),
NeuralBandit2 (EXP3 over 15 NB1 models) and NeuralBandit3 (one EXP3 per action).

the neural agents use update rule A (Eq. 1 as printed): a network trains only when
the played action is the predicted action, with step lr / P(played). Rules B and C
are in update_rules.py.

run() replays the shuffled data in a loop from a seed-dependent start row; with
drift_every set, the labels rotate (y -> (y + 1) mod K) every drift_every steps.
"""
import numpy as np

class RandomAgent:
    def __init__(self, n_actions, seed):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
    def choose(self, x):
        return self.rng.integers(self.n_actions)
    def update(self, x, action, reward):
        pass  # Random agent does not learn



class BanditronAgent:
    def __init__(self, n_actions, n_features, gamma, seed):
        self.n_actions = n_actions
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((n_actions, n_features))

    def choose(self, x):
        scores = self.W @ x
        pred = int(np.argmax(scores))

        probs = np.full(self.n_actions, self.gamma / self.n_actions)  
        probs[pred] += 1 - self.gamma

        action = int(self.rng.choice(self.n_actions, p=probs))

        self.pred = pred                       # remembered for update
        self.p_played = probs[action]
        return action

    def update(self, x, action, reward):
        if reward == 1:
            self.W[action] += x / self.p_played
        self.W[self.pred] -= x




class LinUCBAgent:
    def __init__(self, n_actions, n_features, alpha):
        self.alpha = alpha
        self.A_inv = np.stack([np.eye(n_features) for _ in range(n_actions)])  # 7 x 94 x 94
        self.b = np.zeros((n_actions, n_features))                             # 7 x 94

    def choose(self, x):
        x = x.astype(float)
        Ax = self.A_inv @ x                  # 7 x 94: row k is A_k⁻¹ x
        prediction = (self.b * Ax).sum(axis=1)   
        bonus = np.sqrt(Ax @ x) 
        return int(np.argmax(prediction + self.alpha * bonus))

    def update(self, x, action, reward):
        x = x.astype(float)
        Ax = self.A_inv[action] @ x
        self.A_inv[action] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)   # same effect as A += x xᵀ
        self.b[action] += x * reward                         



class CTSAgent:
    def __init__(self, n_actions, n_features, v, seed):
        self.v = v
        self.rng = np.random.default_rng(seed)
        self.A_inv = np.stack([np.eye(n_features) for _ in range(n_actions)])  # 7 x 94 x 94
        self.b = np.zeros((n_actions, n_features))                             # 7 x 94

    def choose(self, x):
        x = x.astype(float)
        Ax = self.A_inv @ x                  # 7 x 94: row k is A_k⁻¹ x
        prediction = (self.b * Ax).sum(axis=1)   
        bonus = np.sqrt(Ax @ x) 
        z = self.rng.standard_normal(len(bonus))
        return int(np.argmax(prediction + self.v * z * bonus))

    def update(self, x, action, reward):
        x = x.astype(float)
        Ax = self.A_inv[action] @ x
        self.A_inv[action] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)   # same effect as A += x xᵀ
        self.b[action] += x * reward     



def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


class NeuralBandit1:
    def __init__(self, n_actions, n_features, n_hidden, lr, gamma, seed):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.uniform(-0.5, 0.5, (n_actions, n_hidden, n_features))  # 7 x C x 94
        self.W2 = self.rng.uniform(-0.5, 0.5, (n_actions, n_hidden))              # 7 x C
    def forward(self, x):
        h = sigmoid(self.W1 @ x)                      # 7 x C
        out = sigmoid((self.W2 * h).sum(axis=1))      # 7
        return h, out
    def choose(self, x):
        x = x.astype(float)
        self.h, self.out = self.forward(x)
        pred = int(np.argmax(self.out))

        probs = np.full(self.n_actions, self.gamma / self.n_actions)
        probs[pred] += 1 - self.gamma
        action = int(self.rng.choice(self.n_actions, p=probs))

        self.pred = pred
        self.p_played = probs[action]
        return action
    def train(self, x, action, reward, p):
        h = sigmoid(self.W1[action] @ x)
        o = sigmoid(self.W2[action] @ h)
        d_out = (reward - o) * o * (1 - o)
        d_hid = d_out * self.W2[action] * h * (1 - h)
        step = self.lr / p
        self.W2[action] += step * d_out * h
        self.W1[action] += step * np.outer(d_hid, x)

    def update(self, x, action, reward):
        if action != self.pred:
            return
        self.train(x.astype(float), action, reward, self.p_played)
    def score(self, x, k):
        h = sigmoid(self.W1[k] @ x)
        return sigmoid(self.W2[k] @ h)





class NeuralBandit2:
    def __init__(self, n_actions, n_features, hidden_sizes, lrs, gamma, gamma_model, seed):
        self.rng = np.random.default_rng(seed)
        self.models = [
            NeuralBandit1(n_actions, n_features, C, lr, gamma, seed=int(self.rng.integers(1_000_000_000)))
            for C in hidden_sizes for lr in lrs
        ]
        self.M = len(self.models)
        self.gamma_model = gamma_model
        self.logw = np.zeros(self.M)            # log of each EXP3 weight; log(1) = 0

    def choose(self, x):
        w = np.exp(self.logw - self.logw.max()) # weights, rescaled so the largest is 1
        self.pm = (1 - self.gamma_model) * w / w.sum() + self.gamma_model / self.M   # EXP3 probabilities
        self.m = int(self.rng.choice(self.M, p=self.pm))
        return self.models[self.m].choose(x)

    def update(self, x, action, reward):
        acting = self.models[self.m]
        if action == acting.pred:   # rule A: train only when played = predicted
            xf = x.astype(float)
            for model in self.models:
                model.train(xf, action, reward, acting.p_played)
        self.logw[self.m] += self.gamma_model * reward / (self.pm[self.m] * self.M)   # log of the EXP3 multiplier




class NeuralBandit3:
    def __init__(self, n_actions, n_features, hidden_sizes, lrs, gamma, gamma_model, seed):
        self.rng = np.random.default_rng(seed)
        self.models = [
            NeuralBandit1(n_actions, n_features, C, lr, gamma, seed=int(self.rng.integers(1_000_000_000)))
            for C in hidden_sizes for lr in lrs
        ]
        self.M = len(self.models)
        self.K = n_actions
        self.gamma = gamma
        self.gamma_model = gamma_model
        self.logw = np.zeros((self.K, self.M))      # one row of EXP3 log-weights per class

    def choose(self, x):
        xf = x.astype(float)
        w = np.exp(self.logw - self.logw.max(axis=1, keepdims=True))
        self.pm = (1 - self.gamma_model) * w / w.sum(axis=1, keepdims=True) + self.gamma_model / self.M   # 7 x 15

        # each class's EXP3 picks a model, and that model scores the class
        self.m = [int(self.rng.choice(self.M, p=self.pm[k])) for k in range(self.K)]
        scores = np.array([self.models[self.m[k]].score(xf, k) for k in range(self.K)])
        pred = int(np.argmax(scores))

        probs = np.full(self.K, self.gamma / self.K)
        probs[pred] += 1 - self.gamma
        action = int(self.rng.choice(self.K, p=probs))

        self.pred = pred
        self.p_played = probs[action]
        return action

    def update(self, x, action, reward):
        if action == self.pred:   # rule A: train only when played = predicted
            xf = x.astype(float)
            for model in self.models:
                model.train(xf, action, reward, self.p_played)
        m = self.m[action]                          # the model that scored the played class
        self.logw[action, m] += self.gamma_model * reward / (self.pm[action, m] * self.M)   # EXP3 update for the played class








def run(agent, X, y, n_steps, seed, drift_every=None, n_actions=7):
    rng = np.random.default_rng(seed)
    N = len(X)
    s = rng.integers(N)
    rewards = np.zeros(n_steps)
    for step in range(n_steps):
        row = (s + step) % N
        x = X[row]
        action = agent.choose(x)
        label = y[row]
        if drift_every is not None:
            label = (label + step // drift_every) % n_actions    # classes rotate 0→1→…→6→0
        reward = label == action
        agent.update(x, action, reward)
        rewards[step] = reward
    return rewards