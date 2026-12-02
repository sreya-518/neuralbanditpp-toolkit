import numpy as np
import torch
import torch.nn as nn

from algorithm.exp3 import Exp3
from exploration.epsilon_greedy import epsilon_greedy_probabilities
from exploration.thompson_sampling import ThompsonSampling

class NeuralBandit1:
    def __init__(self, n_features, n_arms, n_hidden=25, lr=0.01, gamma=0.005, seed=None, exploration="epsilon_greedy", weight_init=None, thompson_params=None):
        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.K = n_arms
        self.gamma = gamma
        self.exploration = exploration
        self.thompson = None
        if exploration == "thompson":
            self.thompson = ThompsonSampling(
                n_features=n_features,
                n_arms=n_arms,
                gamma=gamma,
                **(thompson_params or {}),
            )
        self.nets = [
            nn.Sequential(
                nn.Linear(n_features, n_hidden),
                nn.Sigmoid(),
                nn.Linear(n_hidden, 1),
                nn.Sigmoid(),
            )
            for _ in range(n_arms)
        ]
        if weight_init == "uniform":
            for net in self.nets:
                for param in net.parameters():
                    nn.init.uniform_(param, -0.5, 0.5)
        self.opts = [torch.optim.SGD(net.parameters(), lr=lr) for net in self.nets]
        self.loss_fn = nn.MSELoss()

    def _probs(self, x):
        with torch.no_grad():
            preds = np.array([net(x).item() for net in self.nets])

        if self.thompson is None:
            probabilities = epsilon_greedy_probabilities(preds, self.gamma)
        else:
            probabilities = self.thompson.probabilities(preds, x.detach().cpu().numpy(), self.rng)
        return preds, probabilities

    def probabilities(self, context):
        """Action probability vector P_t for a context."""
        x = torch.as_tensor(context, dtype=torch.float32)
        _, p = self._probs(x)
        return p

    def select(self, context):
        x = torch.as_tensor(context, dtype=torch.float32)
        _, p = self._probs(x)
        k = self.rng.choice(self.K, p=p)
        return k, p[k]

    def update(self, context, arm, reward, prob):
        """Gradient step on arm's network only, scaled by 1 / P_t(arm)."""
        x = torch.as_tensor(context, dtype=torch.float32)
        y = torch.tensor([float(reward)])
        net, opt = self.nets[arm], self.opts[arm]
        opt.zero_grad()
        pred = net(x)
        loss = self.loss_fn(pred, y) / prob 
        loss.backward()
        opt.step()

        if self.thompson is not None:
            self.thompson.update(context, arm, reward, pred.detach().item())


def _build_models(n_features, n_arms, model_params, gamma, seed, exploration, weight_init, thompson_params=None):
    return [
        NeuralBandit1(
            n_features=n_features,
            n_arms=n_arms,
            n_hidden=n_hidden,
            lr=lr,
            gamma=gamma,
            seed=None if seed is None else seed + i,
            exploration=exploration,
            weight_init=weight_init,
            thompson_params=thompson_params,
        )
        for i, (n_hidden, lr) in enumerate(model_params)
    ]


class NeuralBandit2:
    def __init__(self, n_features, n_arms, model_params, gamma=0.005, gamma_model=0.1, seed=None, exploration = "epsilon_greedy", weight_init="uniform", thompson_params=None):
        self.K = n_arms
        self.rng = np.random.default_rng(seed)
        self.models = _build_models(n_features, n_arms, model_params, gamma, seed, exploration, weight_init, thompson_params)
        self.exp3 = Exp3(len(self.models), gamma_model)
        self._last = None

    def select(self, context):
        model_probs = self.exp3.probabilities()
        m = self.rng.choice(len(self.models), p=model_probs)
        arm, _ = self.models[m].select(context)
        self._last = (m, model_probs)
        return arm

    def update(self, context, arm, reward):
        m, model_probs = self._last

        arm_probs = np.array([model.probabilities(context)[arm] for model in self.models])
        prob = float(model_probs @ arm_probs)
        for model in self.models:
            model.update(context, arm, reward, prob)
        self.exp3.update(m, reward, model_probs[m])


class NeuralBandit3:
    def __init__(self, n_features, n_arms, model_params, gamma=0.005, gamma_model=0.1, seed=None, exploration = "epsilon_greedy", weight_init="uniform", thompson_params=None):
        self.K = n_arms
        self.gamma = gamma
        self.exploration = exploration
        self.rng = np.random.default_rng(seed)
        self.models = _build_models(n_features, n_arms, model_params, gamma, seed, exploration, weight_init, thompson_params)
        self.exp3s = [Exp3(len(self.models), gamma_model) for _ in range(n_arms)]
        self._last = None

    def _thompson_probabilities(self, context, scores, chosen):
        features = np.append(np.asarray(context, dtype=np.float64), 1.0)
        n_samples = self.models[0].thompson.n_samples
        means = np.empty(self.K)
        variances = np.empty(self.K)
        for k, (m, _) in enumerate(chosen):
            ts = self.models[m].thompson
            means[k] = ts.mean[k] @ features
            variances[k] = ts.variance[k] @ (features ** 2)

        sampled_scores = self.rng.normal(
            loc=scores + means,
            scale=np.sqrt(variances),
            size=(n_samples, self.K),
        )
        winners = np.argmax(sampled_scores, axis=1)
        votes = np.bincount(winners, minlength=self.K)
        return (1.0 - self.gamma) * votes / n_samples + self.gamma / self.K

    def select(self, context):
        x = torch.as_tensor(context, dtype=torch.float32)
        scores = np.empty(self.K)
        chosen = []
        for k in range(self.K):
            model_probs = self.exp3s[k].probabilities()
            m = self.rng.choice(len(self.models), p=model_probs)
            with torch.no_grad():
                scores[k] = self.models[m].nets[k](x).item()
            chosen.append((m, model_probs[m]))
        if self.exploration == "thompson":
            action_probs = self._thompson_probabilities(context, scores, chosen)
        else:
            k_hat = int(np.argmax(scores))
            action_probs = np.full(self.K, self.gamma / self.K)
            action_probs[k_hat] += 1.0 - self.gamma
        arm = self.rng.choice(self.K, p=action_probs)
        self._last = (chosen, action_probs)
        return arm

    def update(self, context, arm, reward):
        chosen, action_probs = self._last
        prob = action_probs[arm]
        for model in self.models:
            model.update(context, arm, reward, prob)
        m, model_prob = chosen[arm]
        self.exp3s[arm].update(m, reward, model_prob)

