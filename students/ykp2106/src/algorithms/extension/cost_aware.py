"""Cost-aware NeuralBandit router (EXTENSION X13-X15, PLAN 4.2).

The networks still predict "will this LLM answer correctly"; the router subtracts a cost
penalty (set by the budget controller) from those predictions before choosing.
"""
import numpy as np

from ..original.common import explore_probs, sample_index, update_predicted_arm
from ..original.exp3 import Exp3
from ..original.mlp import MLPBank
from ..original.nb2 import MODEL_GRID
from .costs import CostEstimator

_BASES = ("nb1", "nb2", "nb3")
_EXP3_REWARDS = ("scalarized", "correctness")


class CostAwareNeuralBandit:
    uses_cost = True

    def __init__(self, dim: int, n_arms: int, rng: np.random.Generator, controller, base: str = "nb2",
                 exp3_reward: str = "scalarized", gamma: float = 0.005, gamma_model: float = 0.1,
                 grid: tuple[tuple[int, float], ...] = MODEL_GRID, hidden: int | None = None,
                 lr: float | None = None, budget_scale: float | None = None) -> None:
        if base not in _BASES:
            raise ValueError(f"base must be one of {_BASES}")
        if exp3_reward not in _EXP3_REWARDS:
            raise ValueError(f"exp3_reward must be one of {_EXP3_REWARDS}")
        if base == "nb1" and (hidden is None or lr is None):
            raise ValueError("base 'nb1' requires hidden and lr")
        self.n_arms = n_arms
        self.base = base
        self.exp3_reward = exp3_reward
        self.gamma = gamma
        self.gamma_model = gamma_model
        self.rng = rng
        self.controller = controller
        if budget_scale is not None and not budget_scale > 0:
            raise ValueError("budget_scale must be > 0")
        self.budget_scale = budget_scale  # X6: controller sees cost / budget_scale (B's units) when set
        self.costs = CostEstimator(n_arms)
        # Construction order mirrors original nb1/nb2/nb3 so that lam = 0 reproduces them (X13).
        if base == "nb1":
            self.bank = MLPBank(dim, n_arms, (hidden,), (lr,), rng)
        else:
            self.bank = MLPBank(dim, n_arms, [h for h, _ in grid], [l for _, l in grid], rng)
        if base == "nb2":
            self.exp3 = Exp3(len(grid), gamma_model, rng)
        elif base == "nb3":
            self.exp3s = [Exp3(len(grid), gamma_model, rng) for _ in range(n_arms)]
        self.last_model = 0
        self.last_models = np.zeros(n_arms, dtype=np.int64)
        self.last_probs = np.full(n_arms, 1.0 / n_arms)
        self.last_best = 0
        self.last_lam = 0.0

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        if self.base == "nb2":
            self.last_model = self.exp3.draw()
            self.last_models = np.full(self.n_arms, self.last_model, dtype=np.int64)
        elif self.base == "nb3":
            for k, e in enumerate(self.exp3s):
                self.last_models[k] = e.draw()
        p_hat = self.bank.predict(self.last_models, active)
        self.last_lam = float(self.controller.lam)
        scores = p_hat - self.last_lam * self.costs.normalized()  # X13: s = p̂ − λĉ
        self.last_best = int(np.argmax(scores))
        self.last_probs = explore_probs(scores, self.gamma)
        return sample_index(self.last_probs, self.rng)

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float, cost: float) -> None:
        # X15: networks learn correctness only (N12 with k̂ = argmax of the cost-aware score).
        update_predicted_arm(self.bank, active, action, self.last_best, reward, self.last_probs)
        self.costs.update(action, cost)
        c_tilde = self.costs.normalize(cost)
        if self.exp3_reward == "scalarized":  # X14: rescaled and c̃ clipped at 1 so r is in [0, 1]; controller gets unclipped cost (X6)
            lmax = float(self.controller.lambda_max)
            r = (reward - self.last_lam * min(c_tilde, 1.0) + lmax) / (1.0 + lmax)
        else:
            r = reward
        if self.base == "nb2":
            self.exp3.update(self.last_model, r)
        elif self.base == "nb3":
            self.exp3s[action].update(int(self.last_models[action]), r)
        self.controller.update(c_tilde if self.budget_scale is None else float(cost) / self.budget_scale)
