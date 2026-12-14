"""Cost-aware LinUCB / linear Thompson Sampling (EXTENSION X16, PLAN 4.3 item 5).

Same cost penalty and budget controller as the cost-aware NeuralBandit router, so the
comparison is fair: pick argmax(base score - lambda * c_hat).
"""
import numpy as np

from ..original.cts import ContextualTS
from ..original.linucb import LinUCB
from .costs import CostEstimator


class CostAwareLinear:
    uses_cost = True

    def __init__(self, kind: str, dim: int, n_arms: int, rng: np.random.Generator, controller,
                 alpha: float | None = None, v: float | None = None, budget_scale: float | None = None) -> None:
        if kind == "linucb":
            if alpha is None:
                raise ValueError("kind 'linucb' requires alpha")
            self.base = LinUCB(dim, n_arms, alpha)
        elif kind == "lints":
            if v is None:
                raise ValueError("kind 'lints' requires v")
            self.base = ContextualTS(dim, n_arms, v, rng)
        else:
            raise ValueError("kind must be 'linucb' or 'lints'")
        self.kind = kind
        self.n_arms = n_arms
        self.controller = controller
        if budget_scale is not None and not budget_scale > 0:
            raise ValueError("budget_scale must be > 0")
        self.budget_scale = budget_scale  # X6: controller sees cost / budget_scale (B's units) when set
        self.costs = CostEstimator(n_arms)
        self.last_lam = 0.0

    def select(self, active: np.ndarray, x: np.ndarray) -> int:
        base = self.base.scores(x) if self.kind == "linucb" else self.base.sample_scores(x)
        self.last_lam = float(self.controller.lam)
        return int(np.argmax(base - self.last_lam * self.costs.normalized()))  # ties -> lowest index

    def update(self, active: np.ndarray, x: np.ndarray, action: int, reward: float, cost: float) -> None:
        self.base.update(active, x, action, reward)
        self.costs.update(action, cost)
        c = self.costs.normalize(cost) if self.budget_scale is None else float(cost) / self.budget_scale
        self.controller.update(c)
