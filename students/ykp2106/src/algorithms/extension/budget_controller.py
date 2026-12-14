"""Dual-ascent budget controller (EXTENSION X6, PLAN 4.2)."""
import math

import numpy as np


class BudgetController:
    """lam <- clip(lam + eta * (mean_cost - target), 0, lambda_max).

    ``mean_cost`` is the running mean of the normalized cost, or an EMA with weight ``ema``
    (starting from 0) when ``ema`` is given.
    """

    def __init__(self, target: float, eta: float, lambda_max: float = 2.0, lambda0: float = 0.0,
                 ema: float | None = None) -> None:
        if not math.isfinite(target) or target < 0:
            raise ValueError("target must be finite and >= 0")
        if not eta > 0:
            raise ValueError("eta must be > 0")
        if lambda_max < 0:
            raise ValueError("lambda_max must be >= 0")
        if ema is not None and not 0 < ema <= 1:
            raise ValueError("ema must be in (0, 1]")
        self.target = target
        self.eta = eta
        self.lambda_max = lambda_max
        self.ema = ema
        self.lam = float(np.clip(lambda0, 0.0, lambda_max))
        self.mean_cost = 0.0
        self.n = 0

    def update(self, c_norm: float) -> None:
        if not math.isfinite(c_norm):
            raise ValueError("c_norm must be finite")
        self.n += 1
        if self.ema is None:
            self.mean_cost += (c_norm - self.mean_cost) / self.n
        else:
            self.mean_cost += self.ema * (c_norm - self.mean_cost)
        self.lam = float(np.clip(self.lam + self.eta * (self.mean_cost - self.target), 0.0, self.lambda_max))


class FixedLambda:
    """Constant cost penalty with the controller interface (no budget feedback).

    ``lambda_max`` only sets the EXP3 reward rescale (X14); it defaults to ``lam``. Passing the budget
    controller's value (2.0) gives the same EXP3 learning speed in a controller on/off comparison (X18).
    """

    def __init__(self, lam: float, lambda_max: float | None = None) -> None:
        if not math.isfinite(lam) or lam < 0:
            raise ValueError("lam must be finite and >= 0")
        if lambda_max is not None and (not math.isfinite(lambda_max) or lambda_max < lam):
            raise ValueError("lambda_max must be finite and >= lam")
        self.lam = lam
        self.lambda_max = lam if lambda_max is None else float(lambda_max)
        self.mean_cost = 0.0

    def update(self, c_norm: float) -> None:
        pass
