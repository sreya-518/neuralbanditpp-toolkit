"""Disjoint LinUCB with independent ridge-regression statistics per action.

Reference: Li et al. (2010), Algorithm 1, https://arxiv.org/abs/1003.0146.
Alpha, regularization, and the deterministic tie rule are project choices.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from configs.stationary import CONFIG


@dataclass(frozen=True)
class LinUCBDecision:
    """Record the selected action, linear predictions, bonuses, and UCB scores.

    No neural scores, model selections, or sampling probabilities are required.
    UCB scores are not probabilities and need not lie in [0, 1].
    """

    action: int
    predicted_rewards: tuple[float, ...]
    confidence_bonuses: tuple[float, ...]
    scores: tuple[float, ...]


class LinUCB:
    """Select the largest linear reward estimate plus a confidence bonus.

    For action k: A_k starts at regularization*I, b_k starts at zero,
    theta_k = inverse(A_k) @ b_k, and
    UCB_k(x) = theta_k @ x + alpha*sqrt(x.T @ inverse(A_k) @ x).

    Only the executed action receives A += x*x.T and b += reward*x.
    Sherman-Morrison updates the inverse in O(d^2), without delaying feedback.
    No intercept or feature normalization is added to the shared contexts.
    """

    def __init__(self, *, config: dict | None = None, seed: int | None = None) -> None:
        self.config = deepcopy(CONFIG if config is None else config)
        data, settings = self.config["data"], self.config["linucb"]
        self.input_dim = data["context_dim"]
        self.n_actions = data["n_actions"]
        self.alpha = settings["alpha"]
        self.regularization = settings["regularization"]
        for name, value in (("context_dim", self.input_dim), ("n_actions", self.n_actions)):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.alpha, Real) or not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if not isinstance(self.regularization, Real) or not math.isfinite(self.regularization) or self.regularization <= 0:
            raise ValueError("regularization must be finite and positive")
        if settings["tie_break"] != "first":
            raise ValueError("Only the first-index tie rule is supported")
        if seed is None:
            seed = self.config["experiment"]["seeds"][0]
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        # Kept for the common runner interface; this deterministic policy uses no RNG.
        self.seed = int(seed)
        identity = np.eye(self.input_dim, dtype=np.float64)
        self._A = np.repeat((self.regularization * identity)[None, :, :], self.n_actions, axis=0)
        self._A_inv = np.repeat((identity / self.regularization)[None, :, :], self.n_actions, axis=0)
        self._b = np.zeros((self.n_actions, self.input_dim), dtype=np.float64)
        self._pending_decision: LinUCBDecision | None = None
        self._pending_context: np.ndarray | None = None

    @property
    def A(self) -> np.ndarray:
        """Return a copy of per-action regularized feature covariance matrices."""
        return self._A.copy()

    @property
    def A_inv(self) -> np.ndarray:
        """Return a copy of cached per-action inverse covariance matrices."""
        return self._A_inv.copy()

    @property
    def b(self) -> np.ndarray:
        """Return a copy of per-action reward-weighted feature sums."""
        return self._b.copy()

    def _context_array(self, context: np.ndarray) -> np.ndarray:
        """Accept exactly one finite context with the configured feature width."""
        x = np.asarray(context, dtype=np.float64)
        if x.shape != (self.input_dim,) or not np.isfinite(x).all():
            raise ValueError(f"Context must be a finite vector of shape ({self.input_dim},)")
        return x

    def select_action(self, context: np.ndarray) -> LinUCBDecision:
        """Compute all UCB scores and select their first maximum, without updating."""
        if self._pending_decision is not None:
            raise RuntimeError("Update the previous decision before selecting another action")
        x = self._context_array(context)
        projected = np.einsum("kij,j->ki", self._A_inv, x)
        means = np.einsum("ki,ki->k", self._b, projected)
        variances = np.einsum("ki,i->k", projected, x)
        # Only clip tiny negative values caused by floating-point roundoff.
        if (variances < -1e-10).any():
            raise FloatingPointError("LinUCB confidence variance is negative")
        bonuses = self.alpha * np.sqrt(np.maximum(variances, 0))
        scores = means + bonuses
        if not np.isfinite(scores).all():
            raise FloatingPointError("LinUCB scores are not finite")
        decision = LinUCBDecision(
            action=int(np.argmax(scores)),
            predicted_rewards=tuple(float(value) for value in means),
            confidence_bonuses=tuple(float(value) for value in bonuses),
            scores=tuple(float(value) for value in scores),
        )
        self._pending_context = x.copy()
        self._pending_decision = decision
        return decision

    def update(self, context: np.ndarray, decision: LinUCBDecision, reward: float) -> None:
        """Apply one observed binary reward to the executed action only.

        A zero reward still updates the feature covariance and its inverse,
        reducing uncertainty even though the reward-weighted sum stays unchanged.
        """
        if self._pending_decision is None or decision is not self._pending_decision:
            raise RuntimeError("Update requires the current decision returned by select_action")
        x = self._context_array(context)
        if not np.array_equal(x, self._pending_context):
            raise ValueError("Update context does not match the decision's context")
        if not isinstance(reward, Real) or not math.isfinite(reward) or reward not in (0, 1):
            raise ValueError("Reward must be the observed binary value 0 or 1")
        action = decision.action
        projected = self._A_inv[action] @ x
        denominator = 1 + x @ projected
        if not math.isfinite(denominator) or denominator <= 0:
            raise FloatingPointError("Invalid Sherman-Morrison denominator")
        new_inverse = self._A_inv[action] - np.outer(projected, projected) / denominator
        # Preserve symmetry when accumulating rank-one floating-point updates.
        new_inverse = (new_inverse + new_inverse.T) * .5
        new_A = self._A[action] + np.outer(x, x)
        new_b = self._b[action] + float(reward) * x
        if not all(np.isfinite(array).all() for array in (new_inverse, new_A, new_b)):
            raise FloatingPointError("LinUCB statistics are not finite")
        self._A_inv[action] = new_inverse
        self._A[action] = new_A
        self._b[action] = new_b
        self._pending_decision = None
        self._pending_context = None
