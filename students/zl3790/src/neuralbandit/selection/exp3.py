"""EXP3 model selection using the paper's equations (2) and (3).

One instance manages one table of configuration weights. NB2 will use one
instance; NB3 will use one independent instance per action.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from configs.stationary import CONFIG


@dataclass(frozen=True)
class ModelSelection:
    """Keep the chosen configuration index and its sampling-time q(m).

    probability is a model-selection probability, not an action probability
    or a neural network's reward score.
    """

    model_index: int
    probability: float


class EXP3:
    """Maintain independent model weights and sample a configuration each round.

    Defaults come from the shared configuration. Explicit constructor arguments
    support smaller tests and independently configured committees. An algorithm
    may supply its own RNG, including independent generators for NB3 actions.
    """

    def __init__(
        self,
        n_models: int = (
            len(CONFIG["committee"]["hidden_widths"])
            * len(CONFIG["committee"]["learning_rates"])
        ),
        *,
        gamma_model: float = CONFIG["committee"]["model_exploration"],
        initial_weight: float = CONFIG["committee"]["initial_weight"],
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not isinstance(n_models, Integral) or isinstance(n_models, bool) or n_models < 1:
            raise ValueError("n_models must be a positive integer")
        if not isinstance(gamma_model, Real) or not math.isfinite(gamma_model) or not 0 <= gamma_model <= 1:
            raise ValueError("gamma_model must be finite and in [0, 1]")
        if not isinstance(initial_weight, Real) or not math.isfinite(initial_weight) or initial_weight <= 0:
            raise ValueError("initial_weight must be finite and positive")
        if rng is not None and seed is not None:
            raise ValueError("Supply either rng or seed, not both")
        if rng is not None:
            if not isinstance(rng, np.random.Generator):
                raise ValueError("rng must be a NumPy Generator")
            self._rng = rng
        else:
            if seed is None:
                seed = CONFIG["experiment"]["seeds"][0]
            if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
                raise ValueError("seed must be a nonnegative integer")
            self._rng = np.random.default_rng(int(seed))
        self.n_models = int(n_models)
        self.gamma_model = float(gamma_model)
        # Multiplicative updates become additions; avoid exponentiating raw logs.
        self._initial_log_weight = math.log(initial_weight)
        self._log_weights = np.full(self.n_models, self._initial_log_weight, dtype=np.float64)

    def reset(self) -> None:
        """Restore equal configuration weights while preserving the sampling RNG."""
        self._log_weights.fill(self._initial_log_weight)

    @property
    def log_weights(self) -> np.ndarray:
        """Return a copy for inspection without exposing mutable internal state."""
        return self._log_weights.copy()

    def probabilities(self) -> np.ndarray:
        """Return q(m) = (1-gamma_model)*w(m)/sum(w) + gamma_model/M.

        Subtracting the largest log weight preserves weight ratios and prevents
        overflow. Exploration gives each model at least gamma_model/M mass.
        """
        relative_weights = np.exp(self._log_weights - self._log_weights.max())
        exploitation = relative_weights / relative_weights.sum()
        return (1 - self.gamma_model) * exploitation + self.gamma_model / self.n_models

    def sample(self) -> ModelSelection:
        """Sample one configuration and preserve the probability used to draw it.

        Sampling does not update weights. The caller decides whether feedback
        updates this selector, allowing both NB3 reward-allocation conventions.
        """
        probabilities = self.probabilities()
        index = int(self._rng.choice(self.n_models, p=probabilities))
        return ModelSelection(index, float(probabilities[index]))

    def update(self, selection: ModelSelection, reward: float) -> None:
        """Update only the sampled model with its observed reward in [0, 1].

        log(w_m) += gamma_model * reward / (M * q_sampled(m)).
        Never recompute q(m) here: weights may have changed since sampling.
        The caller must pass this selector's selection and apply feedback once.
        No reward is inferred for unselected models or unplayed actions.
        """
        if not isinstance(selection, ModelSelection):
            raise ValueError("selection must be a ModelSelection returned by sample")
        index, probability = selection.model_index, selection.probability
        if not isinstance(index, Integral) or isinstance(index, bool) or not 0 <= index < self.n_models:
            raise ValueError("Selected model index is out of range")
        if not isinstance(probability, Real) or not math.isfinite(probability) or not 0 < probability <= 1:
            raise ValueError("Sampling-time model probability must be finite and in (0, 1]")
        if not isinstance(reward, Real) or not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("Reward must be finite and in [0, 1]")
        if self.gamma_model == 0 or reward == 0:
            return
        increment = (self.gamma_model / probability) * (float(reward) / self.n_models)
        updated = self._log_weights[index] + increment
        if not math.isfinite(updated):
            raise FloatingPointError("EXP3 log-weight update is not finite")
        self._log_weights[index] = updated
