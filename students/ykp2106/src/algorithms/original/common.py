"""Shared exploration helpers (NeuralBandit Alg. 1, Section 3)."""
import numpy as np

from .mlp import MLPBank


def explore_probs(scores: np.ndarray, gamma: float) -> np.ndarray:
    """P_t(k) = (1-gamma)*1[k = k_hat] + gamma/K, with k_hat = argmax (lowest index on ties)."""
    K = len(scores)
    p = np.full(K, gamma / K)
    p[int(np.argmax(scores))] += 1.0 - gamma
    return p


def sample_index(probs: np.ndarray, rng: np.random.Generator) -> int:
    """Inverse-CDF sampling from `probs` using a single rng.random() draw."""
    i = int(np.searchsorted(np.cumsum(probs), rng.random(), side="right"))
    return min(i, len(probs) - 1)


def update_predicted_arm(bank: MLPBank, active: np.ndarray, action: int, best: int,
                         reward: float, probs: np.ndarray) -> None:
    """Eq. (1) / Theorem 1: update only the predicted arm k_hat_t (REPRODUCTION N12).

    Only the played arm's reward is observed, so 1[k_hat_t = k] can be evaluated only when the
    played `action` is `best`; then that network gets weight 1/P_t(k_hat_t). Otherwise no update.
    """
    if action == best:
        bank.update(action, active, reward, 1.0 / probs[action])  # Eq. (1)
