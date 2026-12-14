"""Routing metrics over per-step arrays (PLAN 4.4, EXTENSION X18, X19)."""
import numpy as np

LAM_CAP_TOL = 1e-9


def accuracy(correct: np.ndarray) -> float:
    """Fraction of prompts answered correctly."""
    return float(np.mean(np.asarray(correct, dtype=np.float64)))


def mean_cost(cost_norm: np.ndarray) -> float:
    """Mean normalized cost per prompt."""
    return float(np.mean(np.asarray(cost_norm, dtype=np.float64)))


def budget_spent_pct(cost_norm: np.ndarray, budget: float) -> float:
    """Mean normalized cost as a percentage of the per-query budget B: 100 * mean / B."""
    return 100.0 * mean_cost(cost_norm) / float(budget)


def rolling_accuracy(correct: np.ndarray, window: int = 1000) -> np.ndarray:
    """Mean correctness over the trailing `window` steps (shorter at the start)."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(correct, dtype=np.float64))])
    t = np.arange(1, len(c))
    lo = np.maximum(t - window, 0)
    return (c[t] - c[lo]) / (t - lo)


def scalarized_regret(correct: np.ndarray, cost_norm: np.ndarray, oracle_correct: np.ndarray,
                      oracle_cost_norm: np.ndarray, lam_eval: float = 1.0) -> np.ndarray:
    """Cumulative sum_t [(y*_t - lam_eval c*_t) - (y_t - lam_eval c_t)] vs the Oracle (X19)."""
    y = np.asarray(correct, dtype=np.float64)
    ys = np.asarray(oracle_correct, dtype=np.float64)
    gap = (ys - lam_eval * np.asarray(oracle_cost_norm, dtype=np.float64)) - (
        y - lam_eval * np.asarray(cost_norm, dtype=np.float64))
    return np.cumsum(gap)


def lam_at_cap_pct(lam: np.ndarray, lambda_max: float) -> float:
    """Percent of steps whose lambda is at the controller's cap (lam >= lambda_max - 1e-9) (X18).

    `lam` is stored as float32, so the cap is compared at the array's own precision.
    """
    lam = np.asarray(lam)
    cap = float(np.asarray(lambda_max, dtype=lam.dtype)) if lam.dtype.kind == "f" else float(lambda_max)
    return 100.0 * float(np.mean(lam.astype(np.float64) >= cap - LAM_CAP_TOL))
