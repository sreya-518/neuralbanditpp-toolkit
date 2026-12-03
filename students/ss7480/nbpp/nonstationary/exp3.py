"""exp3 over a committee, kept in log space so 1.5m rounds of growth cannot overflow.

rho = 1 is the paper's exp3 (eq. 2-3). rho < 1 is discounted exp3: w <- w^rho before each
update, so a weight earned n rounds ago counts rho^n and old winners fade.
"""
import numpy as np


def probs(logw: np.ndarray, gamma: float) -> np.ndarray:
    """rows = independent exp3 instances, columns = models."""
    z = np.exp(logw - logw.max(axis=1, keepdims=True))
    return (1 - gamma) * z / z.sum(axis=1, keepdims=True) + gamma / logw.shape[1]


def draw(p: np.ndarray, rng) -> np.ndarray:
    """one model per row."""
    return np.minimum((p.cumsum(axis=1) < rng.random((p.shape[0], 1))).sum(axis=1), p.shape[1] - 1)


def update(logw, drawn, p, reward, gamma, rho=1.0) -> None:
    """credit each row's drawn model with the importance-weighted reward, in place."""
    rows = np.arange(logw.shape[0])
    if rho < 1.0:
        logw *= rho
    logw[rows, drawn] += gamma * reward / (p[rows, drawn] * logw.shape[1])
    # only differences matter; recentring keeps the numbers small forever
    logw -= logw.max(axis=1, keepdims=True)
