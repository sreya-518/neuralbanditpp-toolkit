"""Reward model of the simulated bandit streams.

Two kinds of streams are built from a classification dataset (class label ``c``
of the current example, ``s`` = number of drifts so far):

``ENV_ROTATION`` (the protocol of Allesiardo et al., 2014)
    The rewarded arm is ``(c + s) mod K``: at every drift the classes are
    rotated by one position.  The rewarded arm pays ``p_hit`` on average, every
    other arm ``p_miss``.  With ``p_hit = 1`` and ``p_miss = 0`` rewards are
    deterministic, as in the paper.

``ENV_SILENT``
    Arm ``c`` always pays ``p_hit``.  From the first drift on, arm
    ``(c + s) mod K`` pays ``p_bonus > p_hit``: a better option appears while
    the reward of the incumbent arm does not change, so a learner that never
    explores receives no signal that anything changed.
"""
import numpy as np
from numba import njit

ENV_ROTATION = 0
ENV_SILENT = 1
ENV_NAMES = {"rotation": ENV_ROTATION, "silent": ENV_SILENT}


@njit(cache=True, nogil=True)
def arm_means(label, t, drift_period, n_arms, env_mode, p_hit, p_miss, p_bonus, means):
    """Fill ``means[k]`` with the expected reward of every arm at round ``t``; return the best arm."""
    s = 0
    if drift_period > 0:
        s = t // drift_period
    for k in range(n_arms):
        means[k] = p_miss
    if env_mode == ENV_ROTATION:
        best = (label + s) % n_arms
        means[best] = p_hit
    else:
        best = label
        means[label] = p_hit
        if s > 0:
            best = (label + s) % n_arms
            means[best] = p_bonus
    return best


@njit(cache=True, nogil=True)
def draw_reward(mean):
    """Bernoulli reward; no random number is consumed when the mean is 0 or 1."""
    if mean >= 1.0:
        return 1.0
    if mean <= 0.0:
        return 0.0
    return 1.0 if np.random.random() < mean else 0.0


@njit(cache=True, inline="always")
def stream_label(labels, row, t):
    """Table adapter holds chronological targets and a scratch array for responses."""
    if isinstance(labels, tuple):
        return labels[0][t]
    return labels[row]


@njit(cache=True, inline="always")
def record_reward(labels, t, reward):
    if isinstance(labels, tuple):
        labels[1][t] = reward
