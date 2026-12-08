"""Exploration of the arms (exploration/).

All learners use epsilon-greedy exploration, with probability gamma a random arm is played instead of the network's choice.
The probability P that the played arm was chosen is needed for importance weighting
(an arm that was only played by chance carries more information, so its update is scaled by 1/P, capped).

NeuralBandit uses a constant gamma = 0.005. NeuralBandit++ explores more at the start (gamma = 0.02, when the
network knows nothing) and decays linearly to 0.002 over the first 500k steps."""

from numba import njit
from ..data import K

# Exploration rate at step t: from g_start to g_end over t_end steps, constant afterwards
@njit(cache=True)
def linear_schedule(t, g_start, g_end, t_end):
    return g_start + (g_end - g_start) * min(1.0, t / t_end)

# Probability that `arm` was played under epsilon-greedy when the learner intended `intended`
@njit(cache=True)
def play_probability(explored, arm, intended, gamma):
    if explored and arm != intended:
        return gamma / K
    return 1.0 - gamma + gamma / K
