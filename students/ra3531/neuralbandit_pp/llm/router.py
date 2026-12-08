"""Cost-aware router (llm/): decides which helper answers this round, the agent's own network or a paid tool.

A small MLP predicts, for every helper, the probability that it will be right on this context. The helper with the best (predicted success - cost of calling it) is used,
with probability eps a random helper is tried. Bandit feedback: only the chosen helper's correctness is observed, so only its output is trained.
Honest inputs: the router sees the context and the agent's own prediction for free, never a tool's answer before paying for it."""
import numpy as np
from numba import njit

@njit(cache=True)
def router_init(n_inputs, n_helpers, HR):
    R1 = (np.random.random((n_inputs, HR)) - 0.5) * 0.2
    rb1 = np.zeros(HR)
    Rc = (np.random.random(HR) - 0.5) * 0.2              # weight of the own network's confidence
    R2 = (np.random.random((n_helpers, HR)) - 0.5) * 0.2
    rb2 = np.zeros(n_helpers)
    return R1, rb1, Rc, R2, rb2

"""active[:n_active] = indices of the router's 0/1 inputs, fills success[helper] = predicted P(correct)"""
@njit(cache=True)
def router_forward(active, n_active, conf, R1, rb1, Rc, R2, rb2, hz, success):
    HR = len(rb1)
    for c in range(HR):
        s = rb1[c] + Rc[c] * conf
        for q in range(n_active):
            s += R1[active[q], c]
        hz[c] = s if s > 0.0 else 0.0
    for m in range(len(rb2)):
        s = rb2[m]
        for c in range(HR):
            s += R2[m, c] * hz[c]
        success[m] = 1.0 / (1.0 + np.exp(-s))

"""Logistic-loss step for the chosen helper only (call router_forward first)"""
@njit(cache=True)
def router_update(active, n_active, conf, helper, reward, lr, R1, rb1, Rc, R2, rb2, hz, success, dz):
    HR = len(rb1)
    err = reward - success[helper]
    for c in range(HR):
        dz[c] = err * R2[helper, c]
        R2[helper, c] += lr * err * hz[c]
    rb2[helper] += lr * err
    for c in range(HR):
        gz = dz[c] if hz[c] > 0.0 else 0.0
        if gz != 0.0:
            rb1[c] += lr * gz
            Rc[c] += lr * gz * conf
            for q in range(n_active):
                R1[active[q], c] += lr * gz
