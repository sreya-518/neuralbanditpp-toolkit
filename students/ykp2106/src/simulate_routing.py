"""Run a routing policy over a RouterBench replay stream (PLAN 4.4)."""
import time
from dataclasses import dataclass

import numpy as np

from src.algorithms.extension.oracle import oracle_choice


@dataclass
class RoutingResult:
    correct: np.ndarray           # uint8 (T,)   correctness of the chosen arm
    cost: np.ndarray              # float64 (T,) raw cost of the chosen arm
    cost_norm: np.ndarray         # float64 (T,) cost / stream.cost_scale
    actions: np.ndarray           # int8 (T,)
    lam: np.ndarray               # float32 (T,) lambda used at select; NaN if the policy has no controller
    oracle_correct: np.ndarray    # uint8 (T,)   Oracle (cheapest correct arm) correctness
    oracle_cost_norm: np.ndarray  # float64 (T,)
    seconds: float


def run_routing(policy, stream, T: int | None = None) -> RoutingResult:
    """Interact for T steps (default: the whole stream); `seconds` is the wall time of the loop only.

    Cost-aware policies (`uses_cost = True`) get `update(active, x, a, y, cost)` with the raw cost;
    the unchanged originals get `update(active, x, a, y)`.
    """
    T = stream.n if T is None else int(T)
    correct = np.zeros(T, dtype=np.uint8)
    cost = np.zeros(T, dtype=np.float64)
    actions = np.zeros(T, dtype=np.int8)
    lam = np.full(T, np.nan, dtype=np.float32)
    o_correct = np.zeros(T, dtype=np.uint8)
    o_cost = np.zeros(T, dtype=np.float64)
    uses_cost = bool(getattr(policy, "uses_cost", False))
    has_ctrl = hasattr(policy, "controller")
    t0 = time.perf_counter()
    for t in range(T):
        active, x = stream.context(t)
        a = policy.select(active, x)
        y = stream.reward(t, a)
        c = stream.cost(t, a)
        if uses_cost:
            policy.update(active, x, a, y, c)
        else:
            policy.update(active, x, a, y)
        correct[t], cost[t], actions[t] = y, c, a
        if has_ctrl:
            lam[t] = policy.last_lam
        ca, cc = stream.correct_all(t), stream.cost_all(t)
        k = oracle_choice(ca, cc)
        o_correct[t], o_cost[t] = ca[k], cc[k]
    seconds = time.perf_counter() - t0
    scale = float(stream.cost_scale)
    return RoutingResult(correct, cost, cost / scale, actions, lam, o_correct, o_cost / scale, seconds)
