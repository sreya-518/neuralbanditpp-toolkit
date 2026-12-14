"""Run a policy against a Cover Type stream."""
import time
from dataclasses import dataclass

import numpy as np

from src.algorithms.original.base import Policy


def make_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """(env_rng, policy_rng) spawned from one seed; the env stream is identical across algorithms."""
    env_ss, pol_ss = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(env_ss), np.random.default_rng(pol_ss)


@dataclass
class RunResult:
    rewards: np.ndarray  # uint8 (T,)
    actions: np.ndarray  # int8 (T,)
    seconds: float


def run_policy(policy: Policy, stream, T: int) -> RunResult:
    """Interact for T steps; `seconds` is the wall time of the loop only."""
    rewards = np.zeros(T, dtype=np.uint8)
    actions = np.zeros(T, dtype=np.int8)
    t0 = time.perf_counter()
    for t in range(T):
        active, x = stream.context(t)
        a = policy.select(active, x)
        r = stream.reward(t, a)
        policy.update(active, x, a, r)
        rewards[t] = r
        actions[t] = a
    return RunResult(rewards, actions, time.perf_counter() - t0)
