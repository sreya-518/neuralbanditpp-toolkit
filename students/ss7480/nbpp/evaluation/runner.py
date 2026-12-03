"""the run loop. one policy, one stream, one array of per-round outcomes."""
import time

import numpy as np

from nbpp.algorithms.base import Policy
from nbpp.evaluation.streams import Stream


def run(policy: Policy, stream: Stream, n_rounds: int) -> dict:
    correct = np.zeros(n_rounds, dtype=np.int8)
    reward = np.zeros(n_rounds, dtype=np.int8)
    flips = stream.reward_noise(n_rounds)
    t0 = time.perf_counter()
    for r in stream.rounds(n_rounds):
        a = policy.act(r.context)
        c = int(a == r.label)
        # the policy learns from the (possibly flipped) reward; metrics use `correct`
        rew = 1 - c if flips[r.t] else c
        policy.update(r.context, a, float(rew))
        correct[r.t], reward[r.t] = c, rew
    secs = time.perf_counter() - t0
    return {
        "correct": correct,
        "reward": reward,
        "drift_times": stream.drift_times(n_rounds),
        "seconds_per_round": secs / max(n_rounds, 1),
        **policy.cost(),
    }
