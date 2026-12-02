"""Evaluation (evaluation/): the numbers reported in the paper.
cumulative reward - total reward over the run (net of tool costs in the Track 8 experiments).
Cumulative regret = (reward of a reference policy) - (our cumulative reward), so a higher cumulative reward means lower regret.
tail accuracy - accuracy of the online predictions over the last 100k steps (the paper's metric).
held-out accuracy - the final model applied to rows it never trained on (cannot come from memorising rows).
adaptation time - after each drift event, how many steps until the rolling accuracy is back to 90% of its level just before the drift
(the paper's "adaptation time after drift").
cost - wall-clock microseconds per step (training + inference) and number of parameters."""

import numpy as np

OFFLINE_ACC = 0.93          # reference accuracy used for the regret in the reproduction

"""Regret against a reference policy that is right with probability reference_acc"""
def cumulative_regret(rewards, reference_acc=OFFLINE_ACC):
    return reference_acc * np.arange(1, len(rewards) + 1) - np.cumsum(rewards)

def tail_accuracy(rewards, tail=100_000):
    return float(np.mean(rewards[-tail:]))

"""Mean number of steps needed after each drift to reach `level` x the pre-drift rolling accuracy,
returns max_wait for an event if the learner never recovers within max_wait steps."""
def adaptation_time(rewards, drift_every, window=2000, before=20000, level=0.9, max_wait=200000):
    if drift_every <= 0:
        return float("nan")
    r = rewards.astype(np.float64)
    c = np.concatenate([[0.0], np.cumsum(r)])
    times = []
    for e in range(drift_every, len(r) - window, drift_every):
        pre = (c[e] - c[e - before]) / before
        target = level * pre
        roll = (c[e + window: min(e + max_wait, len(r)) + 1] - c[e: min(e + max_wait, len(r)) + 1 - window]) / window
        hit = np.nonzero(roll >= target)[0]
        times.append(float(hit[0] + window) if len(hit) else float(max_wait))
    return float(np.mean(times)) if times else float("nan")

def n_params_nb1(n_features, hidden):
    return 7 * (n_features * hidden + hidden)

def n_params_committee(n_features, hiddens):
    return int(sum(7 * (n_features * c + c) for c in hiddens))

def n_params_nbpp(n_features, H):
    return n_features * H + H + 7 * H + 7 + 2 * 49

def n_params_linucb(n_features):
    return 7 * (n_features * n_features + n_features)
