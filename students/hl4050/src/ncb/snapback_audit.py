"""Stationary diagnostic probes. Each shadow policy observes the actual plays.

The alternate predictions use the same action uniform as the logged policy.
Shadow weights replay the actual write slots and times, and frozen slot contents
are shared. Shadows cannot change the run, the memory schedule, or feedback.
"""
import math

import numpy as np
from numba import njit

from .committee import igw_distribution


@njit(cache=True)
def coupled_draw(probs, u):
    acc = 0.
    for k in range(len(probs)):
        acc += probs[k]
        if u < acc:
            return k
    return len(probs) - 1


@njit(cache=True)
def probe_action(out, weights, n, live_only, u, scores, probs):
    mass = sum(weights[:n]) if live_only else 1.
    for k in range(len(scores)):
        value = 0.
        for m in range(n):
            value += weights[m] * out[m, k]
        scores[k] = value / mass
    igw_distribution(scores, 1e4, probs, len(scores))
    return coupled_draw(probs, u)


@njit(cache=True)
def live_share(logw, w, n_live, entries):
    """Apply share to lives. Preserve log weights when a snapshot underflows."""
    mx = max(logw[:entries])
    norm = 0.
    for m in range(entries):
        norm += math.exp(logw[m] - mx)
    lognorm = mx + math.log(norm)
    for m in range(entries):
        logw[m] += math.log(.999) - lognorm
        w[m] = math.exp(logw[m])
        if m < n_live:
            w[m] += .001 / n_live
            logw[m] = math.log(w[m])


@njit(cache=True)
def shadow_write(w, logw, dest, old_entries, new_entries):
    """Discard the old slot's mass, use the same new-slot floor as configuration 5."""
    old = w[dest] if dest < old_entries else 0.
    floor = .001 / new_entries
    adjust = math.log((1 - floor) / (1 - old))
    for m in range(new_entries):
        if m == dest:
            logw[m] = math.log(floor)
        else:
            logw[m] += adjust
        w[m] = math.exp(logw[m])


AUDIT_FIELDS = (
    'actual_hits', 'mixed_live_share_hits', 'live_only_live_share_hits',
    'no_recall_live_only_hits', 'actual_snapshot_mass_sum', 'shadow_snapshot_mass_sum',
    'rounds_with_bank', 'share_floor_mass_sum', 'net_share_to_bank_sum',
    'actual_snapshot_leader_rounds', 'recall_source_mass_gain_sum',
    'recall_prediction_distance_sum', 'recall_distances_over_tau', 'recalls',
    'mixed_full_share_vs_live_share_changed_actions', 'shadow_mixed_vs_live_changed_actions',
    'live_with_vs_without_recall_changed_actions',
)
