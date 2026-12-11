"""Voting and source-distance checks for the second SnapBack attempt."""
import numpy as np
from numba import njit

from .snapback import predict, snapshot_distances


@njit(cache=True)
def voting_scores(out, weights, members, entries, vote_while_leading, scores):
    voters = entries
    mass = 1.
    if vote_while_leading and entries > members:
        if max(weights[members:entries]) < max(weights[:members]):
            voters = members
            mass = sum(weights[:members])
    for k in range(len(scores)):
        value = 0.
        for m in range(voters):
            value += weights[m] * out[m,k]
        scores[k] = value / mass


@njit(cache=True)
def source_far(t, B, start, indptr, indices, values, slot, offsets, W1, W2, bank1, bank2,
               sources, scratch, history, tau, written, restored, trained, checked, means):
    """Test the post-update source distance on exactly the latest B contexts.

    Only the trained arm can change its live predictor on a round. For an
    unchanged arm, replacing n of B bounded discrepancies changes the mean
    by at most n/B. Use these conservative bounds to avoid repeated network
    evaluations during long, unsuccessful recall streaks.
    """
    arms = W2.shape[0]
    count = min(t+1,B)
    lo = np.zeros(arms)
    hi = np.ones(arms)
    source = sources[slot]
    width = offsets[source+1]-offsets[source]
    for k in range(arms):
        when = checked[slot,k]
        if when >= 0 and when >= max(trained[k],restored[source],written[slot]+1):
            shift = min(1.,(t-when)/count)
            lo[k] = max(0.,means[slot,k]-shift)
            hi[k] = min(1.,means[slot,k]+shift)
    # A small cushion sends borderline cases through the full comparison.
    for _ in range(arms):
        if sum(hi)/arms < tau-1e-12:
            return False
        if sum(lo)/arms > tau+1e-12:
            return True
        k = np.argmax(hi-lo)
        deviation = 0.
        for u in range(t-count+1,t+1):
            i = (start+u) % (len(indptr)-1)
            live = predict(W1,W2,offsets[source],width,indices,values,
                           indptr[i],indptr[i+1],k,scratch)
            if history.shape[0] and u > written[slot]:
                frozen = history[u % B,slot,k]
            else:
                frozen = predict(bank1[slot],bank2[slot],0,width,indices,values,
                                 indptr[i],indptr[i+1],k,scratch)
            deviation += abs(live-frozen)
        means[slot,k] = deviation/count
        checked[slot,k] = t
        lo[k] = hi[k] = means[slot,k]
    exact = sum(lo)/arms
    if abs(exact-tau) <= 1e-12:
        # Match the write comparator's context-major summation at an exact tie.
        distances = np.empty(1)
        no_history = np.empty((0,0,0))
        snapshot_distances(t,B,start,indptr,indices,values,source,1,offsets,W1,W2,
                           bank1[slot:slot+1],bank2[slot:slot+1],sources[slot:slot+1],
                           scratch,distances,no_history)
        exact = distances[0]
    return exact > tau
