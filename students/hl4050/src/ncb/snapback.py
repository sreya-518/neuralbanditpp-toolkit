"""Tracking committee, oracle state banks and frozen-member snapshots."""
import math

import numpy as np
from numba import njit

from .committee import (_sample, _sigmoid, _softmax_from_log, backward_arm,
                        forward_all, igw_distribution, init_weights)


@njit(cache=True)
def predict(W1, W2, lo, size, indices, values, p0, p1, arm, scratch):
    for h in range(size):
        scratch[h] = 0.
    for p in range(p0,p1):
        for h in range(size):
            scratch[h] += values[p] * W1[arm, indices[p],lo+h]
    z = 0.
    for h in range(size):
        z += W2[arm,lo+h]*_sigmoid(scratch[h])
    return _sigmoid(z)


@njit(cache=True)
def save_member(slot, member, offsets, W1, W2, bank1, bank2, sources):
    lo,hi = offsets[member],offsets[member+1]
    bank1[slot,:,:,:hi-lo] = W1[:,:,lo:hi]
    bank2[slot,:,:hi-lo] = W2[:,lo:hi]
    sources[slot] = member


@njit(cache=True)
def restore_member(slot, offsets, W1, W2, bank1, bank2, sources, w, logw):
    member = sources[slot]
    M = len(offsets)-1
    lo,hi = offsets[member],offsets[member+1]
    W1[:,:,lo:hi] = bank1[slot,:,:,:hi-lo]
    W2[:,lo:hi] = bank2[slot,:,:hi-lo]
    value = (w[member] + w[M+slot]) * .5
    w[member] = w[M+slot] = value
    logw[member] = logw[M+slot] = math.log(value)


@njit(cache=True)
def snapshot_distances(t, B, start, indptr, indices, values, member, active, offsets,
                       W1, W2, bank1, bank2, sources, scratch, distances, history):
    n = len(indptr)-1
    K = W2.shape[0]
    distances[:active] = 0.
    for u in range(max(0,t-B+1),t+1):
        i = (start+u)%n
        for k in range(K):
            cand = predict(W1,W2,offsets[member],offsets[member+1]-offsets[member],
                           indices,values,indptr[i],indptr[i+1],k,scratch)
            for j in range(active):
                if history.shape[0]:
                    val = history[u % B,j,k]
                else:
                    m = sources[j]
                    val = predict(bank1[j],bank2[j],0,offsets[m+1]-offsets[m],
                                  indices,values,indptr[i],indptr[i+1],k,scratch)
                distances[j] += abs(val-cand)
    for j in range(active):
        distances[j] /= min(t+1,B)*K


@njit(cache=True)
def write_slot(active, slots, distances, tau, loss, period_losses, stored_losses):
    """Choose destination and whether its old voting weight should be retained."""
    if active:
        j = np.argmin(distances[:active])
        if distances[j] < tau:
            return (j if loss < period_losses[j] else -1), True
    if active < slots:
        return active, False
    j = np.argmax(stored_losses[:active])
    return (j if loss < stored_losses[j] else -1), False


@njit(cache=True, nogil=True)
def simulate(indptr, indices, values, targets, start, K, d, starts, regimes, maxsegs,
             hidden, lrs, loss, init_seed, run_seed, oracle, restart, greedy, slots,
             P, R, eps, B, tau, recall, skip, min_reward, distance_log, trace):
    T = len(targets)
    M = len(hidden)
    H = hidden.sum()
    offsets = np.zeros(M+1,dtype=np.int64)
    for m in range(M):
        offsets[m+1] = offsets[m]+hidden[m]
    W1,W2 = init_weights(K,d,hidden,init_seed,.5)
    np.random.seed(run_seed)
    bank1 = np.empty((slots,K,d,hidden.max()))
    bank2 = np.empty((slots,K,hidden.max()))
    sources = np.full(slots,-1)
    stored_regime = np.full(slots,-1)
    stored_loss = np.zeros(slots)
    # Oracle storage is indexed by true regime and used only by this reference.
    nr = regimes.max()+1 if oracle else 0
    saved1 = np.empty((nr,K,d,H))
    saved2 = np.empty((nr,K,H))
    savedw = np.empty((nr,M))
    seen = np.zeros(nr,dtype=np.uint8)

    w = np.full(M+slots,1./M)
    logw = np.zeros(M+slots)
    live_hid = np.empty((K,H))
    out = np.empty((M+slots,K))
    act, delta = np.empty(H),np.empty(H)
    probs, scores = np.empty(K),np.empty(K)
    pm = np.empty(M+slots)
    scratch = np.empty(hidden.max())
    period_loss = np.zeros(M+slots)
    last_period_loss = np.zeros(M)
    distances = np.empty(slots)
    # A slot cannot change between write opportunities. Its already-computed
    # votes for the last B contexts therefore give the exact distance. For a
    # user-supplied B larger than P, recompute across earlier write boundaries.
    history = np.empty((B if slots and B <= P else 0,slots,K))
    pairlog = np.empty(((T//P)*slots if distance_log else 0,5))
    reward = np.zeros(T,dtype=np.uint8)
    explore = np.zeros(T,dtype=np.uint8)
    writes = np.zeros(maxsegs,dtype=np.int64)
    stored = np.zeros(maxsegs,dtype=np.int64)
    parameters = np.zeros(maxsegs,dtype=np.int64)
    delays = np.full(maxsegs,-1)
    recalls = np.zeros(maxsegs,dtype=np.int64)
    events = np.full((T//P+2,4),-1)
    weights = np.full((maxsegs if trace else 0,50,M+slots),np.nan)
    active, seg, pairs, event = 0,0,0,0
    streak, last_leader, unlock = 0,-1,0
    for t in range(T):
        if seg+1 < len(starts) and t == starts[seg+1]:
            old = regimes[seg]
            seg += 1
            new = regimes[seg]
            if oracle:
                saved1[old] = W1
                saved2[old] = W2
                savedw[old] = w[:M]
                seen[old] = 1
                if seen[new]:
                    W1[:] = saved1[new]
                    W2[:] = saved2[new]
                    w[:M] = savedw[new]
                    for m in range(M):
                        logw[m] = math.log(w[m])
            if restart:
                W1,W2 = init_weights(K,d,hidden,init_seed + seg*100_000,.5)
                np.random.seed(run_seed + seg*100_000)
                w[:M] = 1./M
                logw[:M] = 0.
        i = (t+start) % (len(indptr)-1)
        p0,p1 = indptr[i],indptr[i+1]
        forward_all(W1,W2,offsets,indices,values,p0,p1,act,live_hid,out)
        for j in range(active):
            for k in range(K):
                out[M+j,k] = predict(bank1[j],bank2[j],0,hidden[sources[j]],indices,
                                     values,p0,p1,k,scratch)
        if history.shape[0] and t % P >= P-B:
            history[t % B,:active,:] = out[M:M+active,:]
        entries = M+active
        for k in range(K):
            v = 0.
            for m in range(entries):
                v += w[m]*out[m,k]
            scores[k] = v
        best = igw_distribution(scores,1e4,probs,K)
        if greedy:
            probs[:] = 0.
            probs[best] = 1.
        arm = _sample(probs,K)
        y = 1.0 if arm == targets[t] else 0.0
        reward[t] = arm == targets[t]
        explore[t] = arm != best
        for m in range(entries):
            error = out[m,arm]-y
            period_loss[m] += error*error
            logw[m] -= .5*error*error
        _softmax_from_log(logw,pm,entries)
        for m in range(entries):
            w[m] = .999*pm[m]+.001/entries
            logw[m] = math.log(w[m])
        backward_arm(W1,W2,offsets,indices,values,p0,p1,live_hid,out,arm,y,lrs,loss,delta)

        leader = np.argmax(w[:entries])-M
        if leader >= 0:
            if delays[seg] == -1 and stored_regime[leader] == regimes[seg]:
                delays[seg] = t-starts[seg]+1
            streak = streak+1 if leader == last_leader else 1
            if recall and streak >= R and t >= unlock:
                hit = 0
                for u in range(t-R+1,t+1):
                    hit += reward[u]
                if hit >= min_reward*R:
                    restore_member(leader,offsets,W1,W2,bank1,bank2,sources,w,logw)
                    events[event] = np.array((t+1,seg,stored_regime[leader],sources[leader]))
                    event += 1
                    recalls[seg] += 1
                    streak,unlock = 0,t+P
        else:
            streak = 0
        last_leader = leader
        if slots and (t+1) % P == 0:
            m = np.argmax(w[:M])
            period_loss[:entries] /= P
            cur = period_loss[m]
            improving = t+1 >= 2*P and cur < (1-eps)*last_period_loss[m]
            if not (skip and improving):
                snapshot_distances(t,B,start,indptr,indices,values,m,active,offsets,
                                   W1,W2,bank1,bank2,sources,scratch,distances,history)
                j, keep_weight = write_slot(active,slots,distances,tau,cur,period_loss[M:],stored_loss)
                if j >= 0:
                    if distance_log:
                        for s in range(active):
                            pairlog[pairs] = np.array((t+1,s,regimes[seg],stored_regime[s],distances[s]))
                            pairs += 1
                    if not keep_weight:
                        old = w[M+j] if j < active else 0.
                        active = max(active,j+1)
                        floor = .001/(M+active)
                        for e in range(M+active):
                            w[e] = floor if e == M+j else w[e]*(1-floor)/(1-old)
                            logw[e] = math.log(w[e])
                    save_member(j,m,offsets,W1,W2,bank1,bank2,sources)
                    stored_loss[j] = cur
                    stored_regime[j] = regimes[seg]
                    writes[seg] += 1
                    if last_leader == j:
                        streak = 0
            last_period_loss[:] = period_loss[:M]
            period_loss[:] = 0.
        elapsed = t+1-starts[seg]
        if trace and elapsed <= 5000 and elapsed % 100 == 0:
            weights[seg,elapsed//100-1,:M+active] = w[:M+active]
        if t+1 == T or (seg+1 < len(starts) and t+1 == starts[seg+1]):
            stored[seg] = active
            params = (K*(d+1)*H+M)*(1+seen.sum())
            for j in range(active):
                params += K*(d+1)*hidden[sources[j]] + 1
            parameters[seg] = params
    return reward,explore,writes,stored,parameters,delays,recalls,events,weights,pairlog[:pairs].copy()
