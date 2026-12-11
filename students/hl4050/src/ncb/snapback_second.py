"""Follow-up SnapBack simulator, retaining the first study's archived kernel.

The optional observational audit is enabled only for stationary development
replays. The underlying learners, write distance and restore operations use
the same compiled functions as the first study.
"""
import math

import numpy as np
from numba import njit

from .committee import (_sample, _softmax_from_log, backward_arm, forward_all,
                        igw_distribution, init_weights)
from .snapback import predict, restore_member, save_member, snapshot_distances, write_slot
from .snapback_second_rules import source_far, voting_scores
from .snapback_audit import coupled_draw, live_share, probe_action, shadow_write


@njit(cache=True, nogil=True)
def simulate(indptr, indices, values, targets, start, K, d, starts, regimes, maxsegs,
             hidden, lrs, loss, init_seed, run_seed, oracle, restart, greedy, slots,
             P, R, eps, B, tau, recall, skip, min_reward, distance_log, trace, audit=False, vote_while_leading=False,
             share_live_only=False, recall_distance=False):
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
    audit_totals = np.zeros(17)
    # Both ledgers omit the snapshot share floor. Shadow 0 follows recalls.
    # Shadow 1 keeps un-restored networks trained on the same observed actions.
    qw = np.full((2 if audit else 0, M+slots), 1./M)
    qlog = np.zeros_like(qw)
    nw1 = W1.copy() if audit else np.empty((0,0,0))
    nw2 = W2.copy() if audit else np.empty((0,0))
    no_out = np.empty_like(out) if audit else np.empty((0,0))
    no_hid = np.empty_like(live_hid) if audit else np.empty((0,0))
    no_act = np.empty_like(act)
    shadow_scores, shadow_probs = np.empty(K), np.empty(K)
    recompute = np.empty((0,0,0))
    active, seg, pairs, event = 0,0,0,0
    streak, last_leader, unlock = 0,-1,0
    written_at = np.full(slots,-1)
    restored_at = np.full(M,-1)
    trained_at = np.full(K,-1)
    checked_at = np.full((slots,K),-1)
    cached_means = np.zeros((slots,K))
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
        if history.shape[0] and (recall_distance or t % P >= P-B):
            history[t % B,:active,:] = out[M:M+active,:]
        entries = M+active
        voting_scores(out,w,M,entries,vote_while_leading,scores)
        best = igw_distribution(scores,1e4,probs,K)
        if greedy:
            probs[:] = 0.
            probs[best] = 1.
        if audit:
            uniform = np.random.random()
            arm = coupled_draw(probs, uniform)
            forward_all(nw1,nw2,offsets,indices,values,p0,p1,no_act,no_hid,no_out)
            no_out[M:entries] = out[M:entries]
            alt0 = probe_action(out,qw[0],entries,False,uniform,shadow_scores,shadow_probs)
            alt1 = probe_action(out,qw[0],M,True,uniform,shadow_scores,shadow_probs)
            alt2 = probe_action(no_out,qw[1],M,True,uniform,shadow_scores,shadow_probs)
            audit_totals[0] += int(arm == targets[t])
            audit_totals[1] += int(alt0 == targets[t])
            audit_totals[2] += int(alt1 == targets[t])
            audit_totals[3] += int(alt2 == targets[t])
            audit_totals[4] += sum(w[M:entries])
            audit_totals[5] += sum(qw[0,M:entries])
            audit_totals[6] += int(active > 0)
            audit_totals[9] += int(np.argmax(w[:entries]) >= M)
            audit_totals[14] += int(arm != alt0)
            audit_totals[15] += int(alt0 != alt1)
            audit_totals[16] += int(alt1 != alt2)
        else:
            arm = _sample(probs,K)
        y = 1.0 if arm == targets[t] else 0.0
        reward[t] = arm == targets[t]
        explore[t] = arm != best
        for m in range(entries):
            error = out[m,arm]-y
            period_loss[m] += error*error
            logw[m] -= .5*error*error
        _softmax_from_log(logw,pm,entries)
        if audit:
            audit_totals[7] += .001*active/entries
            audit_totals[8] += .001*(active/entries - sum(pm[M:entries]))
            for m in range(entries):
                qlog[0,m] -= .5*(out[m,arm]-y)**2
                qlog[1,m] -= .5*(no_out[m,arm]-y)**2
            for q in range(2):
                live_share(qlog[q],qw[q],M,entries)
            backward_arm(nw1,nw2,offsets,indices,values,p0,p1,no_hid,no_out,arm,y,lrs,loss,delta)
        if share_live_only and active:
            live_share(logw,w,M,entries)
        else:
            for m in range(entries):
                w[m] = .999*pm[m]+.001/entries
                logw[m] = math.log(w[m])
        backward_arm(W1,W2,offsets,indices,values,p0,p1,live_hid,out,arm,y,lrs,loss,delta)

        if recall_distance:
            trained_at[arm] = t
        leader = np.argmax(w[:entries])-M
        if leader >= 0:
            if delays[seg] == -1 and stored_regime[leader] == regimes[seg]:
                delays[seg] = t-starts[seg]+1
            streak = streak+1 if leader == last_leader else 1
            if recall and streak >= R and t >= unlock:
                hit = 0
                for u in range(t-R+1,t+1):
                    hit += reward[u]
                eligible = hit >= min_reward*R
                if eligible and recall_distance:
                    eligible = source_far(t,B,start,indptr,indices,values,leader,offsets,
                                          W1,W2,bank1,bank2,sources,scratch,history,tau,
                                          written_at,restored_at,trained_at,checked_at,cached_means)
                if eligible:
                    if audit:
                        src = sources[leader]
                        # A recall may occur at any round. Its B contexts can span a write.
                        # Recompute frozen network predictions for the current slot contents.
                        snapshot_distances(t,B,start,indptr,indices,values,src,active,offsets,
                                           W1,W2,bank1,bank2,sources,scratch,distances,recompute)
                        audit_totals[10] += .5*(w[M+leader]-w[src])
                        audit_totals[11] += distances[leader]
                        audit_totals[12] += int(distances[leader] > tau)
                        audit_totals[13] += 1
                        mix = .5*(qw[0,src]+qw[0,M+leader])
                        qw[0,src] = qw[0,M+leader] = mix
                        qlog[0,src] = qlog[0,M+leader] = math.log(mix)
                    if recall_distance:
                        restored_at[sources[leader]] = t
                        # The predictor changes after this round's distance was evaluated.
                        for other in range(active):
                            if sources[other] == sources[leader]:
                                checked_at[other,:] = -1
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
                        if audit:
                            for q in range(2):
                                shadow_write(qw[q],qlog[q],M+j,entries,M+active)
                        if share_live_only:
                            shadow_write(w,logw,M+j,entries,M+active)
                        else:
                            floor = .001/(M+active)
                            for e in range(M+active):
                                w[e] = floor if e == M+j else w[e]*(1-floor)/(1-old)
                                logw[e] = math.log(w[e])
                    written_at[j] = t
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
    return reward,explore,writes,stored,parameters,delays,recalls,events,weights,pairlog[:pairs].copy(),audit_totals
