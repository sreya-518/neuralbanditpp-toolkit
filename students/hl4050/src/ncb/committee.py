"""Compiled simulator for committees of per-arm multi-layer perceptrons.

One kernel, :func:`run_committee`, implements

* NeuralBandit1/2/3 of Allesiardo, Feraud and Bouneffouf (2014), and
* the aggregated committee proposed in this project (exponentially weighted
  averaging of the members' predictions with fixed-share mixing, inverse gap
  weighting for exploration), together with its ablations.

Architecture (identical for every algorithm so that comparisons isolate the
committee mechanism): each committee member ``m`` owns one network per arm with
one hidden layer of ``hidden[m]`` sigmoid units and a sigmoid output, trained
online by back-propagation on the squared error with learning step ``lrs[m]``.
There are no bias terms, as in the original paper (N = dim(X) C + C weights per
network); datasets that need a bias carry a constant input.

Storage: the hidden units of all members are concatenated, so the first-layer
weights of arm ``k`` form one array ``W1[k]`` of shape ``(n_features, H)`` with
``H = sum(hidden)``.  A forward pass adds the rows of the active inputs, which
is cheap for sparse contexts.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .env import arm_means, draw_reward, stream_label, record_reward

# --- selection / aggregation modes -----------------------------------------
SEL_EXP3_JOINT = 0  # NeuralBandit2: one EXP3 over models
SEL_EXP3_PER_ARM = 1  # NeuralBandit3: one EXP3 per arm
SEL_EWA_JOINT = 2  # ours: one exponentially weighted average over models
SEL_EWA_PER_ARM = 3  # ours, per-arm weights
SEL_UNIFORM_AVG = 4  # ablation: plain average of the members
SEL_RANDOM_MEMBER = 5  # ensemble sampling: follow a uniformly drawn member
SEL_EWA_SAMPLE = 7  # sample one predictor from the global fixed-share weights
SEL_EXP4 = 6  # ablation: bandit-feedback credit to every member that agrees with the played arm

# --- exploration modes ------------------------------------------------------
EXP_UNIFORM = 0  # P(k) = (1 - gamma) 1[k = argmax] + gamma / K
EXP_IGW = 1  # inverse gap weighting with parameter gamma

# --- importance weighting of the gradient step ------------------------------
IPW_NONE = 0
IPW_LITERAL = 1  # step multiplied by 1 / P_t(played arm), Eq. (1) of the paper
IPW_MARGINAL = 2  # integrate over the committee's model draws for the gradient denominator

IPW_PRINTED_DRAWN = 3
IPW_PRINTED_PER_MODEL = 4

# --- training loss of a member ----------------------------------------------
LOSS_SQUARED = 0  # (out - y)^2 / 2, as in the paper
LOSS_LOG = 1  # cross-entropy; the output-layer error signal is (out - y)


@njit(cache=True, nogil=True)
def _sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@njit(cache=True, nogil=True)
def _sample(p, n):
    """Draw an index from the probability vector ``p[:n]``."""
    u = np.random.random()
    acc = 0.0
    for i in range(n):
        acc += p[i]
        if u < acc:
            return i
    return n - 1


@njit(cache=True, nogil=True)
def _softmax_from_log(logw, out, n):
    mx = logw[0]
    for i in range(1, n):
        if logw[i] > mx:
            mx = logw[i]
    tot = 0.0
    for i in range(n):
        out[i] = math.exp(logw[i] - mx)
        tot += out[i]
    for i in range(n):
        out[i] /= tot


@njit(cache=True, nogil=True)
def marginal_action_probability(out, model_probs, action, gamma, select_mode):
    """Probability of a given action, before sampling the EXP3 model(s).

    out[m,k] is the current score of member m for action k. model_probs is
    the pre-feedback EXP3 distribution (one row in NB2, one per arm in NB3).
    Both committees' greedy policy resolves ties in favor of the first arm.
    """
    n_members, n_arms = out.shape
    greedy_mass = 0.0
    if select_mode == SEL_EXP3_JOINT:
        for m in range(n_members):
            best = 0
            for k in range(1, n_arms):
                if out[m, k] > out[m, best]:
                    best = k
            if best == action:
                greedy_mass += model_probs[0, m]
    elif select_mode == SEL_EXP3_PER_ARM:
        for m in range(n_members):
            threshold = out[m, action]
            win_mass = model_probs[action, m]
            for k in range(n_arms):
                if k == action:
                    continue
                below = 0.0
                if k < action:
                    # An earlier arm wins score ties against this action.
                    for j in range(n_members):
                        if out[j, k] < threshold:
                            below += model_probs[k, j]
                else:
                    for j in range(n_members):
                        if out[j, k] <= threshold:
                            below += model_probs[k, j]
                win_mass *= below
                if win_mass == 0.0:
                    break
            greedy_mass += win_mass
    else:
        raise ValueError("Marginal propensities require joint or per-arm EXP3")
    return gamma / n_arms + (1.0 - gamma) * greedy_mass


@njit(cache=True, nogil=True)
def igw_distribution(scores, gamma, out, n):
    """Inverse gap weighting (Abe & Long, 1999; Foster & Rakhlin, 2020).

    ``out[k] = 1 / (n + gamma * (max - scores[k]))`` for every non-greedy arm and
    the remaining mass on the greedy arm.  Returns the greedy arm.
    """
    best = 0
    for k in range(1, n):
        if scores[k] > scores[best]:
            best = k
    tot = 0.0
    for k in range(n):
        if k != best:
            out[k] = 1.0 / (n + gamma * (scores[best] - scores[k]))
            tot += out[k]
    out[best] = 1.0 - tot
    return best


@njit(cache=True, nogil=True)
def init_weights(n_arms, n_features, hidden, init_seed, init_scale):
    """Uniform initialisation in ]-init_scale, init_scale[ (the paper uses 0.5)."""
    H = 0
    for m in range(hidden.shape[0]):
        H += hidden[m]
    np.random.seed(init_seed)
    W1 = np.empty((n_arms, n_features, H))
    W2 = np.empty((n_arms, H))
    for k in range(n_arms):
        for j in range(n_features):
            for h in range(H):
                W1[k, j, h] = (2.0 * np.random.random() - 1.0) * init_scale
        for h in range(H):
            W2[k, h] = (2.0 * np.random.random() - 1.0) * init_scale
    return W1, W2


@njit(cache=True, nogil=True)
def printed_steps(out, arm, best, gamma, mode, lrs, steps):
    """Equation (1) uses the greedy-arm probability for each eligible network."""
    factor = 1.0 / (1.0 - gamma + gamma / out.shape[1])
    for m in range(len(lrs)):
        greedy = np.argmax(out[m]) if mode == IPW_PRINTED_PER_MODEL else best
        steps[m] = lrs[m] * factor if arm == greedy else 0.0


@njit(cache=True, nogil=True)
def forward_all(W1, W2, offsets, indices, values, p0, p1, act, hid, out):
    """Forward pass of every member's network for every arm on one context.

    ``hid[k, h]`` receives the hidden activations and ``out[m, k]`` the output of
    member ``m`` for arm ``k``.
    """
    n_arms = W1.shape[0]
    H = W1.shape[2]
    M = offsets.shape[0] - 1
    for k in range(n_arms):
        for h in range(H):
            act[h] = 0.0
        W1k = W1[k]
        for p in range(p0, p1):
            row = W1k[indices[p]]
            v = values[p]
            for h in range(H):
                act[h] += v * row[h]
        for h in range(H):
            hid[k, h] = _sigmoid(act[h])
        for m in range(M):
            z = 0.0
            for h in range(offsets[m], offsets[m + 1]):
                z += W2[k, h] * hid[k, h]
            out[m, k] = _sigmoid(z)


@njit(cache=True, nogil=True)
def backward_arm(W1, W2, offsets, indices, values, p0, p1, hid, out, arm, target, steps, loss_type, delta, selected_member=-1):
    """One back-propagation step on the network of ``arm`` for every member.

    ``steps[m]`` is the step size of member ``m`` (already multiplied by any
    importance weight or bootstrap multiplicity).  With ``loss_type[m] == 0`` the
    loss is the squared error ``(out - target)^2 / 2``; with ``1`` it is the
    cross-entropy, whose error signal at the sigmoid output is ``out - target``.
    """
    # Members occupy disjoint slices. Skipping a slice implements a zero step exactly.
    first = selected_member if selected_member >= 0 else 0
    stop = selected_member + 1 if selected_member >= 0 else offsets.shape[0] - 1
    for m in range(first, stop):
        o = out[m, arm]
        if loss_type[m] == LOSS_SQUARED:
            d_out = (o - target) * o * (1.0 - o)
        else:
            d_out = o - target
        st = steps[m]
        for h in range(offsets[m], offsets[m + 1]):
            s = hid[arm, h]
            delta[h] = st * d_out * W2[arm, h] * s * (1.0 - s)
            W2[arm, h] -= st * d_out * s
    W1a = W1[arm]
    for p in range(p0, p1):
        row = W1a[indices[p]]
        v = values[p]
        for h in range(offsets[first], offsets[stop]):
            row[h] -= v * delta[h]


@njit(cache=True, nogil=True)
def replay_member(W1, W2, offsets, m, indices, values, p0, p1, arm, target, step, loss, act, delta):
    """One gradient step of member ``m`` on a stored example (context rows ``p0:p1``, ``arm``, ``target``)."""
    lo = offsets[m]
    hi = offsets[m + 1]
    W1a = W1[arm]
    for h in range(lo, hi):
        act[h] = 0.0
    for p in range(p0, p1):
        row = W1a[indices[p]]
        v = values[p]
        for h in range(lo, hi):
            act[h] += v * row[h]
    z = 0.0
    for h in range(lo, hi):
        s = _sigmoid(act[h])
        act[h] = s
        z += W2[arm, h] * s
    o = _sigmoid(z)
    if loss == LOSS_SQUARED:
        d_out = (o - target) * o * (1.0 - o)
    else:
        d_out = o - target
    for h in range(lo, hi):
        s = act[h]
        delta[h] = step * d_out * W2[arm, h] * s * (1.0 - s)
        W2[arm, h] -= step * d_out * s
    for p in range(p0, p1):
        row = W1a[indices[p]]
        v = values[p]
        for h in range(lo, hi):
            row[h] -= v * delta[h]


@njit(cache=True, nogil=True)
def run_committee(
    indptr,
    indices,
    values,
    labels,
    n_arms,
    n_features,
    horizon,
    start,
    drift_period,
    env_mode,
    p_hit,
    p_miss,
    p_bonus,
    hidden,
    lrs,
    loss_type,
    reset_period,
    replay_steps,
    replay_window,
    init_seed,
    run_seed,
    init_scale,
    select_mode,
    explore_mode,
    gamma,
    gamma_power,
    gamma_model,
    eta,
    alpha,
    ipw_mode,
    ipw_cap,
    nb3_update_all,
    bootstrap,
    log_every,
    selected_only=False,
    final_joint_log_weights=None,
):
    """Simulate one run and return per-interval logs.

    Stream: example ``(start + t) mod n`` at round ``t``.  The reward model is
    described in :mod:`ncb.env` (``env_mode`` 0: the classes are rotated by one
    position every ``drift_period`` rounds, as in the paper; 1: "silent" drift).

    Returns
    -------
    cum_reward, cum_regret, cum_explore : (L,) arrays at rounds ``log_every * (i + 1)``.
        ``cum_regret`` is the expected regret against the best arm of each round
        (sum of ``mean(best) - mean(played)``); ``cum_explore`` counts rounds in which
        the played arm was not the greedy arm of the final scores.
    member_hits : (L, M) per-interval number of rounds on which each member's own
        greedy arm was the right arm (a diagnostic the learner never sees).
    weight_log : (L, R, M) committee weights at each log point, R = n_arms for the
        per-arm modes and 1 otherwise.
    sel_counts : (L, M) per-interval number of rounds each member was the selected
        one (EXP3 and random-member modes).
    agg_sq_loss : (L,) cumulative squared error of the committee score of the played arm.
    member_sq_loss : (L, M) cumulative squared error of each member on the played arm.

    Extra controls: ``loss_type[m]`` (0 squared error, 1 cross-entropy) and
    ``reset_period[m]`` (0 = never; otherwise member ``m`` is re-initialised every
    ``reset_period[m]`` rounds and its committee weight is set to the smallest
    current weight).  With inverse gap weighting the exploration parameter at
    round ``t`` (counted from 1) is ``gamma * t ** gamma_power``: ``gamma_power = 0``
    gives a constant and ``0.5`` the usual anytime schedule.

    Memory: a member with ``replay_steps[m] = r > 0`` takes, after its online step, ``r``
    further gradient steps on examples (context, played arm, observed reward) drawn
    uniformly from the last ``replay_window[m]`` rounds.  Members with different windows
    trade stability against plasticity: a long window re-uses more data but keeps
    replaying rewards that a drift has made obsolete.
    """
    n = indptr.shape[0] - 1
    M = hidden.shape[0]
    offsets = np.zeros(M + 1, dtype=np.int64)
    for m in range(M):
        offsets[m + 1] = offsets[m] + hidden[m]
    H = offsets[M]

    if selected_only and select_mode != SEL_EXP3_JOINT:
        raise ValueError("Selected-only updates require a single EXP3 model draw (NB2)")
    W1, W2 = init_weights(n_arms, n_features, hidden, init_seed, init_scale)
    np.random.seed(run_seed)

    per_arm = select_mode == SEL_EXP3_PER_ARM or select_mode == SEL_EWA_PER_ARM
    R = n_arms if per_arm else 1
    marginal = ipw_mode == IPW_MARGINAL
    if marginal and (explore_mode != EXP_UNIFORM or
                     (select_mode != SEL_EXP3_JOINT and select_mode != SEL_EXP3_PER_ARM)):
        raise ValueError("Marginal propensities require epsilon-greedy NB2 or NB3")
    model_probs = np.empty((R, M))
    logw = np.zeros((R, M))
    wts = np.full((R, M), 1.0 / M)
    pm = np.empty(M)

    act = np.empty(H)
    delta = np.empty(H)
    hid = np.empty((n_arms, H))
    out = np.empty((M, n_arms))
    scores = np.empty(n_arms)
    P = np.empty(n_arms)
    steps = np.empty(M)
    drawn = np.zeros(n_arms, dtype=np.int64)
    drawn_p = np.ones(n_arms)

    L = horizon // log_every
    cum_reward = np.zeros(L)
    cum_regret = np.zeros(L)
    cum_explore = np.zeros(L)
    member_hits = np.zeros((L, M))
    weight_log = np.zeros((L, R, M))
    sel_counts = np.zeros((L, M))
    agg_sq_loss = np.zeros(L)
    member_sq_loss = np.zeros((L, M))

    tot_reward = 0.0
    tot_regret = 0.0
    tot_explore = 0.0
    tot_agg_sq = 0.0
    tot_member_sq = np.zeros(M)
    means_env = np.empty(n_arms)

    cap = 0
    for m in range(M):
        if replay_steps[m] > 0 and replay_window[m] > cap:
            cap = replay_window[m]
    if cap > horizon:
        cap = horizon
    buf_row = np.zeros(max(cap, 1), dtype=np.int64)
    buf_arm = np.zeros(max(cap, 1), dtype=np.int64)
    buf_rew = np.zeros(max(cap, 1))
    li = 0

    for t in range(horizon):
        i = (start + t) % n
        lab = arm_means(stream_label(labels, i, t), t, drift_period, n_arms, env_mode, p_hit, p_miss, p_bonus, means_env)
        p0 = indptr[i]
        p1 = indptr[i + 1]

        # ---- scheduled re-initialisation of members ---------------------------
        if t > 0:
            for m in range(M):
                if reset_period[m] > 0 and t % reset_period[m] == 0:
                    for k in range(n_arms):
                        for j in range(n_features):
                            for h in range(offsets[m], offsets[m + 1]):
                                W1[k, j, h] = (2.0 * np.random.random() - 1.0) * init_scale
                        for h in range(offsets[m], offsets[m + 1]):
                            W2[k, h] = (2.0 * np.random.random() - 1.0) * init_scale
                    for r in range(R):
                        wmin = wts[r, 0]
                        for m2 in range(1, M):
                            if wts[r, m2] < wmin:
                                wmin = wts[r, m2]
                        wts[r, m] = wmin
                        tot = 0.0
                        for m2 in range(M):
                            tot += wts[r, m2]
                        for m2 in range(M):
                            wts[r, m2] /= tot
                            logw[r, m2] = math.log(wts[r, m2])

        forward_all(W1, W2, offsets, indices, values, p0, p1, act, hid, out)

        # ---- diagnostic: would each member alone have been right? ----------
        if li < L:
            for m in range(M):
                bm = 0
                for k in range(1, n_arms):
                    if out[m, k] > out[m, bm]:
                        bm = k
                if bm == lab:
                    member_hits[li, m] += 1.0

        # ---- committee scores ------------------------------------------------
        m_sel = -1
        if select_mode == SEL_EXP3_JOINT:
            _softmax_from_log(logw[0], pm, M)
            for m in range(M):
                pm[m] = (1.0 - gamma_model) * pm[m] + gamma_model / M
                if marginal:
                    model_probs[0, m] = pm[m]
            m_sel = _sample(pm, M)
            drawn_p[0] = pm[m_sel]
            for k in range(n_arms):
                scores[k] = out[m_sel, k]
        elif select_mode == SEL_EXP3_PER_ARM:
            for k in range(n_arms):
                _softmax_from_log(logw[k], pm, M)
                for m in range(M):
                    pm[m] = (1.0 - gamma_model) * pm[m] + gamma_model / M
                    if marginal:
                        model_probs[k, m] = pm[m]
                mk = _sample(pm, M)
                drawn[k] = mk
                drawn_p[k] = pm[mk]
                scores[k] = out[mk, k]
        elif select_mode == SEL_EWA_JOINT or select_mode == SEL_EXP4:
            for k in range(n_arms):
                z = 0.0
                for m in range(M):
                    z += wts[0, m] * out[m, k]
                scores[k] = z
        elif select_mode == SEL_EWA_PER_ARM:
            for k in range(n_arms):
                z = 0.0
                for m in range(M):
                    z += wts[k, m] * out[m, k]
                scores[k] = z
        elif select_mode == SEL_UNIFORM_AVG:
            for k in range(n_arms):
                z = 0.0
                for m in range(M):
                    z += out[m, k]
                scores[k] = z / M
        else:  # a single member supplies all arm scores
            if select_mode == SEL_EWA_SAMPLE:
                m_sel = _sample(wts[0], M)
            else:
                m_sel = np.random.randint(0, M)
            for k in range(n_arms):
                scores[k] = out[m_sel, k]

        # ---- action distribution --------------------------------------------
        if explore_mode == EXP_IGW:
            g_t = gamma
            if gamma_power != 0.0:
                g_t = gamma * (t + 1.0) ** gamma_power
            best = igw_distribution(scores, g_t, P, n_arms)
        else:
            best = 0
            for k in range(1, n_arms):
                if scores[k] > scores[best]:
                    best = k
            for k in range(n_arms):
                P[k] = gamma / n_arms
            P[best] += 1.0 - gamma
        arm = _sample(P, n_arms)
        update_probability = P[arm]
        if marginal:
            update_probability = marginal_action_probability(out, model_probs, arm, gamma, select_mode)

        # ---- feedback ---------------------------------------------------------
        reward = draw_reward(means_env[arm])
        record_reward(labels, t, reward)
        tot_reward += reward
        tot_regret += means_env[lab] - means_env[arm]
        if arm != best:
            tot_explore += 1.0
        e_agg = scores[arm] - reward
        tot_agg_sq += e_agg * e_agg
        for m in range(M):
            e = out[m, arm] - reward
            tot_member_sq[m] += e * e

        # ---- committee weight updates (use predictions made before learning) ---
        if select_mode == SEL_EXP3_JOINT:
            logw[0, m_sel] += gamma_model * reward / (drawn_p[0] * M)
            if li < L:
                sel_counts[li, m_sel] += 1.0
        elif select_mode == SEL_EXP3_PER_ARM:
            if nb3_update_all:
                for k in range(n_arms):
                    logw[k, drawn[k]] += gamma_model * reward / (drawn_p[k] * M)
            else:
                logw[arm, drawn[arm]] += gamma_model * reward / (drawn_p[arm] * M)
            if li < L:
                sel_counts[li, drawn[arm]] += 1.0
        elif select_mode in (SEL_EWA_JOINT, SEL_EWA_PER_ARM, SEL_EWA_SAMPLE):
            if select_mode == SEL_EWA_SAMPLE and li < L:
                sel_counts[li, m_sel] += 1.0
            r = arm if select_mode == SEL_EWA_PER_ARM else 0
            for m in range(M):
                e = out[m, arm] - reward
                logw[r, m] -= eta * e * e
            _softmax_from_log(logw[r], pm, M)
            for m in range(M):
                w = (1.0 - alpha) * pm[m] + alpha / M
                wts[r, m] = w
                # At alpha=0 retain cumulative log likelihoods. Tiny probabilities
                # can underflow, then recover when losses change after drift.
                if alpha > 0.0:
                    logw[r, m] = math.log(w)
        elif select_mode == SEL_EXP4:
            # every member whose greedy arm is the played arm is credited (importance weighted)
            for m in range(M):
                bm = 0
                for k in range(1, n_arms):
                    if out[m, k] > out[m, bm]:
                        bm = k
                if bm == arm:
                    logw[0, m] += eta * reward / P[arm]
            _softmax_from_log(logw[0], pm, M)
            for m in range(M):
                w = (1.0 - alpha) * pm[m] + alpha / M
                wts[0, m] = w
                logw[0, m] = math.log(w)
        elif select_mode == SEL_RANDOM_MEMBER:
            if li < L:
                sel_counts[li, m_sel] += 1.0

        # ---- learning step on the played arm, for every member ------------------
        mult = 1.0
        if ipw_mode == IPW_LITERAL or marginal:
            mult = 1.0 / update_probability
            if mult > ipw_cap:
                mult = ipw_cap
        for m in range(M):
            steps[m] = lrs[m] * mult
            if bootstrap:
                steps[m] *= np.random.poisson(1.0)
        if ipw_mode == IPW_PRINTED_DRAWN or ipw_mode == IPW_PRINTED_PER_MODEL:
            printed_steps(out, arm, best, gamma, ipw_mode, lrs, steps)
        trained_member = m_sel if selected_only else -1
        backward_arm(W1, W2, offsets, indices, values, p0, p1, hid, out, arm, reward,
                     steps, loss_type, delta, trained_member)

        # ---- experience replay (members with a memory) ------------------------------------
        if cap > 0:
            pos = t % cap
            buf_row[pos] = i
            buf_arm[pos] = arm
            buf_rew[pos] = reward
            for m in range(M):
                if selected_only and m != m_sel:
                    continue
                rs = replay_steps[m]
                if rs > 0:
                    avail = replay_window[m]
                    if avail > t + 1:
                        avail = t + 1
                    if avail > cap:
                        avail = cap
                    for _ in range(rs):
                        back = int(np.random.random() * avail)
                        q = (t - back) % cap
                        ii = buf_row[q]
                        replay_member(W1, W2, offsets, m, indices, values, indptr[ii], indptr[ii + 1],
                                      buf_arm[q], buf_rew[q], lrs[m], loss_type[m], act, delta)

        # ---- logging --------------------------------------------------------------
        if (t + 1) % log_every == 0 and li < L:
            cum_reward[li] = tot_reward
            cum_regret[li] = tot_regret
            cum_explore[li] = tot_explore
            agg_sq_loss[li] = tot_agg_sq
            for m in range(M):
                member_sq_loss[li, m] = tot_member_sq[m]
            if select_mode == SEL_EXP3_JOINT or select_mode == SEL_EXP3_PER_ARM:
                for r in range(R):
                    _softmax_from_log(logw[r], pm, M)
                    for m in range(M):
                        weight_log[li, r, m] = pm[m]
            else:
                for r in range(R):
                    for m in range(M):
                        weight_log[li, r, m] = wts[r, m]
            li += 1

    if final_joint_log_weights is not None:
        final_joint_log_weights[:] = logw[0]
    return cum_reward, cum_regret, cum_explore, member_hits, weight_log, sel_counts, agg_sq_loss, member_sq_loss
