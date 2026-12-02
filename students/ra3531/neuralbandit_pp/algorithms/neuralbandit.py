"""The original NeuralBandit algorithms (Allesiardo, Feraud & Bouneffouf, 2014), as reproduced in Part 1.
NB1 - one small sigmoid network per arm predicts "will this arm be right?", epsilon-greedy play.
NB2 - a committee of 15 such networks (5 hidden sizes x 3 learning rates), one EXP3 picks the model for all arms.
NB3 - the same committee, but one EXP3 per arm.

`run_nb1` also implements the first three steps of the improvement "ladder" on top of the unchanged NB1 networks:
a smaller importance-weight cap, the latent label map (nonstationary/latent_map.py) and replay."""

import numpy as np
from numba import njit
from ..data import K, true_label
from ..nonstationary.latent_map import map_init, map_choose_thompson, map_update, map_latent_label, map_best

CMAX = 100                 # largest hidden layer in the committee


@njit(cache=True)
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-min(max(z, -30.0), 30.0)))          # clipped for numerical safety

"""Output of model m's network for arm k on context x (x = list of active feature indices),
the hidden activations are stored in h (needed for the gradient)"""
@njit(cache=True)
def predict(W1, w2, m, k, x, C, h):
    out = 0.0
    for c in range(C):
        s = 0.0
        for j in x:
            s += W1[m, k, j, c]
        h[c] = sigmoid(s)
        out += w2[m, k, c] * h[c]
    return sigmoid(out)

"""One gradient step on (reward - output)^2 for model m, arm k, scaled by the importance weight 1/P
(capped at `wcap`), `flat` keeps a small gradient when the output sigmoid saturates"""
@njit(cache=True)
def learn(W1, w2, m, k, x, C, lr, reward, P, h, wcap, flat):
    o = predict(W1, w2, m, k, x, C, h)
    delta = (reward - o) * (o * (1.0 - o) + flat) * min(1.0 / P, wcap)
    for c in range(C):
        delta_h = delta * w2[m, k, c] * h[c] * (1.0 - h[c])
        w2[m, k, c] += lr * delta * h[c]
        for j in x:
            W1[m, k, j, c] += lr * delta_h

"""EXP3: sample a model with probability proportional to its weight, plus uniform exploration"""
@njit(cache=True)
def pick_model(log_w, gamma_m):
    p = np.exp(log_w - log_w.max())
    p = (1.0 - gamma_m) * p / p.sum() + gamma_m / len(log_w)
    return min(np.searchsorted(np.cumsum(p), np.random.random()), len(p) - 1), p

"""NB2 (mode=2) or NB3 (mode=3): returns (reward per step, held-out accuracy, held-out predictions),
`decay` shrinks the learning rates as 1/(1 + decay*t) (my reproduction uses 1e-6 for NB2, 0 for NB3),
held-out prediction uses, for each arm, the committee member with the largest EXP3 weight"""
@njit(cache=True)
def run_committee(mode, idx, labels, T, drift_every, n_features, hidden, lrs, seed, gamma, gamma_m, wcap, flat, decay,
                  hidx, hlab):
    np.random.seed(seed)
    M = len(lrs)
    W1 = np.random.random((M, K, n_features, CMAX)) - 0.5
    w2 = np.random.random((M, K, CMAX)) - 0.5
    h = np.empty(CMAX)
    log_w = np.zeros((K, M)); probs = np.ones((K, M)) / M
    chosen = np.zeros(K, np.int64); scores = np.empty(K)
    rewards = np.zeros(T, np.uint8)
    for t in range(T):
        i = t % len(idx)
        x, y = idx[i], true_label(labels[i], t, drift_every)
        if mode == 2:
            m, p = pick_model(log_w[0], gamma_m)
            chosen[:] = m; probs[0] = p
        else:
            for k in range(K):
                chosen[k], probs[k] = pick_model(log_w[k], gamma_m)
        for k in range(K):
            scores[k] = predict(W1, w2, chosen[k], k, x, hidden[chosen[k]], h)
        best = np.argmax(scores)
        arm = np.random.randint(K) if np.random.random() < gamma else best
        reward = 1.0 if arm == y else 0.0
        P = (1.0 - gamma) * (arm == best) + gamma / K
        sc_lr = 1.0 / (1.0 + decay * t)
        if mode == 2:
            learn(W1, w2, chosen[0], arm, x, hidden[chosen[0]], lrs[chosen[0]] * sc_lr, reward, P, h, wcap, flat)
        else:
            for m in range(M):
                learn(W1, w2, m, arm, x, hidden[m], lrs[m] * sc_lr, reward, P, h, wcap, flat)
        row = 0 if mode == 2 else arm
        log_w[row, chosen[arm]] += gamma_m * reward / (probs[row, chosen[arm]] * M)
        rewards[t] = reward
    correct = 0
    hpred = np.zeros(len(hidx), np.int64)                   # held-out predictions (for per-class scores)
    for q in range(len(hidx)):
        for k in range(K):
            m = np.argmax(log_w[0]) if mode == 2 else np.argmax(log_w[k])
            scores[k] = predict(W1, w2, m, k, hidx[q], hidden[m], h)
        hpred[q] = np.argmax(scores)
        if hpred[q] == true_label(hlab[q], T - 1, drift_every):
            correct += 1
    return rewards, correct / max(len(hidx), 1), hpred

"""NB1 plus the first ladder steps, returns (reward per step, held-out accuracy, held-out predictions),
wcap - cap on the importance weight 1/P (paper setting in my reproduction: 30, ladder: 3)
use_map - 1 = play through the latent label map (Thompson sampling) and train in latent labels
n_replay - extra updates per step on stored past rounds (0 = off)"""
@njit(cache=True)
def run_nb1(idx, labels, T, drift_every, n_features, C, lr, seed, gamma, wcap, flat, use_map, disc, n_replay,
            hidx, hlab):
    np.random.seed(seed)
    W1 = np.random.random((1, K, n_features, CMAX)) - 0.5
    w2 = np.random.random((1, K, CMAX)) - 0.5
    h = np.empty(CMAX); sc = np.empty(K)
    S, F = map_init(0.0)
    BUF = 500000
    bi = np.zeros(BUF, np.int64); bl = np.zeros(BUF, np.int64); br = np.zeros(BUF); bp = np.ones(BUF); nb = 0
    rewards = np.zeros(T, np.uint8)
    for t in range(T):
        i = t % len(idx)
        x, y = idx[i], true_label(labels[i], t, drift_every)
        for k in range(K):
            sc[k] = predict(W1, w2, 0, k, x, C, h)
        g = np.argmax(sc)                                   # the network's answer, in its latent labels
        a_play = map_choose_thompson(S, F, g) if use_map == 1 else g
        a = a_play; explored = False
        if np.random.random() < gamma:
            a = np.random.randint(K); explored = True
        r = 1.0 if a == y else 0.0
        P = gamma / K if (explored and a != a_play) else (1.0 - gamma + gamma / K)
        ell = a                                             # the label the network is trained on
        if use_map == 1:
            map_update(S, F, g, a, r, disc)
            ell = map_latent_label(S, F, a)
        learn(W1, w2, 0, ell, x, C, lr, r, P, h, wcap, flat)
        if n_replay > 0:
            j = t % BUF; bi[j] = i; bl[j] = ell; br[j] = r; bp[j] = P
            if nb < BUF: nb += 1
            for _ in range(n_replay):
                q = np.random.randint(nb)
                learn(W1, w2, 0, bl[q], idx[bi[q]], C, lr, br[q], bp[q], h, wcap, flat)
        rewards[t] = r
    correct = 0
    hpred = np.zeros(len(hidx), np.int64)                   # held-out predictions (for per-class scores)
    for q in range(len(hidx)):
        for k in range(K):
            sc[k] = predict(W1, w2, 0, k, hidx[q], C, h)
        g = np.argmax(sc)
        act = map_best(S, F, g) if use_map == 1 else g
        hpred[q] = act
        if act == true_label(hlab[q], T - 1, drift_every):
            correct += 1
    return rewards, correct / max(len(hidx), 1), hpred
