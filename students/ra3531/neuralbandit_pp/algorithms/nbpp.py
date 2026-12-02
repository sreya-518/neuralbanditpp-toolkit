"""NeuralBandit++ learner (algorithms/): shared-trunk network + latent label map + optional replay.

One round:
  1. the network gives probabilities p over its latent labels, g = argmax p is its answer;
  2. the latent map translates g into an arm (identity unless labels have drifted);
  3. epsilon-greedy exploration (schedule from exploration/schedules.py);
  4. the reward is observed, the map is updated, the network is trained on the latent label of the played arm.
Held-out accuracy at the end: the final network + map are applied to rows never used for training.
"""
import numpy as np
from numba import njit
from ..data import K, true_label
from ..models.shared_trunk import init_params, forward, update
from ..exploration.schedules import linear_schedule, play_probability
from ..nonstationary.latent_map import map_init, map_choose_thompson, map_update, map_latent_label, map_best

"""drift_kind 0: label rotation (handled in true_label, context unchanged).
drift_kind 1: feature drift - the meaning of the features changes (each phase shifts every active index by 13),
this is NOT a relabelling, so a label map cannot fix it (used to show the method's limit)."""
@njit(cache=True)
def drifted_context(x, t, drift_every, drift_kind, n_features):
    if drift_kind == 1 and drift_every > 0:
        return (x.astype(np.int64) + 13 * (t // drift_every)) % n_features
    return x.astype(np.int64)

"""Returns (reward per step, held-out accuracy, held-out predictions)"""
@njit(cache=True)
def run_nbpp(idx, labels, T, drift_every, drift_kind, n_features, H, lr0, decay, wcap, g0, g1, ls, comp,
             use_map, disc, n_replay, seed, hidx, hlab):
    np.random.seed(seed)
    W1, b1, W3, b3 = init_params(n_features, H)
    h = np.empty(H); p = np.empty(K); dh = np.empty(H)
    S, F = map_init(0.0)
    BUF = 500000
    bi = np.zeros(BUF, np.int64); bt = np.zeros(BUF, np.int64); bl = np.zeros(BUF, np.int64)
    br = np.zeros(BUF); bp = np.ones(BUF); nb = 0
    rewards = np.zeros(T, np.uint8)
    for t in range(T):
        lr = lr0 / (1.0 + decay * t)
        gamma = linear_schedule(t, g0, g1, 500000.0)
        i = t % len(idx)
        x = drifted_context(idx[i], t, drift_every, drift_kind, n_features)
        y = true_label(labels[i], t, drift_every) if drift_kind == 0 else labels[i]
        forward(x, W1, b1, W3, b3, h, p)
        g = np.argmax(p)
        a_play = map_choose_thompson(S, F, g) if use_map == 1 else g
        a = a_play; explored = False
        if np.random.random() < gamma:
            a = np.random.randint(K); explored = True
        r = 1.0 if a == y else 0.0
        P = play_probability(explored, a, a_play, gamma)
        ell = a
        if use_map == 1:
            map_update(S, F, g, a, r, disc)
            ell = map_latent_label(S, F, a)
        update(x, ell, r, P, lr, wcap, ls, comp, W1, b1, W3, b3, h, p, dh)
        if n_replay > 0:                                     # replay stored rounds (stored in latent labels)
            j = t % BUF; bi[j] = i; bt[j] = t; bl[j] = ell; br[j] = r; bp[j] = P
            if nb < BUF: nb += 1
            for _ in range(n_replay):
                q = np.random.randint(nb)
                xq = drifted_context(idx[bi[q]], bt[q], drift_every, drift_kind, n_features)
                update(xq, bl[q], br[q], bp[q], lr, wcap, ls, comp, W1, b1, W3, b3, h, p, dh)
        rewards[t] = r
    correct = 0
    hpred = np.zeros(len(hidx), np.int64)                   # held-out predictions (for per-class scores)
    for q in range(len(hidx)):
        xh = drifted_context(hidx[q], T - 1, drift_every, drift_kind, n_features)
        forward(xh, W1, b1, W3, b3, h, p)
        g = np.argmax(p)
        act = map_best(S, F, g) if use_map == 1 else g
        hpred[q] = act
        yt = true_label(hlab[q], T - 1, drift_every) if drift_kind == 0 else hlab[q]
        if act == yt:
            correct += 1
    return rewards, correct / max(len(hidx), 1), hpred
