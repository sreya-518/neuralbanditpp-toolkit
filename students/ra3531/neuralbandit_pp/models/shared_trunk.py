"""The NeuralBandit++ network (models/).

NeuralBandit1 trains 7 separate small networks, one per arm, each predicting "is this arm right?".
They share nothing, so what one arm learns about the terrain is not available to the others.

The network has ONE shared hidden layer (ReLU) and a softmax output over the 7 arms:
hidden = relu(b1 + sum of W1 rows of the active inputs) (inputs are sparse 0/1)
p = softmax(b3 + W3 @ hidden) (a probability for every arm)

Learning from bandit feedback with a "complementary-label" loss:
Success (the played arm a was right): the true label is a -> push p towards one-hot(a) (with a little label smoothing, `ls`, which regularises).
Failure (a was wrong): we only know the label is NOT a -> push p[a] to 0 and spread its probability
over the other arms in proportion to their current probabilities (target p[k] / (1 - p[a])).
So a wrong answer still teaches the network something about all arms, not only about arm a.
Every update is scaled by the importance weight min(1/P, wcap). A small cap (3) matters, with the paper's cap the rare exploration rounds produce huge, destabilising steps."""

import numpy as np
from numba import njit
from ..data import K

@njit(cache=True)
def init_params(n_features, H):
    W1 = (np.random.random((n_features, H)) - 0.5) * 0.5
    b1 = np.zeros(H)
    W3 = (np.random.random((K, H)) - 0.5) * (2.0 / np.sqrt(H))
    b3 = np.zeros(K)
    return W1, b1, W3, b3

"""Fills h (hidden activations) and p (arm probabilities) for the context x (active feature indices)"""
@njit(cache=True)
def forward(x, W1, b1, W3, b3, h, p):
    H = len(b1)
    for c in range(H):
        s = b1[c]
        for j in x:
            s += W1[j, c]
        h[c] = s if s > 0.0 else 0.0
    mx = -1e30
    for k in range(K):
        s = b3[k]
        for c in range(H):
            s += W3[k, c] * h[c]
        p[k] = s
        if s > mx:
            mx = s
    tot = 0.0
    for k in range(K):
        p[k] = np.exp(p[k] - mx); tot += p[k]
    if not (tot > 0.0):                     # the weights have diverged (only happens in two ablations)
        for k in range(K):                  # fall back to a uniform guess instead of dividing by zero
            p[k] = 1.0 / K
        return
    for k in range(K):
        p[k] /= tot

"""One SGD step for 'arm a gave reward r (played with probability P)',
comp=1: complementary-label loss, comp=0 (ablation): a failure only pushes p[a] down, without spreading its probability over the other arms."""
@njit(cache=True)
def update(x, a, r, P, lr, wcap, ls, comp, W1, b1, W3, b3, h, p, dh):
    forward(x, W1, b1, W3, b3, h, p)
    H = len(b1)
    w = min(1.0 / P, wcap)                                   # capped importance weight
    for c in range(H):
        dh[c] = 0.0
    rest = max(1.0 - p[a], 1e-6)
    for k in range(K):
        if r == 1.0:
            target = (1.0 if k == a else 0.0) * (1.0 - ls) + ls / K
        else:
            if comp == 1:
                target = 0.0 if k == a else p[k] / rest
            else:
                target = 0.0 if k == a else p[k]
        d = (target - p[k]) * w                              # softmax + cross-entropy gradient
        for c in range(H):
            dh[c] += d * W3[k, c]
            W3[k, c] += lr * d * h[c]
        b3[k] += lr * d
    for c in range(H):                                       # back-propagate through the ReLU
        g = dh[c] if h[c] > 0.0 else 0.0
        if g != 0.0:
            b1[c] += lr * g
            for j in x:                                      # only active inputs have a gradient
                W1[j, c] += lr * g
