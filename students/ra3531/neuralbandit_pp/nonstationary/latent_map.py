"""Latent label map - the fix for label drift (nonstationary/).

Idea: a network's outputs are only names. If the environment renames its classes (the paper's drift rotates
all labels every 500k steps), the network's knowledge is still correct, only the names are wrong. Relearning
the whole network takes ~50k steps, but relearning a 7x7 table of names takes a few thousand.

So the network works in a stable "latent" label space, and a small table translates latent labels to the arms currently played:
S[g, a], F[g, a] = (discounted) number of successes / failures when the network said g and arm a was played.
to play: for the network's answer g, choose the arm a with the best success rate in row g (Thompson sampling, or an optimistic UCB rule - both below).
to learn: after playing arm a, the network is trained on the latent label whose row maps best to a (map_latent_label), so it keeps learning in its own, stable label space.
Counts are multiplied by `disc` (e.g. 0.999) after each update so the table can follow a change.
At the start the table is the identity (strong prior on the diagonal), no drift = no change."""

import numpy as np
from numba import njit
from ..data import K

"""Identity prior: 2 pseudo-successes on the diagonal, optional pseudo-failures off the diagonal"""
@njit(cache=True)
def map_init(off_diag_prior):
    S = np.zeros((K, K)); F = np.zeros((K, K))
    for g in range(K):
        S[g, g] = 2.0
        for a in range(K):
            if a != g:
                F[g, a] = off_diag_prior
    return S, F

"""Arm to play for latent label g: sample each success rate from its Beta posterior, take the best"""
@njit(cache=True)
def map_choose_thompson(S, F, g):
    best = -1.0; a_play = g
    for a in range(K):
        th = np.random.beta(S[g, a] + 1.0, F[g, a] + 1.0)
        if th > best:
            best = th; a_play = a
    return a_play

"""Arm to play for latent label g: mean success rate + c * exploration bonus (optimism under uncertainty),
unlike Thompson sampling it never deviates from a clearly good mapping, so it costs nothing without drift"""
@njit(cache=True)
def map_choose_ucb(S, F, g, c):
    n_row = 0.0
    for a in range(K):
        n_row += S[g, a] + F[g, a]
    best = -1.0; a_play = g
    for a in range(K):
        n = S[g, a] + F[g, a]
        v = S[g, a] / (n + 1.0) + c * np.sqrt(np.log(1.0 + n_row) / (1.0 + n))
        if v > best:
            best = v; a_play = a
    return a_play

"""Record that latent label g was played as arm a with reward r, discount row g"""
@njit(cache=True)
def map_update(S, F, g, a, r, disc):
    S[g, a] += r; F[g, a] += 1.0 - r
    for b in range(K):
        S[g, b] *= disc; F[g, b] *= disc

"""Latent label whose row currently maps best to arm a (column-wise best success rate)"""
@njit(cache=True)
def map_latent_label(S, F, a):
    best = -1.0; ell = a
    for g in range(K):
        m = S[g, a] / (S[g, a] + F[g, a] + 1.0)
        if m > best:
            best = m; ell = g
    return ell

"""Greedy translation of latent label g (used for held-out evaluation)"""
@njit(cache=True)
def map_best(S, F, g):
    best = -1.0; act = g
    for a in range(K):
        m = S[g, a] / (S[g, a] + F[g, a] + 1.0)
        if m > best:
            best = m; act = a
    return act
