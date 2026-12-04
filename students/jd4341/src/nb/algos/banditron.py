"""Banditron (Kakade, Shalev-Shwartz & Tewari, 2008): a perceptron per arm with gamma-greedy exploration."""
import numpy as np

from nb.algos.policy import egreedy


class Banditron:
    def __init__(self, n_arms, n_features, gamma, rng):
        self.W = np.zeros((n_arms, n_features))
        self.n_arms = n_arms
        self.gamma = gamma
        self.rng = rng

    def act(self, x):
        self.greedy = int(np.argmax(self.W[:, x].sum(axis=1)))
        arm, self.p = egreedy(self.rng, self.greedy, self.n_arms, self.gamma)
        return arm

    def update(self, x, arm, reward):
        self.W[arm, x] += reward / self.p
        self.W[self.greedy, x] -= 1.0
