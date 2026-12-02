"""EXP3 committees for the cached math routing experiment (Algorithms 2–3)."""
from pathlib import Path
import sys

import numpy as np

STAGE2 = (Path(__file__).resolve().parents[2] / 'original' / 'NeuralBandit_Final_Project'
          / '02_Stage2_Baselines')
sys.path.insert(0, str(STAGE2))
from neuralbandit.agents import NeuralBandit1


class NeuralCommittee:
    def __init__(self, family, features, actions, members, gamma, epsilon, seed):
        if family not in ('NB2', 'NB3'):
            raise ValueError('family must be NB2 or NB3')
        self.family = family
        self.actions = actions
        self.epsilon = epsilon
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.networks = [
            NeuralBandit1(features, actions, hidden_size=width, learning_rate=lr,
                          epsilon=epsilon, seed=seed + 1000 * (index + 1))
            for index, (width, lr) in enumerate(members)
        ]
        selectors = 1 if family == 'NB2' else actions
        self.log_weights = np.zeros((selectors, len(members)))
        self.pending = None

    def _model_probabilities(self):
        weights = np.exp(self.log_weights - self.log_weights.max(axis=1, keepdims=True))
        return (1 - self.gamma) * weights / weights.sum(axis=1, keepdims=True) + self.gamma / len(self.networks)

    def _greedy(self, context, members):
        if self.family == 'NB2':
            return int(np.argmax(self.networks[members[0]].predict(context)))
        scores = np.empty(self.actions)
        for member in np.unique(members):
            mask = members == member
            scores[mask] = self.networks[member].predict(context)[mask]
        return int(np.argmax(scores))

    def select(self, context):
        if self.pending is not None:
            raise RuntimeError('The previous action is awaiting feedback')
        mixture = self._model_probabilities()
        members = np.array([self.rng.choice(len(row), p=row) for row in mixture])
        greedy = self._greedy(context, members)
        probabilities = np.full(self.actions, self.epsilon / self.actions)
        probabilities[greedy] += 1 - self.epsilon
        action = int(self.rng.choice(self.actions, p=probabilities))
        propensity = float(probabilities[action])
        self.pending = (members, mixture[np.arange(len(members)), members], action, propensity)
        return action, propensity

    def update(self, context, action, reward, propensity):
        if self.pending is None:
            raise RuntimeError('A sampled action is required before feedback')
        members, model_probs, expected_action, expected_propensity = self.pending
        if action != expected_action or propensity != expected_propensity:
            raise ValueError('Feedback must correspond to the executed action')
        for learner in self.networks:
            learner.update(context, action, reward, propensity)
        self.log_weights[np.arange(len(members)), members] += (
            self.gamma * reward / (len(self.networks) * model_probs)
        )
        self.pending = None

    def frozen_actions(self, contexts):
        if self.pending is not None:
            raise RuntimeError('Cannot freeze in the middle of an interaction')
        members = np.argmax(self.log_weights, axis=1)
        return np.array([self._greedy(row, members) for row in contexts], dtype=np.int8)
