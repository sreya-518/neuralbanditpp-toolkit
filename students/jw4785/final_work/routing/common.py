"""Paths and data shared by the validation freeze and final evaluator."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / 'original' / 'NeuralBandit_Final_Project'
STAGE1 = PROJECT / '01_Stage1_Data_Audit'
STAGE2 = PROJECT / '02_Stage2_Baselines'
RESULTS = HERE / 'results'
sys.path.insert(0, str(STAGE2))

from neuralbandit.agents import LinUCB, NeuralBandit1
from neuralbandit.data import load_router_data
from neuralbandit.environment import CachedBanditEnvironment, bounded_reward
from neuralbandit.experiment import state_hash
from neuralbandit.features import QuestionFeatures


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sets():
    config, sets = load_router_data(STAGE2 / 'data')
    with np.load(STAGE2 / 'data/router_features.npz', allow_pickle=False) as arrays:
        for split, ds in sets.items():
            if arrays['ids_' + split].tolist() != ds['ids']:
                raise ValueError('Feature IDs do not match feedback rows')
            ds['X'] = arrays['X_' + split].copy()
    return config, sets


def holdout_contexts():
    with (STAGE1 / 'data/learner_contexts.jsonl').open() as f:
        rows = [q for line in f if (q := json.loads(line))['split'] == 'test']
    return sorted(rows, key=lambda q: q['sample_id'])


class CostAwareNB1(NeuralBandit1):
    """Cost-only changes to the exploratory distribution; greedy network is unchanged."""
    def __init__(self, n_features, n_actions, *, cost_settings, **kwargs):
        super().__init__(n_features, n_actions, **kwargs)
        self.beta = cost_settings['beta']
        self.floor_fraction = cost_settings['uniform_fraction']
        self.counts = np.full(n_actions, float(cost_settings['prior_count']))
        self.cost_sums = self.counts * cost_settings['prior_mean_clipped_cost']

    def observe_selected_cost(self, action, scaled_cost):
        if not np.isfinite(scaled_cost) or not 0 <= scaled_cost <= 1:
            raise ValueError('A selected normalized cost must be in [0,1]')
        self.counts[action] += 1
        self.cost_sums[action] += scaled_cost

    def probabilities(self, x, explore=True):
        if not explore:
            return super().probabilities(x, explore=False)
        rates = np.exp(-self.beta * self.cost_sums / self.counts)
        exploration = (1 - self.floor_fraction) * rates / rates.sum() + self.floor_fraction / self.n_actions
        probabilities = self.epsilon * exploration
        probabilities[np.argmax(self.predict(x))] += 1 - self.epsilon
        return probabilities

    def state_dict(self):
        return dict(super().state_dict(), cost_sums=self.cost_sums.copy(),
                    cost_counts=self.counts.copy(), beta=self.beta,
                    floor_fraction=self.floor_fraction)


def train_policy(agent, ds, penalty, cap, seed):
    order = np.random.default_rng(10000 + seed).permutation(len(ds['ids']))
    env = CachedBanditEnvironment(ds['X'], ds['ids'], ds['matches'], ds['costs'],
                                  penalty=penalty, cost_cap=cap, order=order)
    observed_matches, observed_cost, observed_reward = 0, 0., 0.
    for _ in order:
        obs = env.next_context()
        action, propensity = agent.select(obs.x)
        feedback = env.step(action)
        agent.update(obs.x, action, feedback.reward, propensity)
        if isinstance(agent, CostAwareNB1):
            agent.observe_selected_cost(action, min(feedback.historical_cost_usd / cap, 1))
        observed_matches += feedback.numeric_match
        observed_reward += feedback.reward
        observed_cost += feedback.historical_cost_usd
    n = len(order)
    return dict(online_match=observed_matches/n, online_cost_per_1000=1000*observed_cost/n,
                online_utility=observed_reward/n)


def frozen_actions(agent, xs):
    before = state_hash(agent)
    actions = np.array([np.argmax(agent.probabilities(x, explore=False)) for x in xs], dtype=np.int8)
    if state_hash(agent) != before:
        raise RuntimeError('Frozen inference changed policy state')
    return actions


def optimal_validation_mixture(costs, matches, budget):
    """A linear program over one budget and the probability simplex has <=2 active arms."""
    costs, matches = np.asarray(costs), np.asarray(matches)
    eye = np.eye(len(costs))
    candidates = [w for w in eye if w @ costs <= budget + 1e-12]
    for a in range(len(costs)):
        for b in range(a):
            if min(costs[a], costs[b]) <= budget <= max(costs[a], costs[b]) and costs[a] != costs[b]:
                p = (budget - costs[b]) / (costs[a] - costs[b])
                candidates.append(p * eye[a] + (1-p) * eye[b])
    if not candidates:
        return eye[np.argmin(costs)], False
    return max(candidates, key=lambda w: (w @ matches, -w @ costs)), True


def tag(family, penalty):
    return f'{family}_L{penalty:g}'.replace('.', 'p')
