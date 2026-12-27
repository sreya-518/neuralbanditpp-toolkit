"""Baselines for the NeuralBandit drift experiments.

Every baseline sees exactly what NeuralBandit sees: the same contexts, the same data order
for a given seed, the same label-rotation drift, bandit feedback (only the reward of the
played action), and the same CSV output, so the analysis report can include them directly.

Algorithms (--algo):
  random            uniformly random actions (expected reward 1/K)
  majority_oracle   always plays the action that is correct for the most common class under
                    the CURRENT drift. It is not a learning algorithm: it knows the class
                    frequencies and the drift schedule, so it shows what a context-free
                    policy that adapts perfectly would earn (the largest-class share).
  windowed_greedy   context-free epsilon-greedy bandit that estimates each action's mean
                    reward over the last --window steps. It is the learnable version of
                    the majority-class reference: it can follow the drift but ignores contexts.
  linucb            disjoint LinUCB (a linear model per action with an upper-confidence
                    bonus), the standard contextual-bandit baseline. Stationary.
  linucb_window     LinUCB that only uses the last --window steps of data (old observations
                    are removed), a simple non-stationary variant.

Usage:
    python baselines.py --dataset covertype --algo linucb --steps 100000 --drift-every 5000 \
        --seed 123 --output results/covertype/baseline_linucb_seed123.csv
"""
import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np

from neuralbandit3_improvingactivation import load_data, drifted_label


# ----------------------------------------------------------------------------
# Policies. Each has select(x, iteration, rng) -> action and update(action, x, reward).
# ----------------------------------------------------------------------------

class RandomPolicy:
    def __init__(self, num_actions, **_):
        self.k = num_actions

    def select(self, x, iteration, rng):
        return int(rng.integers(self.k))

    def update(self, action, x, reward):
        pass


class MajorityOracle:
    def __init__(self, num_actions, majority_label, drift_every, **_):
        self.k, self.majority, self.drift_every = num_actions, majority_label, drift_every

    def select(self, x, iteration, rng):
        # the action that is correct for the majority class under the current drift
        return drifted_label(self.majority, iteration, self.drift_every, self.k)

    def update(self, action, x, reward):
        pass


class WindowedGreedy:
    def __init__(self, num_actions, window, epsilon, **_):
        self.k, self.window, self.epsilon = num_actions, window, epsilon
        self.sums = np.zeros(num_actions)
        self.counts = np.zeros(num_actions)
        self.history = deque()

    def select(self, x, iteration, rng):
        if rng.random() < self.epsilon:
            return int(rng.integers(self.k))
        # actions without data in the window are treated optimistically (mean 1)
        means = np.where(self.counts > 0, self.sums / np.maximum(self.counts, 1), 1.0)
        return int(np.argmax(means + 1e-9 * rng.random(self.k)))   # random tie-breaking

    def update(self, action, x, reward):
        self.history.append((action, reward))
        self.sums[action] += reward
        self.counts[action] += 1
        if len(self.history) > self.window:
            old_action, old_reward = self.history.popleft()
            self.sums[old_action] -= old_reward
            self.counts[old_action] -= 1


class LinUCB:
    """Disjoint LinUCB. Keeps the inverse of A_k = reg*I + sum x x^T for every action."""

    def __init__(self, num_actions, dim, alpha, reg, window=None, **_):
        self.k, self.alpha, self.window = num_actions, alpha, window
        self.a_inv = np.tile(np.eye(dim) / reg, (num_actions, 1, 1))
        self.b = np.zeros((num_actions, dim))
        self.history = deque()
        self._ax = None

    def select(self, x, iteration, rng):
        self._ax = self.a_inv @ x                       # (K, d): A_k^-1 x for every action
        mean = np.einsum("kd,kd->k", self.b, self._ax)  # theta_k . x
        bonus = self.alpha * np.sqrt(np.maximum(x @ self._ax.T, 0.0))
        return int(np.argmax(mean + bonus + 1e-9 * rng.random(self.k)))

    def update(self, action, x, reward):
        u = self._ax[action]                            # A^-1 x (computed in select)
        self.a_inv[action] -= np.outer(u, u) / (1.0 + x @ u)   # Sherman-Morrison: add x x^T
        self.b[action] += reward * x
        if self.window is not None:
            self.history.append((action, x.copy(), reward))
            if len(self.history) > self.window:        # remove the observation leaving the window
                old_action, old_x, old_reward = self.history.popleft()
                v = self.a_inv[old_action] @ old_x
                self.a_inv[old_action] += np.outer(v, v) / (1.0 - old_x @ v)
                self.b[old_action] -= old_reward * old_x


def make_policy(args, num_actions, dim, y):
    common = dict(num_actions=num_actions)
    if args.algo == "random":
        return RandomPolicy(**common)
    if args.algo == "majority_oracle":
        return MajorityOracle(majority_label=int(np.bincount(y).argmax()),
                              drift_every=args.drift_every, **common)
    if args.algo == "windowed_greedy":
        return WindowedGreedy(window=args.window, epsilon=args.epsilon, **common)
    if args.algo == "linucb":
        return LinUCB(dim=dim, alpha=args.alpha, reg=args.reg, window=None, **common)
    if args.algo == "linucb_window":
        return LinUCB(dim=dim, alpha=args.alpha, reg=args.reg, window=args.window, **common)
    raise ValueError(args.algo)


# ----------------------------------------------------------------------------
# Experiment loop: same data, drift, logging and CSV columns as NeuralBandit.
# ----------------------------------------------------------------------------

def run(args):
    rng = np.random.default_rng(args.seed)
    X, y, K = load_data(args.dataset, args.seed)
    X = np.hstack([X.astype(np.float64), np.ones((len(X), 1))])   # bias feature
    n_rows, dim = X.shape
    policy = make_policy(args, K, dim, y)
    print(f"{args.algo} on {args.dataset}: rows={n_rows:,} features={dim} actions={K}")

    columns = ["step", "reward", "rolling_reward", "cumulative_reward", "cumulative_regret",
               "selected_action", "true_action", "greedy_action", "drift_event",
               "drift_number", "steps_since_drift", "elapsed_seconds"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    cumulative_reward = cumulative_mistakes = 0.0
    reward_history = deque(maxlen=args.rolling_window)
    start = time.time()

    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for step in range(args.steps):
            iteration = step + 1
            x = X[step % n_rows]
            true_action = drifted_label(y[step % n_rows], iteration, args.drift_every, K)

            if args.drift_every > 0:
                drift_event = iteration % args.drift_every == 0
                drift_number = iteration // args.drift_every
                steps_since_drift = None if iteration < args.drift_every else iteration % args.drift_every
            else:
                drift_event, drift_number, steps_since_drift = False, 0, None

            action = policy.select(x, iteration, rng)
            reward = 1.0 if action == true_action else 0.0
            policy.update(action, x, reward)

            cumulative_reward += reward
            cumulative_mistakes += 1.0 - reward
            reward_history.append(reward)

            if (iteration % args.log_every == 0 or iteration == 1
                    or iteration == args.steps or drift_event):
                writer.writerow({
                    "step": iteration, "reward": reward,
                    "rolling_reward": float(np.mean(reward_history)),
                    "cumulative_reward": cumulative_reward,
                    "cumulative_regret": cumulative_mistakes,
                    "selected_action": action, "true_action": true_action,
                    "greedy_action": action,   # not defined for the baselines
                    "drift_event": drift_event, "drift_number": drift_number,
                    "steps_since_drift": steps_since_drift,
                    "elapsed_seconds": time.time() - start,
                })
                csv_file.flush()

    print(f"Saved {output} | total reward {cumulative_reward:.0f} | mistakes {cumulative_mistakes:.0f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Baselines for the NeuralBandit drift experiments")
    parser.add_argument("--algo", required=True,
                        choices=["random", "majority_oracle", "windowed_greedy", "linucb", "linucb_window"])
    parser.add_argument("--dataset", default="covertype")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--drift-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--rolling-window", type=int, default=1000)
    # settings of the learning baselines (not tuned)
    parser.add_argument("--alpha", type=float, default=0.5, help="LinUCB exploration bonus")
    parser.add_argument("--reg", type=float, default=1.0, help="LinUCB ridge regularization")
    parser.add_argument("--window", type=int, default=2000, help="window length (steps) of the non-stationary baselines")
    parser.add_argument("--epsilon", type=float, default=0.1, help="exploration rate of windowed_greedy")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
