"""Reproducible NeuralBandit2 selector experiments (development version 1).

Reference: Allesiardo, Feraud, and Bouneffouf (2014), arXiv:1409.8191.
This file preserves the notebook's validated NumPy implementation and seeds.
It does not claim to recover the authors' exact 2014 implementation or results.

Explicit conventions:
- One sigmoid hidden layer and one sigmoid output for each action; no biases.
- Loss is 0.5 * (prediction - observed_reward)**2; uniform(-0.5, 0.5) weights.
- Neural IPW uses the actual action propensity conditional on the chosen model.
- All candidate models update only the network for the observed action.
- EXP3 uses the observed reward divided by the selected model's probability.
- The SGD variant removes only neural IPW; EXP3 importance weighting remains.
- Discounting affects every selector log-weight before adding the latest update.
- A periodic reset clears only selector log-weights, after the specified number
  of completed rounds. Neural parameters and all RNG states are retained.
- Inputs are preprocessed by the caller. Full-data quantiles are a transductive
  reproduction convention; these runs do not estimate held-out generalization.

The later WIP author repository is a separate reference, not equivalent code:
https://github.com/TheAmazingElys/NeuralBandit
Inspected revision: ee85f14942fdec8d4e8bd2804fb55c1a1ec7629f.
It uses biases, momentum, and no neural IPW, and lacks a committee implementation.

Run the functions from a notebook with X_binary, y, and quantile_thresholds.
Requires Python >=3.9 and NumPy; no execution or file writes happen on import.
"""

import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

__version__ = "1.0.0"

class ClassificationBanditEnv:
    """Provide contexts and reveal only the selected action's reward."""

    def __init__(
        self,
        X,
        labels,
        n_actions=7,
        seed=0,
        change_interval=None
    ):
        self.X = np.asarray(X)
        self._labels = np.asarray(labels, dtype=np.int64)
        self.n_actions = n_actions
        self.change_interval = change_interval

        if self.X.ndim != 2 or self._labels.ndim != 1:
            raise ValueError("Expected a 2D feature matrix and 1D labels.")

        if len(self.X) == 0 or len(self.X) != len(self._labels):
            raise ValueError("Features and labels must have matching nonzero lengths.")

        if not np.isin(self._labels, np.arange(n_actions)).all():
            raise ValueError("Labels must be valid action indices.")

        if change_interval is not None:
            if not isinstance(change_interval, (int, np.integer)):
                raise ValueError("change_interval must be an integer.")
            if change_interval <= 0:
                raise ValueError("change_interval must be positive.")

        # Keep environment randomness separate from agent randomness.
        rng = np.random.default_rng(seed)
        self._order = rng.permutation(len(self.X))
        self._start = int(rng.integers(len(self.X)))

        self.reset()

    def reset(self):
        """Restart the same data stream from its original position."""
        self.t = 0
        self._context_ready = False
        self._current_index = None

    def get_context(self):
        """Return the current context without revealing its label."""
        position = (self._start + self.t) % len(self.X)
        self._current_index = self._order[position]
        self._context_ready = True

        return self.X[self._current_index].astype(
            np.float32,
            copy=True
        )

    def step(self, action):
        """Return the observed reward and advance by one round."""
        if not self._context_ready:
            raise RuntimeError("Call get_context() before step().")

        if not isinstance(action, (int, np.integer)):
            raise ValueError("The action must be an integer.")

        if not 0 <= action < self.n_actions:
            raise ValueError("The action is outside the valid range.")

        label_shift = 0

        if self.change_interval is not None:
            label_shift = self.t // self.change_interval

        correct_action = (
            self._labels[self._current_index] + label_shift
        ) % self.n_actions

        reward = float(action == correct_action)

        self.t += 1
        self._context_ready = False

        return reward


class NeuralBandit1:
    """Independent reward networks, one per action."""

    implementation_version = "einsum_v1"

    def __init__(
        self,
        input_dim,
        n_actions,
        hidden_dim=25,
        learning_rate=0.01,
        exploration=0.005,
        seed=0
    ):
        if min(input_dim, n_actions, hidden_dim) < 1:
            raise ValueError("Network dimensions must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not 0 < exploration <= 1:
            raise ValueError("exploration must be in (0, 1].")

        self.input_dim = input_dim
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.exploration = exploration

        init_seed, action_seed = np.random.SeedSequence(seed).spawn(2)
        init_rng = np.random.default_rng(init_seed)
        self.action_rng = np.random.default_rng(action_seed)

        # Use independent weights for each action.
        # Bias terms are omitted as a reproduction convention.
        self.W_hidden = init_rng.uniform(
            -0.5, 0.5,
            size=(n_actions, input_dim, hidden_dim)
        )
        self.W_output = init_rng.uniform(
            -0.5, 0.5,
            size=(n_actions, hidden_dim)
        )

    @staticmethod
    def _sigmoid(z):
        """Compute sigmoid without exponential overflow."""
        return np.exp(-np.logaddexp(0.0, -z))

    def predict(self, context):
        x = np.asarray(context, dtype=np.float64)

        if x.shape != (self.input_dim,):
            raise ValueError("Unexpected context shape.")

        hidden = self._sigmoid(
            np.einsum("d,kdh->kh", x, self.W_hidden)
        )

        return self._sigmoid(
            np.sum(hidden * self.W_output, axis=1)
        )

    def action_probabilities(self, context):
        scores = self.predict(context)
        greedy_action = int(np.argmax(scores))

        probabilities = np.full(
            self.n_actions,
            self.exploration / self.n_actions
        )
        probabilities[greedy_action] += 1.0 - self.exploration

        return probabilities

    def choose_action(self, context):
        probabilities = self.action_probabilities(context)

        action = int(
            self.action_rng.choice(
                self.n_actions,
                p=probabilities
            )
        )

        return action, float(probabilities[action])

    def update(self, context, action, reward, action_probability):
        if not 0 < action_probability <= 1:
            raise ValueError("action_probability must be in (0, 1].")
        if not 0 <= reward <= 1:
            raise ValueError("reward must be in [0, 1].")

        x = np.asarray(context, dtype=np.float64)

        hidden = self._sigmoid(
            np.einsum("d,dh->h", x, self.W_hidden[action])
        )

        prediction = self._sigmoid(
            np.einsum("h,h->", hidden, self.W_output[action])
        )

        # Differentiate 0.5 * (prediction - reward)**2.
        output_delta = (
            (prediction - reward)
            * prediction
            * (1.0 - prediction)
        )

        hidden_delta = (
            output_delta
            * self.W_output[action]
            * hidden
            * (1.0 - hidden)
        )

        # Compute both gradients using the pre-update weights.
        grad_hidden = np.outer(x, hidden_delta)
        grad_output = output_delta * hidden

        # Apply inverse-propensity weighting.
        step_size = self.learning_rate / action_probability

        self.W_hidden[action] -= step_size * grad_hidden
        self.W_output[action] -= step_size * grad_output


class NeuralBandit2:
    """Select among NeuralBandit1 models using EXP3."""

    def __init__(
        self,
        input_dim,
        n_actions,
        model_specs=None,
        action_exploration=0.005,
        model_exploration=0.1,
        seed=0
    ):
        if getattr(
            NeuralBandit1, "implementation_version", None
        ) != "einsum_v1":
            raise RuntimeError(
                "Run the corrected NeuralBandit1 definition first."
            )

        if not 0 < model_exploration <= 1:
            raise ValueError(
                "model_exploration must be in (0, 1]."
            )

        if model_specs is None:
            model_specs = [
                (hidden_dim, learning_rate)
                for hidden_dim in [1, 5, 25, 50, 100]
                for learning_rate in [0.01, 0.1, 1.0]
            ]

        self.model_specs = list(model_specs)
        self.n_models = len(self.model_specs)

        if self.n_models == 0:
            raise ValueError("At least one model is required.")

        self.model_exploration = model_exploration

        # Separate selector randomness from model initialization.
        seeds = np.random.SeedSequence(seed).spawn(
            self.n_models + 1
        )
        self.selector_rng = np.random.default_rng(seeds[0])

        self.model_seeds = [
            int(child.generate_state(1)[0])
            for child in seeds[1:]
        ]

        self.models = [
            NeuralBandit1(
                input_dim=input_dim,
                n_actions=n_actions,
                hidden_dim=hidden_dim,
                learning_rate=learning_rate,
                exploration=action_exploration,
                seed=model_seed
            )
            for (hidden_dim, learning_rate), model_seed
            in zip(self.model_specs, self.model_seeds)
        ]

        # Equal initial weights correspond to zero log-weights.
        self.log_weights = np.zeros(
            self.n_models,
            dtype=np.float64
        )

    def model_probabilities(self):
        weights = np.exp(
            self.log_weights - self.log_weights.max()
        )
        normalized_weights = weights / weights.sum()

        return (
            (1.0 - self.model_exploration) * normalized_weights
            + self.model_exploration / self.n_models
        )

    def choose_action(self, context):
        probabilities = self.model_probabilities()

        model_index = int(
            self.selector_rng.choice(
                self.n_models,
                p=probabilities
            )
        )

        action, action_probability = (
            self.models[model_index].choose_action(context)
        )

        decision = {
            "model_index": model_index,
            "model_probability": float(
                probabilities[model_index]
            ),
            "action_probability": action_probability,
            "model_probabilities": probabilities
        }

        return action, decision

    def update(self, context, action, reward, decision):
        # Update the selected action's network in every model.
        # Use the behavior probability conditional on the
        # model that actually selected the action.
        for model in self.models:
            model.update(
                context,
                action,
                reward,
                decision["action_probability"]
            )

        # Apply the original EXP3 update to the selected model.
        model_index = decision["model_index"]

        estimated_reward = (
            reward / decision["model_probability"]
        )

        self.log_weights[model_index] += (
            self.model_exploration / self.n_models
        ) * estimated_reward

        # A common shift preserves all weight ratios.
        self.log_weights -= self.log_weights.max()


class SelectorCommittee(NeuralBandit2):
    """Vary selector memory independently of the neural training rule."""

    def __init__(self, *args, selector="original", neural_update="ipw",
                 discount_factor=1.0, reset_period=None, **kwargs):
        if selector not in {"original", "discounted", "reset"}:
            raise ValueError("Unknown selector.")
        if neural_update not in {"ipw", "sgd"}:
            raise ValueError("neural_update must be 'ipw' or 'sgd'.")
        if not np.isfinite(discount_factor) or not 0 < discount_factor <= 1:
            raise ValueError("discount_factor must be in (0, 1].")
        if selector == "reset" and (
            not isinstance(reset_period, (int, np.integer)) or reset_period < 1
        ):
            raise ValueError("The reset selector needs a positive integer period.")
        super().__init__(*args, **kwargs)
        self.selector = selector
        self.neural_update = neural_update
        self.discount_factor = float(discount_factor)
        self.reset_period = reset_period
        self.completed_updates = 0

    def update(self, context, action, reward, decision):
        divisor = (
            decision["action_probability"] if self.neural_update == "ipw" else 1.0
        )
        for model in self.models:
            model.update(context, action, reward, action_probability=divisor)

        # The recorded model probability belongs to the pre-update selector.
        if self.selector == "discounted":
            self.log_weights *= self.discount_factor
        selected = decision["model_index"]
        self.log_weights[selected] += (
            self.model_exploration / self.n_models
        ) * (reward / decision["model_probability"])
        self.log_weights -= self.log_weights.max()
        self.completed_updates += 1

        # Reset only the selector, for the next decision after each period.
        if self.selector == "reset" and self.completed_updates % self.reset_period == 0:
            self.log_weights.fill(0.0)


def _array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _summary(config, rewards, elapsed_seconds, path):
    window = min(100_000, len(rewards))
    interval = config["change_interval"]
    points = [] if interval is None else list(range(interval, len(rewards), interval))
    post_means = [
        float(rewards[t:min(t + 100_000, t + interval, len(rewards))].mean())
        for t in points
    ]
    return {
        "neural_update": config["neural_update"],
        "selector": config["selector"],
        "setting": config["setting"],
        "seed": config["seed"],
        "n_rounds": len(rewards),
        "total_reward": int(rewards.sum()),
        "mean_reward": float(rewards.mean()),
        "final_window_size": window,
        "final_window_reward": float(rewards[-window:].mean()),
        "mean_first_100k_after_change": float(np.mean(post_means)) if post_means else np.nan,
        "elapsed_seconds": float(elapsed_seconds),
        "result_path": str(path.resolve())
    }


def run_selector_experiment(
    X, labels, *, selector="original", neural_update="ipw", seed=10,
    n_rounds=1_000_000, change_interval=500_000, discount_half_life=None,
    reset_period=None, output_dir="results/selector_pilot", quantile_thresholds=None,
    n_actions=7, probability_log_interval=1000, progress_interval=100_000,
    verbose=True
):
    """Run a fresh committee, or load its exact completed cached result.

    A half-life is specified in rounds: discount_factor = 2**(-1/half_life).
    All six conditions share the same initial weights, seed conventions, and
    environment stream when called with the same data and seed. Reward histories
    can diverge because decisions and neural learning depend on the selector.
    Saved probabilities are actual sampling propensities, including in SGD mode.
    Final neural weights are saved for inspection, not as resumable checkpoints.
    Abrupt changes begin on round change_interval + 1 (one-based numbering).
    """
    X = np.asarray(X)
    raw_labels = np.asarray(labels)
    if X.ndim != 2 or raw_labels.ndim != 1 or len(X) != len(raw_labels) or len(X) == 0:
        raise ValueError("Expected matching nonempty context and label arrays.")
    if not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all():
        raise ValueError("Contexts must contain finite numeric values.")
    if not np.issubdtype(raw_labels.dtype, np.integer):
        raise ValueError("Labels must have an integer dtype.")
    labels = raw_labels.astype(np.int64, copy=False)
    for name, value in [("n_rounds", n_rounds), ("n_actions", n_actions),
                        ("probability_log_interval", probability_log_interval),
                        ("progress_interval", progress_interval)]:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if selector == "discounted":
        if discount_half_life is None or not np.isfinite(discount_half_life) or discount_half_life <= 0:
            raise ValueError("Discounted selection needs a positive finite half-life.")
        discount_factor = float(np.exp2(-1.0 / discount_half_life))
        if not 0 < discount_factor < 1:
            raise ValueError("The requested half-life is outside floating-point resolution.")
    else:
        if discount_half_life is not None:
            raise ValueError("Only discounted selection accepts discount_half_life.")
        discount_factor = 1.0
    if selector != "reset" and reset_period is not None:
        raise ValueError("Only periodic reset accepts reset_period.")

    env = ClassificationBanditEnv(X, labels, n_actions=n_actions, seed=seed,
                                 change_interval=change_interval)
    agent = SelectorCommittee(
        input_dim=X.shape[1], n_actions=n_actions, seed=seed,
        selector=selector, neural_update=neural_update,
        discount_factor=discount_factor, reset_period=reset_period,
        action_exploration=0.005, model_exploration=0.1
    )
    thresholds = np.array([], dtype=np.float64) if quantile_thresholds is None else np.asarray(quantile_thresholds)
    if not np.isfinite(thresholds).all():
        raise ValueError("Preprocessing thresholds must be finite.")
    config = {
        "method": "NeuralBandit2 selector study",
        "run_type": "development_comparison",
        "implementation_version": __version__,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_sha256": _array_hash(X, labels),
        "thresholds_sha256": _array_hash(thresholds),
        "input_dim": int(X.shape[1]), "n_samples": len(X), "n_actions": int(n_actions),
        "seed": int(seed), "n_rounds": int(n_rounds),
        "setting": "stationary" if change_interval is None else "abrupt",
        "change_interval": None if change_interval is None else int(change_interval),
        "selector": selector, "neural_update": neural_update,
        "discount_half_life": None if discount_half_life is None else float(discount_half_life),
        "discount_factor": discount_factor,
        "reset_period": None if reset_period is None else int(reset_period),
        "reset_timing": "After the periodic update, before the next action",
        "action_exploration": 0.005, "model_exploration": 0.1,
        "model_specs": [list(spec) for spec in agent.model_specs], "model_seeds": agent.model_seeds,
        "neural_update_propensity": "selected_model_conditional" if neural_update == "ipw" else "none",
        "loss": "0.5 * (prediction - reward)**2", "bias_terms": False, "momentum": 0.0,
        "initialization": "Independent uniform(-0.5, 0.5) weights",
        "preprocessing": "Caller-supplied; dataset and threshold hashes recorded",
        "stream": "Seeded permutation, random starting position, cyclic repetition",
        "probability_log_interval": int(probability_log_interval),
        "probability_log_timing": "Initial state and after completed updates",
        "metric_window": 100_000,
        "numpy_version": np.__version__, "python_version": platform.python_version(),
        "platform": platform.platform(), "machine": platform.machine()
    }
    config_json = json.dumps(config, sort_keys=True)
    config_id = hashlib.sha256(config_json.encode()).hexdigest()[:12]
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (
        f"nb2_{neural_update}_{selector}_{config['setting']}_"
        f"T{n_rounds}_seed{seed}_{config_id}.npz"
    )
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["config_json"].item() != config_json:
                raise ValueError("Cached configuration mismatch; refusing to overwrite.")
            if saved["rewards"].shape != (n_rounds,):
                raise ValueError("Cached result is incomplete.")
            result = _summary(config, saved["rewards"], saved["elapsed_seconds"], path)
        if verbose:
            print(f"Loaded completed result: {path}", flush=True)
        return result

    rewards = np.empty(n_rounds, dtype=np.uint8)
    actions = np.empty(n_rounds, dtype=np.int64)
    model_ids = np.empty(n_rounds, dtype=np.uint8)
    action_probabilities = np.empty(n_rounds, dtype=np.float64)
    selected_model_probabilities = np.empty(n_rounds, dtype=np.float64)
    snapshot_rounds = [0]
    snapshots = [agent.model_probabilities().copy()]
    if verbose:
        print(f"Starting {neural_update.upper()} / {selector}, seed={seed}, rounds={n_rounds:,}", flush=True)
    start = perf_counter()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t in range(n_rounds):
            context = env.get_context()
            action, decision = agent.choose_action(context)
            reward = env.step(action)
            agent.update(context, action, reward, decision)
            rewards[t] = reward
            actions[t] = action
            model_ids[t] = decision["model_index"]
            action_probabilities[t] = decision["action_probability"]
            selected_model_probabilities[t] = decision["model_probability"]
            completed = t + 1
            if completed % probability_log_interval == 0 or completed == n_rounds:
                snapshot_rounds.append(completed)
                snapshots.append(agent.model_probabilities().copy())
            if completed % progress_interval == 0 or completed == n_rounds:
                if not np.isfinite(agent.log_weights).all():
                    raise FloatingPointError("Non-finite selector weights.")
                for model in agent.models:
                    if not np.isfinite(model.W_hidden).all() or not np.isfinite(model.W_output).all():
                        raise FloatingPointError("Non-finite network parameters.")
                if verbose:
                    elapsed = perf_counter() - start
                    recent = rewards[max(0, completed - 100_000):completed].mean()
                    eta = elapsed / completed * (n_rounds - completed)
                    print(f"Round {completed:,} | Recent reward: {recent:.4f} | "
                          f"Elapsed: {elapsed / 60:.1f} min | ETA: {eta / 60:.1f} min", flush=True)
    elapsed = perf_counter() - start
    probabilities = np.asarray(snapshots, dtype=np.float64)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0):
        raise FloatingPointError("Invalid saved selector probabilities.")
    parameters = {}
    for i, model in enumerate(agent.models):
        parameters[f"W_hidden_{i}"] = model.W_hidden
        parameters[f"W_output_{i}"] = model.W_output
    changes = np.array([], dtype=np.int64) if change_interval is None else np.arange(change_interval, n_rounds, change_interval)
    reset_rounds = np.arange(reset_period, n_rounds + 1, reset_period) if selector == "reset" else np.array([], dtype=np.int64)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as stream:
            temporary_path = Path(stream.name)
            np.savez_compressed(
                stream, rewards=rewards, actions=actions, selected_models=model_ids,
                action_probabilities=action_probabilities,
                selected_model_probabilities=selected_model_probabilities,
                probability_rounds=np.asarray(snapshot_rounds),
                model_probability_history=probabilities, final_log_weights=agent.log_weights,
                change_points=changes, reset_rounds=reset_rounds,
                quantile_thresholds=thresholds, elapsed_seconds=elapsed,
                config_json=config_json, **parameters
            )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    if verbose:
        print(f"Saved: {path.resolve()}", flush=True)
    return _summary(config, rewards, elapsed, path)
