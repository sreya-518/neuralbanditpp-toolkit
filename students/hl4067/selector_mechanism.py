"""Controlled selector-only experiment with frozen two-layer neural policies.

This is a synthetic mechanism test, NOT a reproduction of Forest Cover Type.
Fifteen fixed neural policies classify Gaussian contexts using different angles.
Each policy has two sigmoid hidden units and two sigmoid action scores. Weights
are constructed analytically and never trained. The best policy changes at known
regime boundaries, while selectors see only the reward of their chosen action.
Contexts, reward noise, and uniform random variates are shared across selectors.

This favorable constructed setting tests the ability to track a changing best
expert. It does not establish the mechanism behind an online-learning result.
No tuning on the outputs is performed: parameters are explicit and recorded.

Expected regret is relative to the best frozen policy in each regime, averaged
over the known Gaussian context/reward distribution, including action exploration.
It is not the original paper's offline-classifier regret.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

__version__ = "1.0.0"


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def frozen_network_predictions(contexts, angles):
    """Evaluate fixed sigmoid networks; rows are contexts, columns are models.

    Hidden weights are [4*d, -4*d], where d=[cos(angle), sin(angle)].
    Action 0 output weights are [-4, 4]; action 1 weights are [4, -4].
    There are no biases. Scores are computed before greedy action selection.
    """
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=0)
    z = 4.0 * np.einsum("td,dm->tm", contexts, directions)
    hidden_difference = sigmoid(z) - sigmoid(-z)
    score_1 = sigmoid(4.0 * hidden_difference)
    score_0 = sigmoid(-4.0 * hidden_difference)
    return (score_1 > score_0).astype(np.uint8)


def expected_policy_rewards(angles, target_angle, label_noise, action_exploration):
    """Exact reward expectations for isotropic 2D Gaussian contexts."""
    delta = np.abs(angles - target_angle)
    delta = np.minimum(delta, 2.0 * np.pi - delta)
    clean_accuracy = 1.0 - delta / np.pi
    noisy_accuracy = label_noise + (1.0 - 2.0 * label_noise) * clean_accuracy
    return ((1.0 - action_exploration) * noisy_accuracy
            + action_exploration / 2.0)


def run_mechanism_study(
    output_dir="results/selector_mechanism", seeds=range(20),
    phase_length=50_000, discount_half_life=5_000,
    reset_period=15_000, model_exploration=0.1,
    action_exploration=0.005, label_noise=0.05,
    probability_log_interval=500, verbose=True
):
    """Return one result row per seed/selector; reuse exact cached runs.

    Three regimes have target angles 0, pi, and pi/2. Each regime lasts
    phase_length rounds. The primary reward window is the first 20% of each
    changed regime. The selected networks remain fixed throughout every run.
    """
    if not isinstance(phase_length, (int, np.integer)) or phase_length < 5:
        raise ValueError("phase_length must be an integer of at least five.")
    if not isinstance(reset_period, (int, np.integer)) or reset_period < 1:
        raise ValueError("reset_period must be a positive integer.")
    if not np.isfinite(discount_half_life) or discount_half_life <= 0:
        raise ValueError("discount_half_life must be positive and finite.")
    if not 0 < model_exploration <= 1 or not 0 < action_exploration <= 1:
        raise ValueError("Exploration probabilities must be in (0, 1].")
    if not 0 <= label_noise < 0.5:
        raise ValueError("label_noise must be in [0, 0.5).")
    if not isinstance(probability_log_interval, (int, np.integer)) or probability_log_interval < 1:
        raise ValueError("probability_log_interval must be a positive integer.")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    angles = np.linspace(0.0, np.pi, 15)
    target_angles = np.array([0.0, np.pi, np.pi / 2.0])
    n_models = len(angles)
    horizon = phase_length * len(target_angles)
    window = phase_length // 5
    rho = float(np.exp2(-1.0 / discount_half_life))
    if not 0 < rho < 1:
        raise ValueError("The half-life is outside floating-point resolution.")
    expected = np.stack([
        expected_policy_rewards(angles, phi, label_noise, action_exploration)
        for phi in target_angles
    ])
    best_models = expected.argmax(axis=1)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []

    for seed in seeds:
        seed = int(seed)
        children = np.random.SeedSequence(seed).spawn(4)
        contexts = np.random.default_rng(children[0]).normal(size=(horizon, 2))
        target_directions = np.stack([np.cos(target_angles), np.sin(target_angles)], axis=1)
        regimes = np.arange(horizon) // phase_length
        clean_labels = (np.sum(contexts * target_directions[regimes], axis=1) > 0)
        noise = np.random.default_rng(children[1]).random(horizon) < label_noise
        labels = np.logical_xor(clean_labels, noise).astype(np.uint8)
        model_uniforms = np.random.default_rng(children[2]).random(horizon)
        action_uniforms = np.random.default_rng(children[3]).random(horizon)
        predictions = frozen_network_predictions(contexts, angles)

        for selector in ["original", "discounted", "reset"]:
            config = {
                "experiment": "Frozen neural selector mechanism test",
                "version": __version__, "code_sha256": code_hash,
                "seed": seed, "selector": selector, "phase_length": int(phase_length),
                "n_rounds": int(horizon), "model_count": n_models,
                "model_angles": angles.tolist(), "target_angles": target_angles.tolist(),
                "best_models_by_regime": best_models.tolist(),
                "discount_half_life": float(discount_half_life), "discount_factor": rho,
                "reset_period": int(reset_period), "model_exploration": model_exploration,
                "action_exploration": action_exploration, "label_noise": label_noise,
                "post_change_window": int(window),
                "probability_log_interval": int(probability_log_interval),
                "neural_training": "None; fixed analytic sigmoid networks",
                "feedback": "Chosen action reward only",
                "common_random_numbers": True,
                "numpy_version": np.__version__
            }
            config_json = json.dumps(config, sort_keys=True)
            tag = hashlib.sha256(config_json.encode()).hexdigest()[:12]
            path = directory / f"frozen_{selector}_seed{seed}_{tag}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if saved["config_json"].item() != config_json:
                        raise ValueError("Cached configuration mismatch.")
                    row = json.loads(saved["summary_json"].item())
                row["result_path"] = str(path.resolve())
                rows.append(row)
                if verbose:
                    print(f"Loaded {selector}, seed={seed}", flush=True)
                continue

            log_weights = np.zeros(n_models)
            rewards = np.empty(horizon, dtype=np.uint8)
            selected_models = np.empty(horizon, dtype=np.uint8)
            actions = np.empty(horizon, dtype=np.uint8)
            instantaneous_regret = np.empty(horizon)
            probability_rounds = []
            probability_history = []
            start = perf_counter()
            for t in range(horizon):
                weights = np.exp(log_weights - log_weights.max())
                probabilities = ((1.0 - model_exploration) * weights / weights.sum()
                                 + model_exploration / n_models)
                # These snapshots describe the selector before the current decision.
                if t % probability_log_interval == 0:
                    probability_rounds.append(t)
                    probability_history.append(probabilities.copy())
                regime = int(regimes[t])
                instantaneous_regret[t] = expected[regime].max() - np.dot(probabilities, expected[regime])
                model = min(int(np.searchsorted(np.cumsum(probabilities), model_uniforms[t], side="right")), n_models - 1)
                p_action_1 = (1.0 - action_exploration) * predictions[t, model] + action_exploration / 2.0
                action = int(action_uniforms[t] < p_action_1)
                reward = float(action == labels[t])
                if selector == "discounted":
                    log_weights *= rho
                log_weights[model] += model_exploration / n_models * reward / probabilities[model]
                log_weights -= log_weights.max()
                if selector == "reset" and (t + 1) % reset_period == 0:
                    log_weights.fill(0.0)
                rewards[t] = reward
                actions[t] = action
                selected_models[t] = model

            weights = np.exp(log_weights - log_weights.max())
            final_p = ((1.0 - model_exploration) * weights / weights.sum()
                       + model_exploration / n_models)
            probability_rounds.append(horizon)
            probability_history.append(final_p)
            history = np.asarray(probability_history)
            if not np.isfinite(log_weights).all() or not np.allclose(history.sum(1), 1.0):
                raise FloatingPointError("Invalid selector state.")
            if (instantaneous_regret < -1e-12).any():
                raise AssertionError("Expected regret must be nonnegative.")
            row = {
                "seed": seed, "selector": selector,
                "mean_reward": float(rewards.mean()),
                "post_change_reward": float(np.mean([
                    rewards[t:t + window].mean() for t in [phase_length, 2 * phase_length]
                ])),
                "expected_dynamic_regret": float(instantaneous_regret.sum()),
                "elapsed_seconds": perf_counter() - start,
                "result_path": str(path.resolve())
            }
            # Write to a temporary file so interrupted writes are not treated as complete.
            temporary = path.with_suffix('.tmp.npz')
            try:
                np.savez_compressed(
                    temporary, rewards=rewards, actions=actions, selected_models=selected_models,
                    instantaneous_expected_regret=instantaneous_regret,
                    probability_rounds=np.asarray(probability_rounds),
                    model_probability_history=history, expected_policy_rewards=expected,
                    change_points=np.array([phase_length, 2 * phase_length]),
                    config_json=config_json, summary_json=json.dumps(row, sort_keys=True)
                )
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            rows.append(row)
            if verbose:
                print(f"{selector}, seed={seed} | reward={row['mean_reward']:.4f} | "
                      f"post-change={row['post_change_reward']:.4f} | "
                      f"time={row['elapsed_seconds']:.1f}s", flush=True)
    return rows


def paired_comparisons(rows, n_bootstrap=10_000, seed=20261129):
    """Paired percentile-bootstrap intervals, resampling whole independent runs.

    Each reported difference is discounted minus the named comparator.
    Positive reward differences favor discounting; negative regret differences
    favor discounting. These exploratory intervals concern this constructed
    benchmark only, not Forest Cover Type or arbitrary change schedules.
    """
    metrics = ["mean_reward", "post_change_reward", "expected_dynamic_regret"]
    indexed = {}
    for row in rows:
        key = (int(row["seed"]), row["selector"])
        if key in indexed:
            raise ValueError("Duplicate seed/selector result.")
        indexed[key] = row
    seeds = sorted({key[0] for key in indexed})
    if len(seeds) < 2:
        raise ValueError("At least two independent seeds are required.")
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer.")
    for run_seed in seeds:
        for selector in ["original", "discounted", "reset"]:
            if (run_seed, selector) not in indexed:
                raise ValueError("All selectors must be present for every seed.")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(seeds), size=(n_bootstrap, len(seeds)))
    comparisons = []
    for metric in metrics:
        for comparator in ["original", "reset"]:
            delta = np.array([
                indexed[(run_seed, "discounted")][metric]
                - indexed[(run_seed, comparator)][metric]
                for run_seed in seeds
            ], dtype=np.float64)
            if not np.isfinite(delta).all():
                raise ValueError("Comparison values must be finite.")
            low, high = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
            comparisons.append({
                "metric": metric, "comparison": f"discounted minus {comparator}",
                "n_seeds": len(seeds), "mean_difference": float(delta.mean()),
                "ci_95_low": float(low), "ci_95_high": float(high),
                "bootstrap_resamples": int(n_bootstrap), "bootstrap_seed": int(seed)
            })
    return comparisons
