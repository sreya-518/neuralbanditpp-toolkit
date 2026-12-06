"""Supplementary NeuralBandit3 comparison using completed NB2 runs.

Place beside nb2_experiments.py and the existing results/ directory.
  python nb3_comparison.py --stage check       # synthetic checks only
  python nb3_comparison.py --stage preflight   # verify data and NB2 caches
  python nb3_comparison.py --stage first       # first formal NB3 run
  python nb3_comparison.py --stage all         # complete 20 NB3 runs
  python nb3_comparison.py --stage summarize   # read completed runs only

Formal protocol: IPW, seeds 100--109, stationary and abrupt environments,
1,000,000 rounds, abrupt shift after 500,000 completed rounds. No tuning.
NB2-original and NB2-discounted are read from existing verified caches.
The first stage is the abrupt seed-100 run of this same frozen protocol;
all reuses it. Completed runs are reusable; an interrupted run restarts.

NB3 follows Algorithm 3 of https://arxiv.org/abs/1409.8191. Each action
samples its own neural configuration. The paper says to update EACH EXP3
selector after observing the chosen action's reward, without separately
expanding credit assignment. We explicitly implement shared observed reward:
all K selectors credit their own sampled model using their old probability.
This is a documented reimplementation convention, not recovered author code.
Only the observed action's networks train; neural IPW uses the action
probability conditional on the complete sampled-model vector.

This supplement is specified after inspecting earlier results and does not
replace the original primary test. It does not reproduce the paper's full
2.5-million-round, repeated-change comparison or offline-classifier regret.
Requires the original Python/NumPy environment plus pandas, sklearn,
matplotlib. Data must already be cached; no dataset download is attempted.
"""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import nb2_experiments as base

ROUNDS, CHANGE_AFTER, WINDOW, BLOCK = 1_000_000, 500_000, 100_000, 10_000
SEEDS = tuple(range(100, 110))
SETTINGS = ("abrupt", "stationary")
METHODS = ("NB2-original", "NB2-discounted", "NB3")
SPECS = [(h, lr) for h in (1, 5, 25, 50, 100) for lr in (0.01, 0.1, 1.0)]
BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES = 20261201, 10_000


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class NeuralBandit3(base.NeuralBandit2):
    """Action-specific model selectors, sharing the single observed reward."""

    def __init__(self, *args, neural_update="ipw", **kwargs):
        if neural_update not in ("ipw", "sgd"):
            raise ValueError("neural_update must be ipw or sgd")
        super().__init__(*args, **kwargs)
        self.n_actions = self.models[0].n_actions
        self.action_exploration = self.models[0].exploration
        self.neural_update = neural_update
        self.log_weights = np.zeros((self.n_actions, self.n_models))
        seed = kwargs.get("seed", 0)
        if len(args) > 5:
            seed = args[5]
        self.action_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4E4233]))

    def model_probabilities(self):
        weights = np.exp(self.log_weights - self.log_weights.max(axis=1, keepdims=True))
        return ((1.0 - self.model_exploration) * weights / weights.sum(axis=1, keepdims=True)
                + self.model_exploration / self.n_models)

    def choose_action(self, context):
        x = np.asarray(context, dtype=np.float64)
        if x.shape != (self.models[0].input_dim,):
            raise ValueError("Unexpected context shape")
        probabilities = self.model_probabilities()
        uniforms = self.selector_rng.random(self.n_actions)
        selected = (uniforms[:, None] >= np.cumsum(probabilities, axis=1)).sum(axis=1)
        selected = np.minimum(selected, self.n_models - 1)
        scores = np.empty(self.n_actions)
        for action, model_index in enumerate(selected):
            model = self.models[int(model_index)]
            hidden = model._sigmoid(np.einsum("d,dh->h", x, model.W_hidden[action]))
            scores[action] = model._sigmoid(np.einsum("h,h->", hidden, model.W_output[action]))
        action_probabilities = np.full(self.n_actions, self.action_exploration / self.n_actions)
        action_probabilities[int(np.argmax(scores))] += 1.0 - self.action_exploration
        action = int(self.action_rng.choice(self.n_actions, p=action_probabilities))
        return action, {
            "selected_models": selected,
            "selected_model_probabilities": probabilities[np.arange(self.n_actions), selected].copy(),
            "action_probability": float(action_probabilities[action]),
            "action_probabilities": action_probabilities,
            "scores": scores,
        }

    def update(self, context, action, reward, decision):
        if not 0 <= reward <= 1:
            raise ValueError("Reward must be between zero and one")
        selected = np.asarray(decision["selected_models"], dtype=np.int64)
        probabilities = np.asarray(decision["selected_model_probabilities"])
        if (selected.shape != (self.n_actions,) or probabilities.shape != selected.shape
                or np.any(selected < 0) or np.any(selected >= self.n_models)
                or not np.isfinite(probabilities).all() or np.any(probabilities <= 0)):
            raise ValueError("Invalid recorded selector decision")
        divisor = decision["action_probability"] if self.neural_update == "ipw" else 1.0
        for model in self.models:
            model.update(context, action, reward, action_probability=divisor)
        self.log_weights[np.arange(self.n_actions), selected] += (
            self.model_exploration / self.n_models * reward / probabilities
        )
        self.log_weights -= self.log_weights.max(axis=1, keepdims=True)


def check_implementation():
    """Synthetic correctness checks; no dataset loading or result writes."""
    options = dict(input_dim=4, n_actions=3, model_specs=[(2, .03), (4, .07)], seed=9)
    reference, agent = base.NeuralBandit2(**options), NeuralBandit3(**options)
    for left, right in zip(reference.models, agent.models):
        np.testing.assert_array_equal(left.W_hidden, right.W_hidden)
        np.testing.assert_array_equal(left.W_output, right.W_output)
    agent.log_weights[:] = [[0, -1], [-2, 0], [0, -.5]]
    p = agent.model_probabilities()
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert p.shape == (3, 2) and np.all(p >= .1 / 2)
    x = np.array([.2, -.4, .7, -.1])
    action, decision = agent.choose_action(x)
    expected_scores = [agent.models[int(m)].predict(x)[a]
                       for a, m in enumerate(decision["selected_models"])]
    np.testing.assert_allclose(decision["scores"], expected_scores, atol=1e-14)
    q = np.full(3, .005 / 3)
    q[np.argmax(expected_scores)] += .995
    np.testing.assert_array_equal(q, decision["action_probabilities"])
    before = [(m.W_hidden.copy(), m.W_output.copy()) for m in agent.models]
    expected = agent.log_weights.copy()
    expected[np.arange(3), decision["selected_models"]] += .1 / 2 / decision["selected_model_probabilities"]
    expected -= expected.max(axis=1, keepdims=True)
    agent.update(x, action, 1.0, decision)
    np.testing.assert_allclose(agent.log_weights, expected, atol=1e-15)
    others = [a for a in range(3) if a != action]
    for (hidden, output), model in zip(before, agent.models):
        np.testing.assert_array_equal(hidden[others], model.W_hidden[others])
        np.testing.assert_array_equal(output[others], model.W_output[others])
        assert not np.array_equal(hidden[action], model.W_hidden[action])
    action, decision = agent.choose_action(x)
    before_p = agent.model_probabilities().copy()
    agent.update(x, action, 0.0, decision)
    np.testing.assert_allclose(agent.model_probabilities(), before_p, atol=1e-15)
    print("PASS: matched initialization, mixed action scores, probabilities, action-only neural updates,")
    print("      all-selector shared-reward updates using old probabilities, and zero-reward invariance.")


def load_data(project_dir):
    """Recreate the notebook's uint8 encoding exactly; read cached data only."""
    from sklearn.datasets import fetch_covtype
    dataset = fetch_covtype(data_home=str(Path(project_dir) / "data"),
                            shuffle=False, download_if_missing=False)
    raw = dataset.data
    labels = dataset.target.astype(np.int64) - 1
    thresholds = np.quantile(raw[:, :10], [.2, .4, .6, .8], axis=0, method="linear").T
    X = np.zeros((len(labels), 94), dtype=np.uint8)
    rows = np.arange(len(labels))
    for j in range(10):
        X[rows, j * 5 + np.searchsorted(thresholds[j], raw[:, j], side="right")] = 1
    if not np.isin(raw[:, 10:], [0, 1]).all():
        raise ValueError("Expected 44 existing binary features")
    X[:, 50:] = raw[:, 10:].astype(np.uint8)
    return X, labels, thresholds


def relocated_cache(recorded_path, results_root):
    """Resolve exclusively within the selected project's results directory."""
    results_root = Path(results_root).resolve()
    normalized = str(recorded_path).replace("\\", "/")
    if "/results/" in normalized:
        candidate = (results_root / normalized.split("/results/", 1)[1]).resolve()
    else:
        candidate = (results_root / normalized).resolve()
    try:
        candidate.relative_to(results_root)
    except ValueError as exc:
        raise ValueError("Recorded cache path escapes selected results directory") from exc
    if not candidate.is_file():
        matches = list(results_root.rglob(Path(normalized).name))
        if len(matches) != 1:
            raise FileNotFoundError(f"Cannot uniquely resolve baseline cache: {normalized}")
        candidate = matches[0].resolve()
        candidate.relative_to(results_root)
    return candidate


def metrics(rewards, setting, window=WINDOW, change_after=CHANGE_AFTER):
    return {"total_reward": int(rewards.sum()), "mean_reward": float(rewards.mean()),
            "final_window_reward": float(rewards[-min(window, len(rewards)):].mean()),
            "post_change_reward": (float(rewards[change_after:min(change_after + window, len(rewards))].mean())
                                   if setting == "abrupt" and change_after < len(rewards) else np.nan)}


def preflight(project_dir):
    """Read data/protocols and validate all 40 baselines; never starts training."""
    project = Path(project_dir).resolve()
    root = project / "results"
    csv_path = root / "selector_evaluation/run_summary.csv"
    evaluation_path = root / "selector_evaluation/evaluation_protocol.json"
    choices_path = root / "selector_tuning/selected_parameters.json"
    choices = json.loads(choices_path.read_text())
    evaluation = json.loads(evaluation_path.read_text())
    dev = choices["protocol"]
    expected = {"n_rounds": ROUNDS, "seeds": list(SEEDS), "settings": list(SETTINGS),
                "abrupt_change_after_round": CHANGE_AFTER, "post_change_window_rounds": WINDOW,
                "experiment_source_sha256": file_hash(base.__file__),
                "selected_parameters_sha256": file_hash(choices_path),
                "python_version": platform.python_version(), "numpy_version": np.__version__}
    for key, value in expected.items():
        if evaluation.get(key) != value:
            raise ValueError(f"Baseline evaluation mismatch for {key}; use the original project/environment")
    if (evaluation["selected_conditions"] != choices["selected_conditions"]
            or dev["reserved_evaluation_seeds"] != list(SEEDS)
            or set(SEEDS).intersection(dev["development_seeds"])):
        raise ValueError("Frozen parameter choices or development/evaluation split differ")
    selected = {c["selector"]: c["parameters"] for c in choices["selected_conditions"]
                if c["neural_update"] == "ipw"}
    if selected.get("original") != {} or selected.get("discounted") != {"discount_half_life": 10000}:
        raise ValueError("Expected original IPW and frozen H=10000 discounted IPW")
    print("Loading cached Covertype data and reproducing the existing preprocessing...", flush=True)
    X, labels, thresholds = load_data(project)
    hashes = {"data_sha256": base._array_hash(X, labels, thresholds),
              "dataset_sha256": base._array_hash(X, labels),
              "thresholds_sha256": base._array_hash(thresholds)}
    for protocol in (dev, evaluation):
        if (protocol["data_sha256"] != hashes["data_sha256"]
                or protocol["experiment_source_sha256"] != expected["experiment_source_sha256"]
                or protocol["python_version"] != platform.python_version()
                or protocol["numpy_version"] != np.__version__):
            raise ValueError("Data, source, or environment differs from the frozen comparison")
    runs = pd.read_csv(csv_path)
    rows = runs[(runs.neural_update == "ipw") & runs.selector.isin(["original", "discounted"])
                & runs.setting.isin(SETTINGS) & runs.seed.isin(SEEDS)]
    wanted = {(setting, selector, seed) for setting in SETTINGS
              for selector in ("original", "discounted") for seed in SEEDS}
    found = list(rows[["setting", "selector", "seed"]].itertuples(index=False, name=None))
    if len(found) != 40 or set(found) != wanted:
        raise ValueError("Expected exactly 40 unique completed NB2 baseline runs")
    records, blocks, caches = [], {}, []
    seen = set()
    for row in rows.sort_values(["setting", "selector", "seed"]).itertuples(index=False):
        path = relocated_cache(row.result_path, root)
        if path in seen:
            raise ValueError("Multiple baseline rows refer to one cache")
        seen.add(path)
        with np.load(path, allow_pickle=False) as saved:
            config = json.loads(saved["config_json"].item())
            rewards = saved["rewards"]
            check = {"implementation_sha256": expected["experiment_source_sha256"],
                     "dataset_sha256": hashes["dataset_sha256"], "thresholds_sha256": hashes["thresholds_sha256"],
                     "seed": int(row.seed), "selector": row.selector, "setting": row.setting,
                     "n_rounds": ROUNDS, "input_dim": 94, "n_samples": len(labels), "n_actions": 7,
                     "neural_update": "ipw", "neural_update_propensity": "selected_model_conditional",
                     "action_exploration": .005, "model_exploration": .1, "metric_window": WINDOW,
                     "model_specs": [list(x) for x in SPECS], "reset_period": None,
                     "change_interval": CHANGE_AFTER if row.setting == "abrupt" else None,
                     "discount_half_life": 10000.0 if row.selector == "discounted" else None,
                     "discount_factor": float(np.exp2(-1 / 10000)) if row.selector == "discounted" else 1.0,
                     "python_version": platform.python_version(), "numpy_version": np.__version__}
            for key, value in check.items():
                if config.get(key) != value:
                    raise ValueError(f"Baseline {path.name}: {key} differs")
            seeds = np.random.SeedSequence(int(row.seed)).spawn(16)
            if config["model_seeds"] != [int(child.generate_state(1)[0]) for child in seeds[1:]]:
                raise ValueError("Baseline neural initialization seeds differ")
            if row.stage != "frozen_parameter_evaluation" or int(row.n_rounds) != ROUNDS:
                raise ValueError("Expected frozen evaluation membership")
            if rewards.shape != (ROUNDS,) or not np.isin(rewards, [0, 1]).all():
                raise ValueError("Invalid baseline reward array")
            np.testing.assert_array_equal(saved["quantile_thresholds"], thresholds)
            computed = metrics(rewards, row.setting)
            for name in ("total_reward", "mean_reward", "final_window_reward"):
                if not np.isclose(computed[name], getattr(row, name), rtol=0, atol=1e-12):
                    raise ValueError(f"Baseline summary mismatch: {name}")
            if row.setting == "abrupt" and not np.isclose(
                    computed["post_change_reward"], row.mean_first_100k_after_change, rtol=0, atol=1e-12):
                raise ValueError("Baseline post-change window mismatch")
            method = "NB2-" + row.selector
            record = dict(method=method, setting=row.setting, seed=int(row.seed), n_rounds=ROUNDS,
                          elapsed_seconds=float(saved["elapsed_seconds"]), result_path=str(path), **computed)
            records.append(record)
            blocks[(row.setting, method, int(row.seed))] = rewards.reshape(-1, BLOCK).mean(axis=1)
        caches.append({"path": path.relative_to(root).as_posix(), "sha256": file_hash(path)})
    protocol = {
        "stage": "supplementary_nb3_comparison", "analysis_status": "Specified after inspecting earlier results",
        "neural_update": "ipw", "n_rounds": ROUNDS, "seeds": list(SEEDS), "settings": list(SETTINGS),
        "new_run_count": 20, "reused_nb2_count": 40, "change_after_round": CHANGE_AFTER,
        "metric_window": WINDOW, "primary_supplementary_metric": "Abrupt post-change reward",
        "nb3_credit": "All K EXP3 rows receive shared observed reward, each credits its own sampled model",
        "neural_propensity": "Action probability conditional on complete sampled-model vector",
        "action_rng": "default_rng(SeedSequence([seed, 0x4E4233]))",
        "model_specs": [list(x) for x in SPECS], "model_exploration": .1, "action_exploration": .005,
        "base_source_sha256": file_hash(base.__file__), "nb3_source_sha256": file_hash(__file__),
        "selected_parameters_sha256": file_hash(choices_path), "evaluation_protocol_sha256": file_hash(evaluation_path),
        "baseline_summary_sha256": file_hash(csv_path), "baseline_caches": caches,
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "interval_method": "Paired seed-level percentile bootstrap; unadjusted",
        "parameter_selection": "None; original NB3 exploration parameters; existing NB2 H retained",
        **hashes,
    }
    print("PASS: data, environment, frozen parameters, and all 40 existing NB2 caches verified.", flush=True)
    return X, labels, thresholds, protocol, records, blocks


def run_nb3(X, labels, thresholds, *, setting, seed, directory, protocol_hash,
            n_rounds=ROUNDS, change_after=CHANGE_AFTER, metric_window=WINDOW,
            progress_interval=100_000, read_only=False):
    """One fresh NB3 run or exact cache read. Small horizons support checks."""
    if setting not in SETTINGS or n_rounds < 1 or change_after < 1:
        raise ValueError("Invalid setting or horizon")
    directory = Path(directory)
    config = {"method": "NB3", "setting": setting, "seed": int(seed), "n_rounds": int(n_rounds),
              "change_after": int(change_after), "metric_window": int(metric_window),
              "protocol_sha256": protocol_hash, "neural_update": "ipw",
              "dataset_sha256": base._array_hash(X, labels),
              "thresholds_sha256": base._array_hash(thresholds)}
    config_json = canonical(config)
    tag = hashlib.sha256(config_json.encode()).hexdigest()[:12]
    path = directory / f"nb3_ipw_{setting}_T{n_rounds}_seed{seed}_{tag}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["config_json"].item() != config_json:
                raise ValueError("NB3 cache configuration mismatch")
            rewards = saved["rewards"]
            if rewards.shape != (n_rounds,) or not np.isin(rewards, [0, 1]).all():
                raise ValueError("NB3 cache incomplete or invalid")
            elapsed = float(saved["elapsed_seconds"])
        print(f"Loaded completed NB3 run: {setting}, seed {seed}", flush=True)
    else:
        if read_only:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        agent = NeuralBandit3(input_dim=X.shape[1], n_actions=7, model_specs=SPECS, seed=seed)
        env = base.ClassificationBanditEnv(X, labels, seed=seed, n_actions=7,
                                           change_interval=change_after if setting == "abrupt" else None)
        rewards = np.empty(n_rounds, dtype=np.uint8)
        actions = np.empty(n_rounds, dtype=np.uint8)
        selected = np.empty((n_rounds, 7), dtype=np.uint8)
        action_p = np.empty(n_rounds)
        times, snapshots = [0], [agent.model_probabilities().copy()]
        print(f"Starting NB3 / {setting}, seed {seed}, {n_rounds:,} rounds", flush=True)
        start = perf_counter()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for t in range(n_rounds):
                context = env.get_context()
                action, decision = agent.choose_action(context)
                reward = env.step(action)
                agent.update(context, action, reward, decision)
                rewards[t], actions[t] = reward, action
                selected[t] = decision["selected_models"]
                action_p[t] = decision["action_probability"]
                done = t + 1
                if done % 1000 == 0 or done == n_rounds:
                    times.append(done)
                    snapshots.append(agent.model_probabilities().copy())
                if done % progress_interval == 0 or done == n_rounds:
                    if not np.isfinite(agent.log_weights).all() or any(
                            not np.isfinite(m.W_hidden).all() or not np.isfinite(m.W_output).all()
                            for m in agent.models):
                        raise FloatingPointError("Nonfinite NB3 parameters")
                    elapsed = perf_counter() - start
                    eta = elapsed / done * (n_rounds - done)
                    print(f"  {done:,}/{n_rounds:,} | recent reward {rewards[max(0, done-WINDOW):done].mean():.4f}"
                          f" | elapsed {elapsed/60:.1f} min | ETA {eta/60:.1f} min", flush=True)
        elapsed = perf_counter() - start
        snapshots = np.asarray(snapshots)
        if not np.isfinite(snapshots).all() or not np.allclose(snapshots.sum(axis=2), 1):
            raise FloatingPointError("Invalid NB3 probability history")
        params = {f"W_{kind}_{i}": getattr(model, f"W_{kind}")
                  for i, model in enumerate(agent.models) for kind in ("hidden", "output")}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, rewards=rewards, actions=actions, selected_models=selected,
                                    action_probabilities=action_p, probability_rounds=np.asarray(times),
                                    model_probability_history=snapshots, final_log_weights=agent.log_weights,
                                    quantile_thresholds=thresholds, elapsed_seconds=elapsed,
                                    config_json=config_json, **params)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"Saved {path.name}", flush=True)
    record = dict(method="NB3", setting=setting, seed=int(seed), n_rounds=int(n_rounds),
                  result_path=str(path.resolve()), elapsed_seconds=elapsed,
                  **metrics(rewards, setting, metric_window, change_after))
    block_rewards = rewards.reshape(-1, BLOCK).mean(axis=1) if n_rounds % BLOCK == 0 else None
    return record, block_rewards


def summarize(records, blocks, output):
    """Requires all 60 paired runs; never treats rounds as independent seeds."""
    output = Path(output)
    frame = pd.DataFrame(records)
    expected = {(setting, method, seed) for setting in SETTINGS for method in METHODS for seed in SEEDS}
    found = list(frame[["setting", "method", "seed"]].itertuples(index=False, name=None))
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("Final summaries require all 20 NB3 and 40 matched NB2 runs")
    aggregate = frame.groupby(["setting", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"), overall_mean=("mean_reward", "mean"),
        overall_std=("mean_reward", "std"), post_change_mean=("post_change_reward", "mean"),
        post_change_std=("post_change_reward", "std"), final_window_mean=("final_window_reward", "mean"),
        final_window_std=("final_window_reward", "std"), mean_runtime_seconds=("elapsed_seconds", "mean"))
    contrasts = []
    for setting in SETTINGS:
        metrics_to_use = ["mean_reward", "final_window_reward"]
        if setting == "abrupt":
            metrics_to_use.append("post_change_reward")
        for metric in metrics_to_use:
            paired = frame[frame.setting == setting].pivot(index="seed", columns="method", values=metric).loc[list(SEEDS)]
            for left, right in [("NB3", "NB2-original"), ("NB2-discounted", "NB3")]:
                diff = (paired[left] - paired[right]).to_numpy()
                if not np.isfinite(diff).all():
                    raise ValueError("Nonfinite paired metric")
                rng = np.random.default_rng(BOOTSTRAP_SEED)
                draws = rng.integers(0, len(SEEDS), size=(BOOTSTRAP_RESAMPLES, len(SEEDS)))
                low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                contrasts.append(dict(setting=setting, metric=metric, comparison=f"{left} minus {right}",
                                      n_seeds=len(SEEDS), mean_difference=float(diff.mean()),
                                      ci_95_low=float(low), ci_95_high=float(high),
                                      analysis="Supplementary; unadjusted", bootstrap_seed=BOOTSTRAP_SEED,
                                      bootstrap_resamples=BOOTSTRAP_RESAMPLES))
    atomic_text(output / "aggregate_summary.csv", aggregate.to_csv(index=False))
    atomic_text(output / "paired_comparisons.csv", pd.DataFrame(contrasts).to_csv(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
    colors = {"NB2-original": "#555555", "NB2-discounted": "#0072B2", "NB3": "#009E73"}
    for ax, setting in zip(axes, ("stationary", "abrupt")):
        for method in METHODS:
            values = np.asarray([blocks[(setting, method, seed)] for seed in SEEDS])
            mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
            rounds = np.arange(1, len(mean) + 1) * BLOCK
            ax.plot(rounds, mean, label=method, color=colors[method], linewidth=1)
            ax.fill_between(rounds, np.maximum(0, mean-sd), np.minimum(1, mean+sd),
                            color=colors[method], alpha=.12)
        if setting == "abrupt":
            ax.axvline(CHANGE_AFTER, color="black", linestyle="--", linewidth=.7)
        ax.set_title(setting.title())
        ax.set_xlabel("Completed rounds")
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean reward / 10,000 rounds")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Supplementary IPW comparison: 10 seeds; shading = +/-1 SD", fontsize=9)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"nb3_comparison.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Complete: aggregate_summary.csv, paired_comparisons.csv, nb3_comparison.png/.pdf", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("check", "preflight", "first", "all", "summarize"), default="check")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "check":
        check_implementation()
        return
    X, labels, thresholds, protocol, baseline_records, blocks = preflight(args.project_dir)
    if args.stage == "preflight":
        return
    output = (args.output_dir or args.project_dir / "results/nb3_comparison").resolve()
    protocol_path = output / "nb3_protocol.json"
    protocol_text = canonical(protocol)
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("NB3 protocol changed. Preserve existing outputs and use a new --output-dir.")
    elif args.stage == "summarize":
        raise FileNotFoundError("No existing NB3 protocol; run --stage first or all first")
    else:
        atomic_text(protocol_path, json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    protocol_hash = hashlib.sha256(protocol_text.encode()).hexdigest()
    records = list(baseline_records)
    completed = 0
    for setting in SETTINGS:
        for seed in SEEDS:
            permitted = args.stage == "all" or (args.stage == "first" and setting == "abrupt" and seed == 100)
            result = run_nb3(X, labels, thresholds, setting=setting, seed=seed,
                             directory=output / "runs", protocol_hash=protocol_hash, read_only=not permitted)
            if result is not None:
                record, rewards_by_block = result
                records.append(record)
                blocks[(setting, "NB3", seed)] = rewards_by_block
                completed += 1
                atomic_text(output / "run_summary.csv", pd.DataFrame(records).to_csv(index=False))
    if completed == 20:
        summarize(records, blocks, output)
    else:
        print(f"Saved {completed}/20 completed NB3 runs. No final comparison or confidence interval yet.")
        print("Continue with --stage all; completed runs will be reused.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, OSError, AssertionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
