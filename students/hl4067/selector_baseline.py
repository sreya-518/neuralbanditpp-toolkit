"""EXP3.S selector baseline for the existing NeuralBandit2 experiments.

Reference: Auer, Cesa-Bianchi, Freund, and Schapire (2002), Figure 6.
https://www.schapire.net/papers/AuerCeFrSc01.pdf
DOI: 10.1137/S0097539701398375

For M committee members, with unobserved reward estimates equal to zero:
  w_j(t+1) = w_j(t) exp(gamma * rhat_j(t) / M)
             + (e * alpha / M) * sum_i w_i(t).
The sharing term uses the weight sum BEFORE the reward update. Computation is
in log space. Gamma remains 0.1 to match the other selectors; this is not the
theoretically tuned gamma from the paper's corollaries. Neural training uses
the unchanged project implementation. No regret guarantee for the jointly
learning neural committee is asserted.

This supplementary baseline is added after inspecting the core evaluation.
Its parameters are selected ONLY on development seeds 10, 11, 12, with the
same post-change metric and three-value budget as the previous alternatives.
Existing primary results and frozen alternative parameters are preserved.
"""

import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import nb2_experiments as base

ROUNDS = 1_000_000
CHANGE_INTERVAL = 500_000
DEVELOPMENT_SEEDS = (10, 11, 12)
EVALUATION_SEEDS = tuple(range(100, 110))
SHARE_ALPHAS = (1e-7, 1e-6, 1e-5)
RULES = ("ipw", "sgd")
SETTINGS = ("abrupt", "stationary")
SELECTORS = ("original", "discounted", "reset", "exp3s")
POST_METRIC = "mean_first_100k_after_change"


def exp3s_log_update(log_weights, selected, reward, probability, gamma, alpha):
    """Figure 6 recurrence; alpha=0 is supported for equivalence checks."""
    updated = log_weights.copy()
    updated[selected] += (gamma / len(updated)) * (reward / probability)
    if alpha > 0:
        old_log_sum = np.logaddexp.reduce(log_weights)
        log_share = 1.0 + np.log(alpha) - np.log(len(updated)) + old_log_sum
        updated = np.logaddexp(updated, log_share)
    updated -= updated.max()
    return updated


class Exp3SCommittee(base.NeuralBandit2):
    def __init__(self, *args, neural_update="ipw", share_alpha=1e-6, **kwargs):
        if neural_update not in RULES:
            raise ValueError("Unknown neural update rule.")
        if not np.isfinite(share_alpha) or share_alpha < 0:
            raise ValueError("share_alpha must be finite and nonnegative.")
        super().__init__(*args, **kwargs)
        self.neural_update = neural_update
        self.share_alpha = float(share_alpha)

    def update(self, context, action, reward, decision):
        divisor = decision["action_probability"] if self.neural_update == "ipw" else 1.0
        for model in self.models:
            model.update(context, action, reward, action_probability=divisor)
        self.log_weights = exp3s_log_update(
            self.log_weights, decision["model_index"], reward,
            decision["model_probability"], self.model_exploration, self.share_alpha
        )


def _write_text(path, text):
    path = Path(path)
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


def _write_json(path, value):
    _write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")


def _save_npz(path, **arrays):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run(X, labels, thresholds, *, rule, seed, setting, alpha, stage,
         directory, data_hash, verbose):
    interval = CHANGE_INTERVAL if setting == "abrupt" else None
    env = base.ClassificationBanditEnv(X, labels, n_actions=7, seed=seed,
                                      change_interval=interval)
    agent = Exp3SCommittee(input_dim=X.shape[1], n_actions=7, seed=seed,
                          neural_update=rule, share_alpha=alpha,
                          action_exploration=0.005, model_exploration=0.1)
    config = {
        "stage": stage, "selector": "exp3s", "neural_update": rule,
        "seed": int(seed), "setting": setting, "n_rounds": ROUNDS,
        "change_interval": interval, "share_alpha": float(alpha),
        "sharing_formula": "(e * alpha / M) * sum of pre-update weights",
        "action_exploration": 0.005, "model_exploration": 0.1,
        "model_specs": [list(spec) for spec in agent.model_specs],
        "model_seeds": agent.model_seeds, "data_sha256": data_hash,
        "base_source_sha256": hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        "baseline_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "platform": platform.platform(), "probability_log_interval": 1000,
        "metric_window": 100_000,
    }
    config_json = json.dumps(config, sort_keys=True)
    config_id = hashlib.sha256(config_json.encode()).hexdigest()[:12]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"nb2_{rule}_exp3s_{setting}_T{ROUNDS}_seed{seed}_{config_id}.npz"

    def summarize(reward, elapsed):
        return dict(base._summary(config, reward, elapsed, path), share_alpha=float(alpha),
                    stage=stage, configuration=f"share_alpha_{alpha:.0e}")

    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["config_json"].item() != config_json or saved["rewards"].shape != (ROUNDS,):
                raise ValueError("Incomplete or mismatched baseline cache.")
            result = summarize(saved["rewards"], float(saved["elapsed_seconds"]))
        if verbose:
            print(f"Loaded completed result: {path.name}", flush=True)
        return result

    rewards = np.empty(ROUNDS, dtype=np.uint8)
    actions = np.empty(ROUNDS, dtype=np.int64)
    model_ids = np.empty(ROUNDS, dtype=np.uint8)
    action_probabilities = np.empty(ROUNDS, dtype=np.float64)
    model_probabilities = np.empty(ROUNDS, dtype=np.float64)
    snapshot_rounds = [0]
    snapshots = [agent.model_probabilities().copy()]
    start = perf_counter()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t in range(ROUNDS):
            context = env.get_context()
            action, decision = agent.choose_action(context)
            reward = env.step(action)
            agent.update(context, action, reward, decision)
            rewards[t], actions[t] = reward, action
            model_ids[t] = decision["model_index"]
            action_probabilities[t] = decision["action_probability"]
            model_probabilities[t] = decision["model_probability"]
            completed = t+1
            if completed % 1000 == 0 or completed == ROUNDS:
                snapshot_rounds.append(completed)
                snapshots.append(agent.model_probabilities().copy())
            if completed % 100_000 == 0 or completed == ROUNDS:
                if not np.isfinite(agent.log_weights).all():
                    raise FloatingPointError("Non-finite selector weights.")
                for model in agent.models:
                    if not np.isfinite(model.W_hidden).all() or not np.isfinite(model.W_output).all():
                        raise FloatingPointError("Non-finite neural parameters.")
                if verbose:
                    elapsed = perf_counter()-start
                    recent = rewards[max(0, completed-100_000):completed].mean()
                    print(f"Round {completed:,} | Recent reward: {recent:.4f} | "
                          f"Elapsed: {elapsed/60:.1f} min | "
                          f"ETA: {elapsed/completed*(ROUNDS-completed)/60:.1f} min", flush=True)
    elapsed = perf_counter()-start
    snapshots = np.asarray(snapshots)
    if not np.isfinite(snapshots).all() or not np.allclose(snapshots.sum(axis=1), 1):
        raise FloatingPointError("Invalid selector probabilities.")
    parameters = {}
    for index, model in enumerate(agent.models):
        parameters[f"W_hidden_{index}"] = model.W_hidden
        parameters[f"W_output_{index}"] = model.W_output
    _save_npz(path, rewards=rewards, actions=actions, selected_models=model_ids,
              action_probabilities=action_probabilities,
              selected_model_probabilities=model_probabilities,
              probability_rounds=np.asarray(snapshot_rounds),
              model_probability_history=snapshots, final_log_weights=agent.log_weights,
              change_points=np.array([], dtype=np.int64) if interval is None
                  else np.arange(interval, ROUNDS, interval),
              quantile_thresholds=thresholds, config_json=config_json,
              elapsed_seconds=elapsed, **parameters)
    return summarize(rewards, elapsed)


def _select_alphas(records):
    runs = pd.DataFrame(records)
    actual = list(runs[["neural_update", "share_alpha", "seed"]]
                  .itertuples(index=False, name=None))
    expected = {(r, a, s) for r in RULES for a in SHARE_ALPHAS for s in DEVELOPMENT_SEEDS}
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Alpha selection requires all development runs with no duplicates.")
    if not np.isfinite(runs[[POST_METRIC, "mean_reward"]].to_numpy()).all():
        raise ValueError("Invalid development metric.")
    summary = runs.groupby(["neural_update", "share_alpha"], as_index=False).agg(
        n_seeds=("seed", "nunique"), post_change_mean=(POST_METRIC, "mean"),
        post_change_std=(POST_METRIC, "std"), overall_mean=("mean_reward", "mean"),
    )
    chosen = {}
    for rule in RULES:
        best = summary[summary.neural_update==rule].sort_values(
            ["post_change_mean", "overall_mean", "share_alpha"],
            ascending=[False, False, True], kind="stable").iloc[0]
        chosen[rule] = float(best.share_alpha)
    return summary, chosen


def _compare(records):
    runs = pd.DataFrame(records)
    actual = list(runs[["setting", "neural_update", "selector", "seed"]]
                  .itertuples(index=False, name=None))
    expected = {(e,r,m,s) for e in SETTINGS for r in RULES
                for m in SELECTORS for s in EVALUATION_SEEDS}
    if len(actual)!=len(expected) or set(actual)!=expected:
        raise ValueError("Comparison requires 160 complete unique paired runs.")
    summary = runs.groupby(["setting", "neural_update", "selector"], as_index=False).agg(
        n_seeds=("seed", "nunique"), overall_mean=("mean_reward", "mean"),
        overall_std=("mean_reward", "std"), post_change_mean=(POST_METRIC, "mean"),
        post_change_std=(POST_METRIC, "std"),
        final_window_mean=("final_window_reward", "mean"),
        mean_runtime_seconds=("elapsed_seconds", "mean"),
    )
    paired_rows = []
    for setting in SETTINGS:
        for rule in RULES:
            part = runs[(runs.setting==setting)&(runs.neural_update==rule)]
            metrics = ["mean_reward", "final_window_reward"]
            if setting=="abrupt":
                metrics.append(POST_METRIC)
            for metric in metrics:
                wide = part.pivot(index="seed", columns="selector", values=metric)
                wide = wide.loc[list(EVALUATION_SEEDS), list(SELECTORS)]
                if not np.isfinite(wide.to_numpy()).all():
                    raise ValueError("Missing or invalid paired metric.")
                for other in ("original", "discounted", "reset"):
                    difference = (wide["exp3s"]-wide[other]).to_numpy()
                    rng = np.random.default_rng(20261130)
                    indices = rng.integers(0,len(difference),size=(10_000,len(difference)))
                    low, high = np.quantile(difference[indices].mean(axis=1), [0.025,0.975])
                    paired_rows.append({
                        "setting": setting, "neural_update": rule, "metric": metric,
                        "comparison": f"exp3s minus {other}", "n_seeds": len(difference),
                        "mean_difference": float(difference.mean()),
                        "ci_95_low": float(low), "ci_95_high": float(high),
                        "analysis_status": "Supplementary baseline comparison",
                        "interval_method": "Paired seed-level percentile bootstrap; unadjusted",
                        "bootstrap_resamples": 10_000, "bootstrap_seed": 20261130,
                    })
    return summary, pd.DataFrame(paired_rows)


def run_baseline_study(X, labels, *, quantile_thresholds,
                       core_evaluation_dir="results/selector_evaluation",
                       output_dir="results/selector_baseline", verbose=True):
    """Tune 18 baseline runs, freeze alpha, evaluate 40 runs, reuse the core 120."""
    X, labels, thresholds = np.asarray(X), np.asarray(labels), np.asarray(quantile_thresholds)
    if X.ndim!=2 or X.shape[1]!=94 or len(X)==0 or labels.shape!=(len(X),):
        raise ValueError("Expected 94-feature contexts with matching labels.")
    if not np.isin(X,[0,1]).all() or not np.issubdtype(labels.dtype,np.integer) or not np.isin(labels,range(7)).all():
        raise ValueError("Expected binary contexts and integer labels 0 to 6.")
    if thresholds.shape!=(10,4) or not np.isfinite(thresholds).all():
        raise ValueError("Expected finite preprocessing thresholds with shape (10,4).")
    labels = labels.astype(np.int64, copy=False)
    core_dir = Path(core_evaluation_dir)
    core_protocol_bytes = (core_dir/"evaluation_protocol.json").read_bytes()
    core_protocol = json.loads(core_protocol_bytes)
    core_csv_bytes = (core_dir/"run_summary.csv").read_bytes()
    core = pd.read_csv(core_dir/"run_summary.csv")
    source_hash = hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    data_hash = base._array_hash(X,labels,thresholds)
    if source_hash!=core_protocol["experiment_source_sha256"] or data_hash!=core_protocol["data_sha256"]:
        raise ValueError("Data or base implementation changed since the core evaluation.")
    if (core_protocol["seeds"]!=list(EVALUATION_SEEDS)
            or core_protocol["n_rounds"]!=ROUNDS
            or core_protocol["abrupt_change_after_round"]!=CHANGE_INTERVAL):
        raise ValueError("Core evaluation settings do not match this baseline protocol.")
    if (np.__version__!=core_protocol["numpy_version"]
            or platform.python_version()!=core_protocol["python_version"]):
        raise ValueError("Use the same Python and NumPy versions as the core evaluation.")
    core_keys = list(core[["setting","neural_update","selector","seed"]]
                     .itertuples(index=False,name=None))
    expected_core = {(e,r,m,s) for e in SETTINGS for r in RULES
                     for m in SELECTORS[:-1] for s in EVALUATION_SEEDS}
    if len(core_keys)!=120 or set(core_keys)!=expected_core or not (core.n_rounds==ROUNDS).all():
        raise ValueError("The existing core evaluation must contain all 120 unique runs.")
    if set(DEVELOPMENT_SEEDS)&set(EVALUATION_SEEDS):
        raise ValueError("Development and evaluation seeds overlap.")
    directory = Path(output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    protocol = {
        "stage": "Supplementary EXP3.S baseline added after inspecting core evaluation",
        "source": "Auer et al. (2002), Figure 6; DOI 10.1137/S0097539701398375",
        "core_primary_result": "Preserved; these comparisons do not replace the primary test",
        "share_alpha_grid": list(SHARE_ALPHAS), "model_exploration": 0.1,
        "alpha_grid_rationale": "One decade below and above 1/T for T=1,000,000",
        "development_seeds": list(DEVELOPMENT_SEEDS), "evaluation_seeds": list(EVALUATION_SEEDS),
        "n_rounds": ROUNDS, "change_interval": CHANGE_INTERVAL,
        "selection_metric": POST_METRIC,
        "selection_rule": "Maximize development seed mean, then overall mean, then smaller alpha",
        "selection_scope": "Separate alpha for IPW and SGD; no evaluation-based selection",
        "existing_alternative_parameters": core_protocol["selected_conditions"],
        "core_protocol_sha256": hashlib.sha256(core_protocol_bytes).hexdigest(),
        "core_summary_sha256": hashlib.sha256(core_csv_bytes).hexdigest(),
        "base_source_sha256": source_hash, "data_sha256": data_hash,
        "baseline_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "platform": platform.platform(),
    }
    protocol_path = directory/"baseline_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=protocol:
            raise ValueError("Baseline protocol changed; refusing to mix results.")
    else:
        _write_json(protocol_path,protocol)

    development = []
    for seed in DEVELOPMENT_SEEDS:
        for rule in RULES:
            for alpha in SHARE_ALPHAS:
                if verbose:
                    print(f"\nDevelopment {len(development)+1}/18: {rule}, "
                          f"alpha={alpha:g}, seed={seed}",flush=True)
                row = _run(X,labels,thresholds,rule=rule,seed=seed,setting="abrupt",
                           alpha=alpha,stage="development",directory=directory/"runs",
                           data_hash=data_hash,verbose=verbose)
                development.append(row)
                _write_text(directory/"development_runs.csv",pd.DataFrame(development).to_csv(index=False))
    development_summary, chosen = _select_alphas(development)
    _write_text(directory/"development_summary.csv",development_summary.to_csv(index=False))
    frozen = {"share_alpha_by_neural_update":chosen,"selection_metric":POST_METRIC,
              "development_seeds":list(DEVELOPMENT_SEEDS)}
    chosen_path = directory/"selected_baseline_parameters.json"
    if chosen_path.exists() and json.loads(chosen_path.read_text())!=frozen:
        raise ValueError("Previously frozen baseline parameters disagree with development results.")
    _write_json(chosen_path,frozen)
    if verbose:
        print(f"\nFrozen EXP3.S alpha: {chosen}",flush=True)

    evaluation = []
    for setting in SETTINGS:
        for seed in EVALUATION_SEEDS:
            for rule in RULES:
                if verbose:
                    print(f"\nBaseline evaluation {len(evaluation)+1}/40: "
                          f"{setting}, {rule}, seed={seed}",flush=True)
                row = _run(X,labels,thresholds,rule=rule,seed=seed,setting=setting,
                           alpha=chosen[rule],stage="supplementary_evaluation",
                           directory=directory/"runs",data_hash=data_hash,verbose=verbose)
                evaluation.append(row)
                _write_text(directory/"baseline_evaluation_runs.csv",pd.DataFrame(evaluation).to_csv(index=False))
    combined = pd.concat([core,pd.DataFrame(evaluation)],ignore_index=True)
    summary, paired = _compare(combined)
    _write_text(directory/"combined_evaluation_runs.csv",combined.to_csv(index=False))
    _write_text(directory/"combined_summary.csv",summary.to_csv(index=False))
    _write_text(directory/"paired_baseline_comparisons.csv",paired.to_csv(index=False))
    if verbose:
        print("\nCompleted 18 development and 40 baseline evaluation runs.",flush=True)
        print("Reused all 120 original evaluation runs without retraining.",flush=True)
        print(f"Results saved: {directory.resolve()}",flush=True)
    return development_summary, summary, paired
