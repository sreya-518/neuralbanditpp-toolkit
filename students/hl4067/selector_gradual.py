"""Frozen-parameter gradual-drift extension of the NB2 selector study.

All four selectors keep their parameters selected on abrupt development runs.
This setting was motivated before evaluation; its precise transition schedule
and analysis windows are fixed here after inspecting the earlier results.
It is a supplementary analysis, not a replacement for the core primary test.

Rounds 1..500,000 use the original label mapping. During the next 100,000
rounds, the probability of using (label + 1) % 7 rises from 1/100,000 to 1.
Rounds 600,001 onward always use the new mapping. A separate seeded RNG draws
the entire mapping sequence in advance; it is identical for all methods with
the same seed and never exposed to their learning updates.

Primary adaptation metric for this extension: mean reward in rounds
600,001..700,000, AFTER the transition ends. Transition-period reward is
reported separately. These metrics must not be conflated with abrupt-change
first-100k reward. Evaluation remains on the same transductively preprocessed
Covertype dataset, not held-out sample generalization.
"""

import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import nb2_experiments as base
import selector_baseline as baseline

ROUNDS = 1_000_000
TRANSITION_START = 500_000
TRANSITION_LENGTH = 100_000
METRIC_WINDOW = 100_000
SEEDS = tuple(range(100, 110))
RULES = ("ipw", "sgd")
SELECTORS = ("original", "discounted", "reset", "exp3s")
DRIFT_SEED_TAG = 0x47524144
BOOTSTRAP_SEED = 20261130
BOOTSTRAP_RESAMPLES = 10_000


class GradualBanditEnv(base.ClassificationBanditEnv):
    """Keep the existing context stream; change only the reward mapping."""
    def __init__(self, X, labels, *, seed, n_rounds=ROUNDS,
                 transition_start=TRANSITION_START,
                 transition_length=TRANSITION_LENGTH):
        if not 0 <= transition_start < transition_start+transition_length <= n_rounds:
            raise ValueError("Transition must fit inside the stream.")
        super().__init__(X, labels, n_actions=7, seed=seed, change_interval=None)
        self._label_shifts = np.zeros(n_rounds, dtype=np.uint8)
        end = transition_start+transition_length
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), DRIFT_SEED_TAG]))
        mixture = np.arange(1, transition_length+1, dtype=np.float64)/transition_length
        self._label_shifts[transition_start:end] = rng.random(transition_length) < mixture
        self._label_shifts[end:] = 1
        self.drift_sha256 = base._array_hash(self._label_shifts)
        self.context_stream_sha256 = base._array_hash(
            self._order, np.asarray([self._start], dtype=np.int64)
        )

    def step(self, action):
        if not self._context_ready:
            raise RuntimeError("Call get_context() before step().")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions:
            raise ValueError("Invalid action index.")
        if self.t >= len(self._label_shifts):
            raise RuntimeError("The configured stream is exhausted.")
        target = (self._labels[self._current_index] + self._label_shifts[self.t]) % self.n_actions
        reward = float(action == target)
        self.t += 1
        self._context_ready = False
        return reward


def _agent(input_dim, seed, rule, selector, parameters):
    shared = dict(input_dim=input_dim, n_actions=7, seed=seed,
                  action_exploration=0.005, model_exploration=0.1)
    if selector == "exp3s":
        return baseline.Exp3SCommittee(neural_update=rule, **parameters, **shared)
    discount = 1.0
    if selector == "discounted":
        discount = float(np.exp2(-1.0 / parameters["discount_half_life"]))
    return base.SelectorCommittee(selector=selector, neural_update=rule,
        discount_factor=discount, reset_period=parameters.get("reset_period"), **shared)


def _run(X, labels, thresholds, *, rule, selector, seed, parameters,
         directory, protocol, verbose):
    env = GradualBanditEnv(X, labels, seed=seed, n_rounds=ROUNDS,
                          transition_start=TRANSITION_START,
                          transition_length=TRANSITION_LENGTH)
    agent = _agent(X.shape[1], seed, rule, selector, parameters)
    config = dict(protocol, neural_update=rule, selector=selector, seed=int(seed),
                  parameters=parameters, drift_sha256=env.drift_sha256,
                  context_stream_sha256=env.context_stream_sha256,
                  model_specs=[list(spec) for spec in agent.model_specs],
                  model_seeds=agent.model_seeds)
    config_json = json.dumps(config, sort_keys=True)
    config_id = hashlib.sha256(config_json.encode()).hexdigest()[:12]
    run_dir = directory/"runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir/f"nb2_{rule}_{selector}_gradual_T{ROUNDS}_seed{seed}_{config_id}.npz"
    end = TRANSITION_START+TRANSITION_LENGTH

    def summarize(rewards, elapsed):
        return dict(
            setting="gradual", neural_update=rule, selector=selector, seed=int(seed),
            n_rounds=len(rewards), total_reward=int(rewards.sum()),
            mean_reward=float(rewards.mean()),
            pre_transition_reward=float(rewards[TRANSITION_START-METRIC_WINDOW:TRANSITION_START].mean()),
            transition_reward=float(rewards[TRANSITION_START:end].mean()),
            post_transition_reward=float(rewards[end:end+METRIC_WINDOW].mean()),
            final_window_reward=float(rewards[-METRIC_WINDOW:].mean()),
            elapsed_seconds=float(elapsed), result_path=str(path.resolve()),
            stage="supplementary_frozen_gradual_evaluation",
            drift_sha256=env.drift_sha256,
            context_stream_sha256=env.context_stream_sha256,
        )

    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["config_json"].item()!=config_json or saved["rewards"].shape!=(ROUNDS,):
                raise ValueError("Incomplete or mismatched gradual cache.")
            result = summarize(saved["rewards"], float(saved["elapsed_seconds"]))
        if verbose:
            print(f"Loaded completed result: {path.name}", flush=True)
        return result

    env_dir = directory/"environment"
    env_dir.mkdir(exist_ok=True)
    env_path = env_dir/f"mapping_seed{seed}_{env.drift_sha256[:12]}.npz"
    if not env_path.exists():
        baseline._save_npz(env_path, label_shifts=env._label_shifts,
                          transition_start=TRANSITION_START, transition_end=end,
                          drift_sha256=env.drift_sha256)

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
    weights = {}
    for index, model in enumerate(agent.models):
        weights[f"W_hidden_{index}"] = model.W_hidden
        weights[f"W_output_{index}"] = model.W_output
    baseline._save_npz(path, rewards=rewards, actions=actions, selected_models=model_ids,
        action_probabilities=action_probabilities, selected_model_probabilities=model_probabilities,
        probability_rounds=np.asarray(snapshot_rounds), model_probability_history=snapshots,
        final_log_weights=agent.log_weights, transition_start=TRANSITION_START,
        transition_end=end, drift_sha256=env.drift_sha256,
        reset_rounds=np.arange(parameters["reset_period"], ROUNDS+1, parameters["reset_period"])
            if selector=="reset" else np.array([], dtype=np.int64),
        quantile_thresholds=thresholds, config_json=config_json,
        elapsed_seconds=elapsed, **weights)
    return summarize(rewards, elapsed)


def summarize_gradual(records):
    runs = pd.DataFrame(records)
    expected = {(r,m,s) for r in RULES for m in SELECTORS for s in SEEDS}
    actual = list(runs[["neural_update","selector","seed"]].itertuples(index=False,name=None))
    if len(actual)!=len(expected) or set(actual)!=expected:
        raise ValueError("Expected 80 complete unique gradual runs.")
    metrics = ["mean_reward","transition_reward","post_transition_reward","final_window_reward"]
    if not np.isfinite(runs[metrics].to_numpy()).all():
        raise ValueError("Invalid gradual evaluation metrics.")
    for column in ("drift_sha256", "context_stream_sha256"):
        if not (runs.groupby("seed")[column].nunique()==1).all():
            raise ValueError("Methods did not share the same exogenous environment.")
    summary = runs.groupby(["neural_update","selector"],as_index=False).agg(
        n_seeds=("seed","nunique"), overall_mean=("mean_reward","mean"),
        overall_std=("mean_reward","std"), transition_mean=("transition_reward","mean"),
        transition_std=("transition_reward","std"),
        post_transition_mean=("post_transition_reward","mean"),
        post_transition_std=("post_transition_reward","std"),
        final_window_mean=("final_window_reward","mean"),
        mean_runtime_seconds=("elapsed_seconds","mean"),
    )
    rows = []
    comparisons = [("discounted","original"),("reset","original"),("exp3s","original"),
                   ("discounted","reset"),("discounted","exp3s"),("exp3s","reset")]
    for rule in RULES:
        part = runs[runs.neural_update==rule]
        for metric in metrics:
            wide = part.pivot(index="seed",columns="selector",values=metric).loc[list(SEEDS)]
            for left,right in comparisons:
                difference = (wide[left]-wide[right]).to_numpy()
                rng = np.random.default_rng(BOOTSTRAP_SEED)
                index = rng.integers(0,len(SEEDS),size=(BOOTSTRAP_RESAMPLES,len(SEEDS)))
                low,high = np.quantile(difference[index].mean(axis=1),[0.025,0.975])
                rows.append(dict(neural_update=rule, metric=metric,
                    comparison=f"{left} minus {right}", n_seeds=len(SEEDS),
                    mean_difference=float(difference.mean()), ci_95_low=float(low), ci_95_high=float(high),
                    primary_for_this_extension=(rule=="ipw" and metric=="post_transition_reward"
                                               and (left,right)==("discounted","original")),
                    analysis_status="Supplementary gradual-drift analysis",
                    interval_method="Paired seed-level percentile bootstrap; unadjusted",
                    bootstrap_resamples=BOOTSTRAP_RESAMPLES, bootstrap_seed=BOOTSTRAP_SEED))
    return summary, pd.DataFrame(rows)


def plot_all_settings(records, output_path):
    """Mean block rewards with across-seed SD, never pooled across settings."""
    import matplotlib.pyplot as plt
    runs = pd.DataFrame(records)
    block_size = 10_000
    colors = {"original":"#555555","discounted":"#0072B2","reset":"#D55E00","exp3s":"#009E73"}
    labels = {"original":"Original","discounted":"Discounted","reset":"Reset","exp3s":"EXP3.S"}
    settings = ("stationary","abrupt","gradual")
    fig,axes = plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    for row,rule in enumerate(RULES):
        for column,setting in enumerate(settings):
            ax = axes[row,column]
            for selector in SELECTORS:
                part = runs[(runs.neural_update==rule)&(runs.setting==setting)&(runs.selector==selector)]
                if set(part.seed)!=set(SEEDS) or len(part)!=len(SEEDS):
                    raise ValueError("Plot requires all seeds in every condition.")
                blocks = []
                for path in part.sort_values("seed").result_path:
                    with np.load(path,allow_pickle=False) as saved:
                        reward = saved["rewards"]
                    if reward.shape!=(ROUNDS,):
                        raise ValueError("Unexpected reward length in plotting input.")
                    blocks.append(reward.reshape(-1,block_size).mean(axis=1))
                blocks = np.asarray(blocks)
                mean,spread = blocks.mean(axis=0),blocks.std(axis=0,ddof=1)
                rounds = np.arange(1,len(mean)+1)*block_size
                ax.plot(rounds,mean,color=colors[selector],label=labels[selector],linewidth=1.5)
                ax.fill_between(rounds,np.maximum(0,mean-spread),np.minimum(1,mean+spread),
                                color=colors[selector],alpha=0.10)
            if setting=="abrupt":
                ax.axvline(TRANSITION_START,color="black",linestyle="--",alpha=0.5)
            if setting=="gradual":
                ax.axvspan(TRANSITION_START,TRANSITION_START+TRANSITION_LENGTH,
                           color="gray",alpha=0.15)
            ax.set_title(f"{rule.upper()} / {setting}")
            ax.set_ylim(0,1)
            ax.grid(alpha=0.2)
            ax.ticklabel_format(axis="x",style="sci",scilimits=(6,6))
            if row==1:
                ax.set_xlabel("Completed rounds")
            if column==0:
                ax.set_ylabel("Average reward per 10,000 rounds")
    handles,names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",ncol=4)
    fig.suptitle("Frozen selectors: 10 seeds; colored shading = mean +/- 1 SD")
    fig.tight_layout(rect=(0,0.05,1,0.96))
    fig.savefig(output_path,dpi=180,bbox_inches="tight")
    plt.close(fig)


def run_gradual_study(X, labels, *, quantile_thresholds,
                      core_evaluation_dir="results/selector_evaluation",
                      baseline_dir="results/selector_baseline",
                      output_dir="results/selector_gradual", verbose=True):
    """Run 80 frozen conditions and combine plots with the existing 160 runs."""
    X,labels,thresholds = np.asarray(X),np.asarray(labels),np.asarray(quantile_thresholds)
    if X.ndim!=2 or X.shape[1]!=94 or not len(X) or labels.shape!=(len(X),):
        raise ValueError("Expected 94-feature contexts and matching labels.")
    if not np.isin(X,[0,1]).all() or not np.issubdtype(labels.dtype,np.integer) or not np.isin(labels,range(7)).all():
        raise ValueError("Expected binary contexts and integer labels 0 to 6.")
    if thresholds.shape!=(10,4) or not np.isfinite(thresholds).all():
        raise ValueError("Expected finite quantile thresholds with shape (10,4).")
    if not (METRIC_WINDOW <= TRANSITION_START and TRANSITION_START+TRANSITION_LENGTH+METRIC_WINDOW<=ROUNDS):
        raise ValueError("Metric windows must fit within the stream.")
    labels = labels.astype(np.int64,copy=False)
    core_dir,baseline_dir = Path(core_evaluation_dir),Path(baseline_dir)
    core_bytes = (core_dir/"evaluation_protocol.json").read_bytes()
    baseline_bytes = (baseline_dir/"baseline_protocol.json").read_bytes()
    selected_bytes = (baseline_dir/"selected_baseline_parameters.json").read_bytes()
    combined_bytes = (baseline_dir/"combined_evaluation_runs.csv").read_bytes()
    core = json.loads(core_bytes)
    baseline_protocol = json.loads(baseline_bytes)
    alphas = json.loads(selected_bytes)["share_alpha_by_neural_update"]
    previous = pd.read_csv(baseline_dir/"combined_evaluation_runs.csv")
    data_hash = base._array_hash(X,labels,thresholds)
    base_hash = hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    baseline_hash = hashlib.sha256(Path(baseline.__file__).read_bytes()).hexdigest()
    if data_hash!=core["data_sha256"] or data_hash!=baseline_protocol["data_sha256"]:
        raise ValueError("Data or preprocessing changed since the previous evaluation.")
    if base_hash!=core["experiment_source_sha256"] or base_hash!=baseline_protocol["base_source_sha256"]:
        raise ValueError("Base implementation changed after evaluation.")
    if baseline_hash!=baseline_protocol["baseline_source_sha256"]:
        raise ValueError("EXP3.S implementation changed after evaluation.")
    if core["seeds"]!=list(SEEDS) or core["n_rounds"]!=ROUNDS or core["abrupt_change_after_round"]!=TRANSITION_START:
        raise ValueError("Previous evaluation stream configuration differs.")
    if np.__version__!=core["numpy_version"] or platform.python_version()!=core["python_version"]:
        raise ValueError("Use the same Python and NumPy environment as before.")
    keys = list(previous[["setting","neural_update","selector","seed"]].itertuples(index=False,name=None))
    expected = {(e,r,m,s) for e in ("abrupt","stationary") for r in RULES for m in SELECTORS for s in SEEDS}
    if len(keys)!=160 or set(keys)!=expected or not (previous.n_rounds==ROUNDS).all():
        raise ValueError("Expected all 160 previous evaluation runs.")
    conditions = {(c["neural_update"],c["selector"]):dict(c["parameters"])
                  for c in core["selected_conditions"]}
    if len(conditions)!=6 or set(conditions)!={(r,m) for r in RULES for m in SELECTORS[:-1]}:
        raise ValueError("Missing frozen core parameters.")
    if set(alphas)!=set(RULES):
        raise ValueError("Missing frozen EXP3.S parameters.")
    for rule in RULES:
        alpha = float(alphas[rule])
        part = previous[(previous.neural_update==rule)&(previous.selector=="exp3s")]
        if not (part.share_alpha==alpha).all():
            raise ValueError("EXP3.S parameters disagree with completed evaluation.")
        conditions[(rule,"exp3s")] = {"share_alpha":alpha}
    protocol = {
        "stage":"supplementary_frozen_gradual_evaluation", "seeds":list(SEEDS),
        "n_rounds":ROUNDS, "transition_start":TRANSITION_START,
        "transition_length":TRANSITION_LENGTH, "metric_window":METRIC_WINDOW,
        "mapping":"For j=1..L in transition, use (label+1)%7 with probability j/L",
        "drift_rng":"default_rng(SeedSequence([seed, 0x47524144])); precomputed",
        "primary_metric":"post_transition_reward",
        "primary_comparison_for_extension":"IPW / discounted minus original",
        "analysis_status":"Supplementary; detailed protocol fixed after earlier results",
        "core_primary_result":"Preserved; not replaced by this analysis",
        "tuning":"None; transfer the existing abruptly tuned parameters unchanged",
        "evaluation_scope":"Same dataset and seed identities; no held-out sample claim",
        "action_exploration":0.005, "model_exploration":0.1,
        "parameters":[dict(neural_update=r,selector=m,parameters=conditions[(r,m)])
                      for r in RULES for m in SELECTORS],
        "data_sha256":data_hash, "base_source_sha256":base_hash,
        "baseline_source_sha256":baseline_hash,
        "gradual_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "core_protocol_sha256":hashlib.sha256(core_bytes).hexdigest(),
        "baseline_protocol_sha256":hashlib.sha256(baseline_bytes).hexdigest(),
        "baseline_parameters_sha256":hashlib.sha256(selected_bytes).hexdigest(),
        "previous_results_sha256":hashlib.sha256(combined_bytes).hexdigest(),
        "numpy_version":np.__version__, "python_version":platform.python_version(),
        "platform":platform.platform(), "probability_log_interval":1000,
        "bootstrap_seed":BOOTSTRAP_SEED, "bootstrap_resamples":BOOTSTRAP_RESAMPLES,
        "interval_method":"Paired seed-level percentile bootstrap; unadjusted",
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    protocol_path = directory/"gradual_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=protocol:
            raise ValueError("Gradual protocol changed; refusing to mix results.")
    else:
        baseline._write_json(protocol_path,protocol)
    records = []
    for seed in SEEDS:
        for rule in RULES:
            for selector in SELECTORS:
                if verbose:
                    print(f"\nGradual evaluation {len(records)+1}/80: "
                          f"{rule} / {selector} / seed={seed}",flush=True)
                records.append(_run(X,labels,thresholds,rule=rule,selector=selector,
                    seed=seed,parameters=conditions[(rule,selector)],directory=directory,
                    protocol=protocol,verbose=verbose))
                baseline._write_text(directory/"run_summary.csv",pd.DataFrame(records).to_csv(index=False))
    summary,paired = summarize_gradual(records)
    baseline._write_text(directory/"aggregate_summary.csv",summary.to_csv(index=False))
    baseline._write_text(directory/"paired_comparisons.csv",paired.to_csv(index=False))
    combined = pd.concat([previous,pd.DataFrame(records)],ignore_index=True)
    baseline._write_text(directory/"all_settings_runs.csv",combined.to_csv(index=False))
    plot_all_settings(combined,directory/"all_settings_learning_curves.png")
    if verbose:
        print("\nCompleted all 80 gradual evaluation runs.",flush=True)
        print("Reused 160 earlier evaluation runs for the combined figure.",flush=True)
        print(f"Results saved: {directory.resolve()}",flush=True)
    return pd.DataFrame(records),summary,paired
