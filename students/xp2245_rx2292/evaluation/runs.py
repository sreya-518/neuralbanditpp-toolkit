"""Running, saving and loading experiment runs.

Every run is saved as  RESULTS_DIR/<setting>/<method key>/seed_<seed>_<rounds>.npz  with the
reward of every round (1 = correct action), the training time and the restart rounds (if any).
If the file already exists, it is loaded instead of re-run.
"""
import time
from pathlib import Path

import numpy as np

from models.mlp_committee import sigmoid


def run_path(results_dir, setting, key, seed, n_rounds):
    return Path(results_dir) / setting / key / f"seed_{seed}_{n_rounds}.npz"


def run_or_load(path, run_fn):
    """Load the run saved at `path`, or call run_fn() -> (rewards, restarts), save it and return it."""
    path = Path(path)
    if path.exists():
        saved = np.load(path)
        return {"rewards": saved["rewards"], "seconds": float(saved["seconds"]), "loaded": True}
    start = time.perf_counter()
    rewards, restarts = run_fn()
    seconds = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rewards=rewards, seconds=seconds, restarts=np.array(restarts, dtype=np.int64))
    return {"rewards": rewards, "seconds": seconds, "loaded": False}


def run_agent(agent, env, n_rounds):
    """The bandit loop for one agent: observe context, choose an action, get its reward, update."""
    rewards = np.zeros(n_rounds, dtype=np.bool_)
    for t in range(n_rounds):
        x = env.get_context()
        action, info = agent.select_action(x)
        reward = env.step(action)
        agent.update(x, action, reward, info)
        rewards[t] = reward > 0
    schedule = getattr(agent, "schedule", None)
    return rewards, list(getattr(schedule, "restart_rounds", []))


def run_parallel_agents(agents, env, n_rounds):
    """The bandit loop for NeuralBandit1Parallel: 15 independent agents on the same stream."""
    rewards = np.zeros((n_rounds, agents.n_models), dtype=np.bool_)
    for t in range(n_rounds):
        x = env.get_context()
        actions, probabilities = agents.select_actions(x)
        r = env.step_parallel(actions)
        agents.update_all(x, actions, r, probabilities)
        rewards[t] = r > 0
    return rewards, []


def record_step_sizes(agent, env, n_rounds):
    """Instrumented NeuralBandit2 run for the mechanism study (Figure 4).

    Per round: whether it was an exploration round, and for every committee member the norm of
        the raw importance-weighted gradient and the norm of the actual weight change made by the optimizer.
    """
    explore = np.zeros(n_rounds, bool)
    grad_norm = np.zeros((n_rounds, agent.n_models), np.float32)
    step_norm = np.zeros((n_rounds, agent.n_models), np.float32)
    reward_log = np.zeros(n_rounds, bool)
    for t in range(n_rounds):
        x = env.get_context()
        a, info = agent.select_action(x)
        r = env.step(a)
        idx = np.flatnonzero(x)
        W1_before, W2_before = agent.W1[:, a, idx, :].copy(), agent.W2[:, a].copy()
        val = x[idx].astype(np.float64)
        h = sigmoid(np.einsum("i,mih->mh", val, W1_before))
        pred = sigmoid(np.einsum("mh,mh->m", h, W2_before))
        d_out = (pred - r) * pred * (1 - pred) / info["action_probability"]
        gW2 = d_out[:, None] * h * agent.mask
        gW1 = val[None, :, None] * (d_out[:, None] * W2_before * h * (1 - h))[:, None, :]
        grad_norm[t] = np.sqrt((gW1 ** 2).sum(axis=(1, 2)) + (gW2 ** 2).sum(axis=1))
        agent.update(x, a, r, info)
        step_norm[t] = np.sqrt(((agent.W1[:, a, idx, :] - W1_before) ** 2).sum(axis=(1, 2))
                               + ((agent.W2[:, a] - W2_before) ** 2).sum(axis=1))
        explore[t] = info["action_probability"] < 0.5
        reward_log[t] = r > 0
    return {"explore": explore, "grad_norm": grad_norm, "step_norm": step_norm, "reward": reward_log}


def load_runs(results_dir, setting, key, n_rounds, seeds, missing=None):
    """Per-seed dicts (seed, rewards as float32, seconds, restarts). Missing runs are skipped and
    appended to `missing` (if given)."""
    runs = []
    for seed in seeds:
        path = run_path(results_dir, setting, key, seed, n_rounds)
        if not path.exists():
            if missing is not None:
                missing.append(f"{setting}/{key}/{path.name}")
            continue
        saved = np.load(path)
        runs.append({"seed": seed, "rewards": saved["rewards"].astype(np.float32),
                     "seconds": float(saved["seconds"]),
                     "restarts": saved["restarts"] if "restarts" in saved.files else np.zeros(0)})
    return runs
