import os
import time
import argparse
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype

# 1. Data

K = 7

def equal_frequency_bins(col, n_bins=5):
    # rank-based so every bin has the same size, even with tied values
    ranks = np.empty(len(col), dtype=np.int64)
    ranks[np.argsort(col, kind="stable")] = np.arange(len(col))
    return ranks * n_bins // len(col)



def load_data():
    global X, y, ACTIVE, MAJORITY_ACC
    data = fetch_covtype()
    X_raw = data.data.astype(np.float32)
    y = data.target.astype(np.int64) - 1
    
    
    
    bins = np.stack([equal_frequency_bins(X_raw[:, j]) for j in range(10)], axis=1)
    X_binary = np.eye(5, dtype=np.uint8)[bins].reshape(len(X_raw), 50)
    X = np.concatenate([X_binary, X_raw[:, 10:].astype(np.uint8)], axis=1)  # 94 binary features
    
    perm = np.random.default_rng(0).permutation(len(y))  # one shuffle shared by all runs
    X, y = X[perm], y[perm]
    
    # each row has exactly 12 active features; store their indices for fast computation
    assert X.shape[1] == 94 and (X.sum(axis=1) == 12).all()
    ACTIVE = np.nonzero(X)[1].reshape(len(X), 12)
    
    MAJORITY_ACC = np.bincount(y).max() / len(y)
    print("X shape:", X.shape, "| majority-class accuracy:", round(MAJORITY_ACC, 4))
    

# 2. Configuration

FULL_EXPERIMENT = True

GAMMA = 0.005
GAMMA_MODEL = 0.1
ORACLE_ACCURACY = 0.93
CONFIGS = [(h, lr) for h in [1, 5, 25, 50, 100] for lr in [0.01, 0.1, 1.0]]
NB1_CONFIG = (25, 0.1)

IW_CLIP = 10.0                  # cap on 1/P for the "-capped" variants
NB3_EXP3_REWARD = "accuracy"    # "accuracy": 1-(y-pred)^2 ; "bandit": y
BASELINE_PARAMS = {"Banditron": {"gamma": 0.01}, "LinUCB": {"alpha": 0.2}, "CTS": {"v": 0.1}}

PAPER_ACCURACY = {"Banditron": 0.57, "LinUCB": 0.72, "CTS": 0.73, "NB2": 0.76, "NB3": 0.73,
                  "NB2-capped": np.nan}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW = 10_000
GAMMA_MAX = 0.05
TAU = 20_000
PH_DELTA = 0.005
PH_THRESHOLD = 50
RHO = 0.0
EXTENSIONS = ["DA-NB", "DA-NB-explore", "DA-NB-reset", "DA-NB-oracle"]
REPRO = ["Banditron", "LinUCB", "CTS", "NB2", "NB3", "NB2-capped"]

# 3. Neural network committee


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Committee:
    """One-hidden-layer sigmoid networks for every (configuration, action), stored side by side."""

    def __init__(self, input_dim, configs, rng):
        sizes = np.array([h for h, _ in configs])
        lrs = np.array([lr for _, lr in configs], dtype=float)
        self.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.unit_model = np.repeat(np.arange(len(configs)), sizes)
        self.unit_lr = lrs[self.unit_model]
        H = int(sizes.sum())
        self.W1 = rng.uniform(-0.5, 0.5, size=(K, input_dim, H))
        self.W2 = rng.uniform(-0.5, 0.5, size=(K, H))

    def predict(self, idx):
        h = sigmoid(self.W1[:, idx, :].sum(axis=1))
        out = sigmoid(np.add.reduceat(h * self.W2, self.offsets, axis=1))  # (K, M)
        self.cache = (idx, h, out)
        return out

    def update(self, action, reward, weight):
        # importance-weighted SGD on squared error, all configurations of the played action
        idx, h, out = self.cache
        pred, h_a = out[action], h[action]
        delta = ((pred - reward) * pred * (1 - pred) * weight)[self.unit_model]
        w2 = self.W2[action]
        delta_h = delta * w2 * h_a * (1 - h_a)
        w2 -= self.unit_lr * delta * h_a
        self.W1[action, idx, :] -= self.unit_lr * delta_h


# 4. EXP3


class EXP3:
    def __init__(self, n_models, gamma=0.1, n_instances=1):
        self.M = n_models
        self.gamma = gamma
        self.log_weights = np.zeros((n_instances, n_models))

    def probabilities(self):
        w = np.exp(self.log_weights - self.log_weights.max(axis=1, keepdims=True))
        return (1 - self.gamma) * w / w.sum(axis=1, keepdims=True) + self.gamma / self.M

    def select(self, rng):
        probs = self.probabilities()
        u = rng.random(probs.shape[0])[:, None]
        models = np.minimum((probs.cumsum(axis=1) < u).sum(axis=1), self.M - 1)
        return models, probs

    def update(self, instance, model, reward, probability):
        self.log_weights[instance, model] += self.gamma * reward / (probability * self.M)
        self.log_weights[instance] -= self.log_weights[instance].max()


# 5. NeuralBandit (NB1 / NB2 / NB3)


class PageHinkley:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = self.total = self.minimum = 0.0

    def update(self, loss):
        self.n += 1
        self.mean += (loss - self.mean) / self.n
        self.total += loss - self.mean - PH_DELTA
        self.minimum = min(self.minimum, self.total)
        if self.total - self.minimum > PH_THRESHOLD:
            self.reset()
            return True
        return False


class NeuralBandit:
    def __init__(self, input_dim, version, seed):
        self.rng = np.random.default_rng(seed)
        self.variant = version
        self.adaptive = version in ("DA-NB", "DA-NB-explore", "DA-NB-oracle")
        self.reset_exp3 = version in ("DA-NB", "DA-NB-reset", "DA-NB-oracle")
        self.detector = PageHinkley() if version in EXTENSIONS and version != "DA-NB-oracle" else None
        self.last_alarm = None
        self.alarms = []
        self.t = 0
        self.gamma = GAMMA
        self.version = "NB2" if version in EXTENSIONS else version.replace("-capped", "")
        self.iw_clip = IW_CLIP if version.endswith("-capped") or version in EXTENSIONS else None
        configs = [NB1_CONFIG] if self.version == "NB1" else CONFIGS
        self.net = Committee(input_dim, configs, self.rng)
        n_selectors = {"NB1": 0, "NB2": 1, "NB3": K}[self.version]
        self.exp3 = EXP3(len(configs), GAMMA_MODEL, n_selectors) if n_selectors else None
        self.explored = False

    def alarm(self, t):
        self.alarms.append(t)
        self.last_alarm = t
        if self.reset_exp3:
            self.exp3.log_weights *= RHO

    def step(self, idx, true_label):
        self.gamma = GAMMA
        if self.adaptive and self.last_alarm is not None:
            self.gamma += (GAMMA_MAX - GAMMA) * np.exp(-(self.t - self.last_alarm) / TAU)
        out = self.net.predict(idx)
        if self.version == "NB1":
            scores = out[:, 0]
        elif self.version == "NB2":                      # one model for all actions
            models, model_probs = self.exp3.select(self.rng)
            scores = out[:, models[0]]
        else:                                            # NB3: one model per action
            models, model_probs = self.exp3.select(self.rng)
            scores = out[np.arange(K), models]

        best_action = int(np.argmax(scores))
        action = int(self.rng.integers(K)) if self.rng.random() < self.gamma else best_action
        action_prob = self.gamma / K + (1 - self.gamma) * (action == best_action)
        self.explored = action != best_action
        reward = float(action == true_label)

        weight = 1.0 / action_prob
        if self.iw_clip is not None:
            weight = min(weight, self.iw_clip)
        if self.version == "NB3":
            prediction = out[action, models[action]]
        self.net.update(action, reward, weight)

        if self.version == "NB2":
            self.exp3.update(0, models[0], reward, model_probs[0, models[0]])
        elif self.version == "NB3":
            m = models[action]
            g = reward if NB3_EXP3_REWARD == "bandit" else 1.0 - (reward - prediction) ** 2
            self.exp3.update(action, m, g, model_probs[action, m])
        if self.detector is not None and self.detector.update(1.0 - reward):
            self.alarm(self.t + 1)  # response begins on next round
        self.t += 1
        return reward


# 6. Baselines


class Banditron:
    def __init__(self, input_dim, seed, gamma=0.01):
        self.rng = np.random.default_rng(seed)
        self.gamma = gamma
        self.W = np.zeros((K, input_dim))
        self.explored = False

    def step(self, idx, true_label):
        best_action = int(np.argmax(self.W[:, idx].sum(axis=1)))
        action = int(self.rng.integers(K)) if self.rng.random() < self.gamma else best_action
        action_prob = self.gamma / K + (1 - self.gamma) * (action == best_action)
        self.explored = action != best_action
        reward = float(action == true_label)
        if reward > 0:
            self.W[action, idx] += 1.0 / action_prob
        self.W[best_action, idx] -= 1.0
        return reward


class LinearBandit:
    """mode='ucb': LinUCB; mode='ts': Contextual Thompson Sampling."""

    def __init__(self, input_dim, seed, mode, alpha=0.2, v=0.1):
        self.rng = np.random.default_rng(seed)
        self.mode, self.alpha, self.v = mode, alpha, v
        self.A_inv = np.tile(np.eye(input_dim), (K, 1, 1))
        self.b = np.zeros((K, input_dim))
        self.theta = np.zeros((K, input_dim))
        self.explored = False

    def step(self, idx, true_label):
        Ax = self.A_inv[:, idx, :].sum(axis=1)
        mean = self.theta[:, idx].sum(axis=1)
        var = np.maximum(Ax[:, idx].sum(axis=1), 0.0)
        if self.mode == "ucb":
            action = int(np.argmax(mean + self.alpha * np.sqrt(var)))
        else:
            action = int(np.argmax(mean + self.v * np.sqrt(var) * self.rng.standard_normal(K)))
        self.explored = action != int(np.argmax(mean))
        reward = float(action == true_label)
        a = action
        self.A_inv[a] -= np.outer(Ax[a], Ax[a]) / (1.0 + var[a])   # Sherman-Morrison
        self.b[a, idx] += reward
        self.theta[a] = self.A_inv[a] @ self.b[a]
        return reward


def make_agent(algorithm, seed):
    if algorithm == "Banditron":
        return Banditron(X.shape[1], seed, **BASELINE_PARAMS["Banditron"])
    if algorithm == "LinUCB":
        return LinearBandit(X.shape[1], seed, "ucb", **BASELINE_PARAMS["LinUCB"])
    if algorithm == "CTS":
        return LinearBandit(X.shape[1], seed, "ts", **BASELINE_PARAMS["CTS"])
    return NeuralBandit(X.shape[1], algorithm, seed)


# 7. Experiments


def run_experiment(algorithm, nonstationary, seed, T):
    name = f"{algorithm}_{'nonstat' if nonstationary else 'stat'}_seed{seed}.npz"
    config = dict(algorithm=algorithm, nonstationary=nonstationary, seed=seed, T=T,
                  drift=DRIFT_INTERVAL, gamma=GAMMA, model_gamma=GAMMA_MODEL,
                  cap=IW_CLIP, configs=CONFIGS, nb1=NB1_CONFIG, nb3=NB3_EXP3_REWARD,
                  baselines=BASELINE_PARAMS, ph_delta=PH_DELTA, ph_threshold=PH_THRESHOLD,
                  gamma_max=GAMMA_MAX, tau=TAU, rho=RHO, code=CODE_HASH)
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    path = os.path.join(SAVE_DIR, key + "_" + name)
    if os.path.exists(path):
        with np.load(path) as d:
            if len(d["rewards"]) == T and len(d["explored"]) == T:
                return {k: d[k] for k in d.files}
    legacy = os.path.join(BASE_DIR, "results_full", name)
    if REUSE_LEGACY and not QUICK and algorithm in REPRO and os.path.exists(legacy):
        with np.load(legacy) as d:
            if len(d["rewards"]) == T and len(d["explored"]) == T:
                print("Reusing user-confirmed legacy run:", name, flush=True)
                return {**{k: d[k] for k in d.files}, "alarms": np.array([], dtype=int),
                        "gamma": np.full(T, GAMMA if algorithm.startswith("NB") else np.nan, dtype=np.float32)}
    rng = np.random.default_rng(seed)
    agent = make_agent(algorithm, seed)
    start = int(rng.integers(len(X)))
    rewards = np.zeros(T, dtype=np.uint8)
    explored = np.zeros(T, dtype=np.uint8)
    gamma = np.full(T, np.nan, dtype=np.float32)
    start_time = time.perf_counter()
    for t in range(T):
        i = (start + t) % len(X)
        label = int(y[i])
        if nonstationary:
            label = (label + t // DRIFT_INTERVAL) % K
            if algorithm == "DA-NB-oracle" and t > 0 and t % DRIFT_INTERVAL == 0:
                agent.alarm(t)
        rewards[t] = agent.step(ACTIVE[i], label)
        explored[t] = agent.explored
        if isinstance(agent, NeuralBandit):
            gamma[t] = agent.gamma
        if (t + 1) % 250_000 == 0:
            print(f"  {algorithm} seed={seed}: {t+1:,}/{T:,}", flush=True)
    elapsed = time.perf_counter() - start_time
    arrays = [agent.net.W1, agent.net.W2] if isinstance(agent, NeuralBandit) else [agent.theta] if hasattr(agent, "theta") else [agent.W]
    if not all(np.isfinite(a).all() for a in arrays):
        raise FloatingPointError(f"Non-finite weights: {algorithm}, seed {seed}")
    result = dict(rewards=rewards, explored=explored, runtime=elapsed, gamma=gamma,
                  alarms=np.asarray(getattr(agent, "alarms", []), dtype=int), config=json.dumps(config, sort_keys=True))
    np.savez_compressed(path + ".tmp.npz", **result)
    os.replace(path + ".tmp.npz", path)
    print(f"{algorithm} | nonstationary={nonstationary} | seed={seed} | final acc={rewards[-100_000:].mean():.4f} | {elapsed/60:.1f} min", flush=True)
    return result


def detection_metrics(alarms, T, nonstationary):
    alarms = list(map(int, alarms))
    drifts = range(DRIFT_INTERVAL, T, DRIFT_INTERVAL) if nonstationary else []
    matched = set()
    delays = []
    for d in drifts:
        candidates = [i for i, a in enumerate(alarms) if i not in matched and d <= a < d + min(50_000, DRIFT_INTERVAL)]
        if candidates:
            i = candidates[0]
            matched.add(i)
            delays.append(alarms[i] - d)
    return len(alarms)-len(matched), len(drifts)-len(matched), delays


# 8. Summary


def rolling_accuracy(rewards, window=WINDOW):
    c = np.cumsum(np.insert(rewards.astype(float), 0, 0.0))
    return (c[window:] - c[:-window]) / window


def drift_metrics(rewards, tol=0.02):
    # pre-drift accuracy, worst accuracy after drift, steps to recover within tol
    roll = rolling_accuracy(rewards)
    pre, dip, rec, never = [], [], [], 0
    drifts = list(range(DRIFT_INTERVAL, len(rewards), DRIFT_INTERVAL))
    for j, d in enumerate(drifts):
        end = drifts[j + 1] if j + 1 < len(drifts) else len(rewards)
        p = rewards[max(0, d - 100_000):d].mean()
        after = roll[d:end - WINDOW + 1]
        ok = np.flatnonzero(after >= p - tol)
        rec.append(ok[0] + WINDOW if len(ok) else end - d)
        never += int(len(ok) == 0)
        pre.append(p)
        dip.append(after.min() if len(after) else np.nan)
    return np.mean(pre), np.mean(dip), np.mean(rec), never


def summarize_and_plot(results):
    summary = []
    for environment in results:
        for algorithm, runs in results[environment].items():
            final = [r["rewards"][-100_000:].mean() for r in runs]
            regret = [ORACLE_ACCURACY * len(r["rewards"]) - r["rewards"].sum() for r in runs]
            row = {
                "Environment": environment,
                "Algorithm": algorithm,
                "Final Acc (last 100k)": np.mean(final),
                "Std": np.std(final, ddof=1) if len(final) > 1 else 0.0,
                "Regret vs 93% reference": np.mean(regret),
                "Non-greedy action rate": np.mean([r["explored"].mean() for r in runs]),
                "Runtime (min)": np.mean([r["runtime"] for r in runs]) / 60,
            }
            if environment == "stationary":
                row["Paper Acc"] = PAPER_ACCURACY.get(algorithm, np.nan)
            else:
                m = np.array([drift_metrics(r["rewards"]) for r in runs])
                row["Pre-drift Acc"] = m[:, 0].mean()
                row["Dip Acc"] = m[:, 1].mean()
                row["Recovery Steps"] = m[:, 2].mean()
                row["Not Recovered"] = int(m[:, 3].sum())
            if algorithm in EXTENSIONS:
                dm = [detection_metrics(r["alarms"], len(r["rewards"]), environment == "nonstationary") for r in runs]
                delays = [d for m in dm for d in m[2]]
                row.update({"False/unmatched alarms": sum(m[0] for m in dm), "Missed drifts": sum(m[1] for m in dm),
                            "Mean detection delay": np.mean(delays) if delays else np.nan})
            summary.append(row)
    
    summary_df = pd.DataFrame(summary)
    summary_df.round(4).to_csv(os.path.join(SAVE_DIR, "summary.csv"), index=False)
    for environment in ["stationary", "nonstationary"]:
        print(f"\n=== {environment} ===")
        print(summary_df[summary_df.Environment == environment].dropna(axis=1, how="all")
              .drop(columns="Environment").round(4).to_string(index=False))
    
    # 9. Plots
    
    COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for row, environment in enumerate(["stationary", "nonstationary"]):
        ax_acc, ax_reg = axes[row]
        for c, algorithm in enumerate(ALGORITHMS):
            runs = results[environment][algorithm]
            acc = np.stack([rolling_accuracy(r["rewards"]) for r in runs])
            t_acc = np.arange(acc.shape[1]) + WINDOW
            reg = np.stack([ORACLE_ACCURACY * np.arange(1, len(r["rewards"]) + 1)
                            - np.cumsum(r["rewards"], dtype=np.int64) for r in runs])
            t_reg = np.arange(1, reg.shape[1] + 1)
            for ax, t, v in ((ax_acc, t_acc, acc), (ax_reg, t_reg, reg)):
                step = max(1, len(t) // 2000)
                mu, sd = v.mean(axis=0)[::step], v.std(axis=0)[::step]
                ax.plot(t[::step], mu, color=COLORS[c % len(COLORS)], lw=1.5, label=algorithm)
                if len(runs) > 1:
                    ax.fill_between(t[::step], mu - sd, mu + sd, color=COLORS[c % len(COLORS)], alpha=0.15, lw=0)
        ax_acc.axhline(MAJORITY_ACC, color="gray", lw=0.8, ls=":")
        ax_acc.set_ylim(0, 1)
        ax_acc.set_ylabel(f"Accuracy ({WINDOW:,}-step window)")
        ax_reg.set_ylabel("Cumulative regret (vs 93% reference)")
        for ax in (ax_acc, ax_reg):
            ax.set_title(environment.capitalize())
            ax.set_xlabel("Iterations")
            ax.grid(alpha=0.2)
            if environment == "nonstationary":
                for d in range(DRIFT_INTERVAL, T_NONSTATIONARY, DRIFT_INTERVAL):
                    ax.axvline(d, color="gray", linestyle="--", alpha=0.5)
    axes[0, 0].legend(ncol=2, fontsize=8, frameon=False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(SAVE_DIR, f"reproduction_results.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for alg in ["NB2-capped"] + EXTENSIONS:
        if alg not in results["nonstationary"]:
            continue
        runs = results["nonstationary"][alg]
        acc = np.mean([rolling_accuracy(r["rewards"]) for r in runs], axis=0)
        axes[0].plot(np.arange(len(acc))[::500] + WINDOW, acc[::500], label=alg)
        g = np.mean([r["gamma"] for r in runs], axis=0)
        axes[1].plot(np.arange(len(g))[::100], g[::100], label=alg)
    for ax in axes:
        for d in range(DRIFT_INTERVAL, T_NONSTATIONARY, DRIFT_INTERVAL):
            ax.axvline(d, color="gray", linestyle="--")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Rolling accuracy")
    axes[1].set_ylabel("Exploration gamma")
    axes[1].set_xlabel("Round")
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR, "extension_results.pdf"))
    fig.savefig(os.path.join(SAVE_DIR, "extension_results.png"), dpi=200)
    plt.close(fig)


def main():
    global WINDOW, QUICK, REUSE_LEGACY, SAVE_DIR, T_STATIONARY, T_NONSTATIONARY, DRIFT_INTERVAL, SEEDS, ALGORITHMS, CODE_HASH
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--reuse-legacy", action="store_true", help="Only use if old results_full files match original uploaded configuration")
    args = parser.parse_args()
    QUICK, REUSE_LEGACY = args.quick, args.reuse_legacy
    CODE_HASH = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    SAVE_DIR = os.path.join(BASE_DIR, "results_extension_quick" if QUICK else "results_extension_full")
    os.makedirs(SAVE_DIR, exist_ok=True)
    T_STATIONARY, T_NONSTATIONARY, DRIFT_INTERVAL = (20_000, 30_000, 10_000) if QUICK else (1_000_000, 1_500_000, 500_000)
    WINDOW = 1000 if QUICK else 10_000
    SEEDS = [0] if QUICK else [0, 1, 2]
    ALGORITHMS = REPRO + EXTENSIONS
    load_data()
    results = {}
    for environment in ("stationary", "nonstationary"):
        nonstat = environment == "nonstationary"
        T = T_NONSTATIONARY if nonstat else T_STATIONARY
        results[environment] = {alg: [run_experiment(alg, nonstat, seed, T) for seed in SEEDS] for alg in ALGORITHMS}
    summarize_and_plot(results)
    print("Finished. Results saved to", SAVE_DIR, flush=True)


if __name__ == "__main__":
    main()
