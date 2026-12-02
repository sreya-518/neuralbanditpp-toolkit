from algorithm.neuralbandit import NeuralBandit2, NeuralBandit3
from ucimlrepo import fetch_ucirepo
import numpy as np

SEED = 0
ROUNDS = 50000
N_RUNS = 5
GAMMA = 0.005
GAMMA_MODEL = 0.1
N_ARMS = 7
N_CONTINUOUS = 10

SMALL_GRID = [(5, 0.01), (25, 0.01), (25, 0.1), (50, 0.01)]
NO_LR1_GRID = [(h, lr) for h in (1, 5, 25, 50, 100) for lr in (0.01, 0.1)]


ABLATIONS = {
    "baseline": dict(),
    "no_learning": dict(thompson_params={"observation_variance": 1e9}),
    "pv1.0":    dict(thompson_params={"prior_variance": 1.0}),
    "ns16":  dict(thompson_params={"n_samples": 16})
}


def run_config(X, y, grid, explorations, thompson_params):
    curves = {}
    for run in range(N_RUNS):
        rng = np.random.default_rng(SEED + run)
        agents = {
            f"{name} {expl}": cls(n_features=X.shape[1], n_arms=N_ARMS,
                                  model_params=grid, gamma=GAMMA,
                                  gamma_model=GAMMA_MODEL,
                                  seed=SEED + 1000 * run, exploration=expl,
                                  thompson_params=thompson_params)
            for cls, name in ((NeuralBandit2, "NB2"), (NeuralBandit3, "NB3"))
            for expl in explorations
        }
        start = rng.integers(len(X))
        totals = dict.fromkeys(agents, 0)
        regret = {name: np.zeros(ROUNDS) for name in agents}
        mean = np.zeros(N_CONTINUOUS)
        ssd = np.zeros(N_CONTINUOUS)

        for t in range(ROUNDS):
            i = (start + t) % len(X)
            context = X[i].copy()
            target = y[i]

            values = context[:N_CONTINUOUS].copy()
            delta = values - mean
            mean += delta / (t + 1)
            ssd += delta * (values - mean)
            std = np.sqrt(ssd / (t + 1))
            context[:N_CONTINUOUS] = (values - mean) / np.maximum(std, 1.0)

            for name, agent in agents.items():
                arm = agent.select(context)
                reward = int(arm == target)
                agent.update(context, arm, reward)
                totals[name] += 1 - reward
                regret[name][t] = totals[name]

        print("  run {}/{}: ".format(run + 1, N_RUNS) + ", ".join(
            f"{n} acc={1 - tot / ROUNDS:.3f}" for n, tot in totals.items()))
        for name, r in regret.items():
            curves.setdefault(name, []).append(r)
    return curves


if __name__ == "__main__":
    covertype = fetch_ucirepo(id=31)
    X = covertype.data.features.to_numpy(dtype=np.float32)
    y = covertype.data.targets.to_numpy().reshape(-1).astype(np.int64) - 1

    summary = []
    for abl_name, spec in ABLATIONS.items():
        grid = spec.get("grid", SMALL_GRID)
        explorations = spec.get("explorations",
                                ("epsilon_greedy", "thompson") if abl_name == "baseline"
                                else ("thompson",))
        thompson_params = spec.get("thompson_params", {})
        print(f"\n=== {abl_name}  grid={len(grid)} models, "
              f"explorations={explorations}, thompson_params={thompson_params}")

        curves = run_config(X, y, grid, explorations, thompson_params)
        np.savez(f"curves_ablation_{abl_name}.npz",
                 **{name: np.array(runs) for name, runs in curves.items()})
        for name, runs in curves.items():
            finals = np.array([r[-1] for r in runs])
            summary.append((abl_name, name, finals.mean(), finals.std()))

    print(f"\n{'ablation':<12} {'agent':<22} {'final regret':>14} {'accuracy':>9}")
    for abl_name, name, m, s in summary:
        print(f"{abl_name:<12} {name:<22} {m:>8.0f} ± {s:<5.0f} {1 - m / ROUNDS:>8.3f}")