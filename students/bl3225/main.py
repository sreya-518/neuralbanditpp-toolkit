from algorithm.neuralbandit import NeuralBandit2, NeuralBandit3
from ucimlrepo import fetch_ucirepo
import matplotlib.pyplot as plt
import numpy as np

SEED = 0
ROUNDS = 100000
N_RUNS = 5
GAMMA = 0.005
GAMMA_MODEL = 0.1
DRIFT_EVERY = 25000
N_ARMS = 7
N_CONTINUOUS = 10
GRID = [(h, lr) for h in (1, 5, 25, 50, 100) for lr in (0.01, 0.1, 1.0)]

if __name__ == "__main__":
    covertype = fetch_ucirepo(id=31)
    X = covertype.data.features.to_numpy(dtype=np.float32)
    y = covertype.data.targets.to_numpy().reshape(-1).astype(np.int64) - 1

    curves = {}
    for run in range(N_RUNS):
        rng = np.random.default_rng(SEED + run)
        agents = {
            f"{name} {expl}": cls(n_features=X.shape[1], n_arms=N_ARMS,
                                  model_params=GRID, gamma=GAMMA,
                                  gamma_model=GAMMA_MODEL,
                                  seed=SEED + 1000 * run, exploration=expl)
            for cls, name in ((NeuralBandit2, "NB2"), (NeuralBandit3, "NB3"))
            for expl in ("epsilon_greedy", "thompson")
        }
        start = rng.integers(len(X))
        totals = dict.fromkeys(["Random", *agents], 0)
        regret = {name: np.zeros(ROUNDS) for name in totals}
        mean = np.zeros(N_CONTINUOUS)
        ssd = np.zeros(N_CONTINUOUS) 

        for t in range(ROUNDS):
            i = (start + t) % len(X)
            context = X[i].copy()
            target = y[i]
            if DRIFT_EVERY:
                target = (target + t // DRIFT_EVERY) % N_ARMS

            values = context[:N_CONTINUOUS].copy()
            delta = values - mean
            mean += delta / (t + 1)
            ssd += delta * (values - mean)
            std = np.sqrt(ssd / (t + 1))
            context[:N_CONTINUOUS] = (values - mean) / np.maximum(std, 1.0)

            totals["Random"] += int(rng.integers(N_ARMS) != target)
            regret["Random"][t] = totals["Random"]
            for name, agent in agents.items():
                arm = agent.select(context)
                reward = int(arm == target)
                agent.update(context, arm, reward)
                totals[name] += 1 - reward
                regret[name][t] = totals[name]

            if (t + 1) % 10000 == 0:
                print(f"run {run + 1}/{N_RUNS} round {t + 1}: " + ", ".join(
                    f"{name} acc={1 - r / (t + 1):.3f}" for name, r in totals.items()))

        for name, r in regret.items():
            curves.setdefault(name, []).append(r)

    rounds = np.arange(1, ROUNDS + 1)
    for name, runs in curves.items():
        m = np.mean(runs, axis=0)
        line, = plt.plot(rounds, m, label=name)
        if len(runs) > 1:
            s = np.std(runs, axis=0)
            plt.fill_between(rounds, m - s, m + s, color=line.get_color(), alpha=0.15)
        print(f"{name}: final regret {m[-1]:.0f}, accuracy {1 - m[-1] / ROUNDS:.3f}")

    plt.xlabel("Time steps")
    plt.ylabel("Cumulative regret")
    plt.grid(axis="y", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("cumulative_regret.png", dpi=150)
    plt.show()
    np.savez("curves_100k.npz", **{name: np.array(runs) for name, runs in curves.items()})