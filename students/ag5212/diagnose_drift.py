"""Why do squared-error networks get stuck under drift? (paper, Section 4, Gap B)

    python diagnose_drift.py 7 6        (seeds to inspect; default 7 6)

Reruns the single network nb1g0_h100_lr1 (NB1, 100 hidden, lr 1, gamma 0, squared
error) under drift, exactly as run_extension.py --drift does, and just before and 50k
steps after each rotation prints, on 5,000 fixed rows:
  - accuracy against the CURRENT (rotated) labels
  - how often each arm is predicted, vs how often each arm is the right answer
  - per arm: mean output, and the share of rows where the output is < 0.01
    ("dead": a sigmoid at ~0 has slope ~0, so it barely learns, and greedy never picks it)
Seed 7 stays stuck after rotation 2; seed 6 recovers. One seed takes about 3 minutes.
"""
import sys
import numpy as np
from neuralbandit.bandit import run, NeuralBandit1
from neuralbandit.runner import load_data, N_STEPS, DRIFT_PERIOD

X, y = load_data()
K = 7
PROBES = sorted({p for s in range(DRIFT_PERIOD, N_STEPS, DRIFT_PERIOD) for p in (s - 1, s + 50_000)}
                | {N_STEPS - 1})
SAMPLE = np.random.default_rng(0).choice(len(X), 5_000, replace=False)
Xs, ys = X[SAMPLE].astype(float), y[SAMPLE]


class Probe:
    """Passes choose/update through to the network and inspects it at the probe steps."""
    def __init__(self, net):
        self.net, self.t = net, 0

    def choose(self, x):
        if self.t in PROBES:
            self.report()
        self.t += 1
        return self.net.choose(x)

    def update(self, x, action, reward):
        self.net.update(x, action, reward)

    def report(self):
        k = (self.t // DRIFT_PERIOD) % K
        O = np.array([self.net.forward(x)[1] for x in Xs])           # (5000, 7)
        pred = O.argmax(axis=1)
        truth = (ys + k) % K                                          # paying arm after k rotations
        print(f"step {self.t:>9,} (rotation {k}): accuracy {np.mean(pred == truth):.3f}")
        print(f"   predicted    {np.bincount(pred, minlength=K).tolist()}")
        print(f"   right answer {np.bincount(truth, minlength=K).tolist()}")
        print(f"   mean output  {np.round(O.mean(axis=0), 3).tolist()}")
        print(f"   dead (<0.01) {np.round((O < 0.01).mean(axis=0), 2).tolist()}")


if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[1:]] or [7, 6]
    for seed in seeds:
        print(f'\n===== seed {seed} =====')
        net = NeuralBandit1(K, 94, 100, 1.0, gamma=0.0, seed=seed)
        r = run(Probe(net), X, y, N_STEPS, seed=seed, drift_every=DRIFT_PERIOD)
        print(f'seed {seed}: regret {(0.93 - r).sum():,.0f}, last 100k {r[-100_000:].mean():.4f}')
