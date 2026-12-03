"""why the literal 1/P update fails: python scripts/saturation.py

runs nb3 with and without the division by the played action's probability for 60k stationary
rounds (seeds 0-2) and counts saturated sigmoid units, that is units within 0.01 of 0 or 1,
on 300 random contexts. writes results/saturation.md.
"""
import numpy as np

from nbpp.algorithms import NeuralBandit3
from nbpp.evaluation import streams
from nbpp.evaluation.runner import run
from nbpp.models.committee import sigmoid
from run_matrix import ROOT, data

ROUNDS, N_CONTEXTS, SEEDS = 60_000, 300, [0, 1, 2]


def saturated(z):
    return (z < 0.01) | (z > 0.99)


def measure(importance_weighted, seed, X, y):
    stream = streams.Stream(X, y, regime="r0", seed=seed, period=10**9)
    policy = NeuralBandit3(stream.n_features, stream.n_actions, seed=seed, importance_weighted=importance_weighted)
    out = run(policy, stream, ROUNDS)
    net = policy.net
    rows = np.random.default_rng((seed, 9)).choice(len(y), N_CONTEXTS, replace=False)
    live = np.broadcast_to(net.mask[:, None, :] > 0, net.b1.shape)  # padded hidden units do not count
    hid, outp = [], []
    for i in rows:
        h = sigmoid(np.einsum("mkhd,d->mkh", net.W1, X[i].astype(np.float64)) + net.b1)
        o = sigmoid((net.W2 * h).sum(-1) + net.b2)
        hid.append(saturated(h)[live].mean())
        outp.append(saturated(o).mean())
    return out["correct"][-10_000:].mean(), np.mean(outp), np.mean(hid), np.abs(net.W1).max()


def main():
    X, y = data()
    md = ["| update | accuracy, last 10k of 60k % | outputs saturated % | hidden units saturated % | largest first-layer weight |",
          "|---|---|---|---|---|"]
    for iw, name in ((False, "unweighted (default)"), (True, "literal 1/P")):
        r = np.array([measure(iw, seed, X, y) for seed in SEEDS])
        m, s = r.mean(0), r.std(0, ddof=1)
        md.append(f"| {name} | {100 * m[0]:.1f} ± {100 * s[0]:.1f} | {100 * m[1]:.1f} ± {100 * s[1]:.1f} | "
                  f"{100 * m[2]:.1f} ± {100 * s[2]:.1f} | {m[3]:.1f} ± {s[3]:.1f} |")
    (ROOT / "results/saturation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
