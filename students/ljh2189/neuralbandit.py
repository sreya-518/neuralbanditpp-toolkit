"""NeuralBandit1/2/3 (Allesiardo, Feraud, Bouneffouf, 2014) in PyTorch.

Design choices
- Manual backprop (no autograd): one-hidden-layer MLP per (model, arm), sigmoid
  hidden + sigmoid output, quadratic loss, SGD with importance weight 1/P_t(k).
- All R independent runs are batched into single tensors, so 10 runs cost
  about the same wall-clock as 1 on a GPU.
- Models with different hidden sizes share one padded tensor (H = max hidden);
  unused hidden units are masked to 0, so they never affect output or updates.

Usage (smoke test, CPU):
    python neuralbandit.py --modes nb1 --steps 20000 --runs 2
Full-ish run (GPU recommended):
    python neuralbandit.py --modes nb1 nb2 nb3 --steps 2250000 --runs 10 --device cuda
Non-stationary:
    python neuralbandit.py --modes nb2 nb3 --drift-every 500000 --out drift.npz
LinUCB baseline on the same stream (mode name "linucb", width via --alpha):
    python neuralbandit.py --modes linucb nb2 --alpha 0.5 --steps 500000
"""
import argparse
import itertools
import time

import numpy as np
import torch

HIDDEN = [1, 5, 25, 50, 100]
LRS = [0.01, 0.1, 1.0]
K = 7  # Forest Cover Type classes = arms


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_covtype(device):
    """94 binary features: 10 continuous -> 5 equal-frequency bins (one-hot)
    + 44 existing binary columns. Shuffled once, as in the paper."""
    from sklearn.datasets import fetch_covtype
    from sklearn.preprocessing import KBinsDiscretizer

    data = fetch_covtype()
    X, y = data.data, data.target - 1
    perm = np.random.RandomState(0).permutation(len(y))
    X, y = X[perm], y[perm]
    cont = KBinsDiscretizer(n_bins=5, encode="onehot-dense",
                            strategy="quantile").fit_transform(X[:, :10])
    Xb = np.concatenate([cont, X[:, 10:]], axis=1).astype(np.float32)
    print("feature dim:", Xb.shape[1], "(paper reports 94)")
    return (torch.tensor(Xb, device=device),
            torch.tensor(y, device=device, dtype=torch.long))


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
class NeuralBandit:
    """mode: 'nb1' (single model), 'nb2' (one EXP3 over models),
    'nb3' (one EXP3 per action)."""

    def __init__(self, mode, R, d, models, gamma=0.005, gamma_model=0.1,
                 iw_clip=None, device="cpu"):
        assert mode in ("nb1", "nb2", "nb3")
        if mode == "nb1":
            assert len(models) == 1
        self.mode, self.R, self.d = mode, R, d
        self.M, self.H = len(models), max(h for h, _ in models)
        self.gamma, self.gm, self.iw_clip, self.dev = gamma, gamma_model, iw_clip, device
        M, H = self.M, self.H

        self.hmask = torch.zeros(M, H, device=device)
        for i, (h, _) in enumerate(models):
            self.hmask[i, :h] = 1.0
        self.lr = torch.tensor([l for _, l in models], device=device)

        u = lambda *s: torch.rand(*s, device=device) - 0.5  # U(-0.5, 0.5)
        # W1 layout (R, d, M, K, H) so the forward pass is a single bmm.
        self.W1 = u(R, d, M, K, H)
        self.b1 = torch.zeros(R, M, K, H, device=device)
        self.W2 = u(R, M, K, H)
        self.b2 = torch.zeros(R, M, K, device=device)

        G = K if mode == "nb3" else 1
        self.logw = torch.zeros(R, G, M, device=device)  # EXP3 log-weights
        self.ar = torch.arange(R, device=device)

    def _forward(self, x):
        R, M, H = self.R, self.M, self.H
        pre = torch.bmm(x.unsqueeze(1), self.W1.view(R, self.d, -1)).view(R, M, K, H)
        a = torch.sigmoid(pre + self.b1) * self.hmask[None, :, None, :]
        o = torch.sigmoid((a * self.W2).sum(-1) + self.b2)  # (R, M, K)
        return a, o

    def _model_probs(self):  # eq. (2)
        return (1 - self.gm) * torch.softmax(self.logw, -1) + self.gm / self.M

    @torch.no_grad()
    def step(self, x, labels):
        """x: (R, d) float, labels: (R,) long. Returns reward (R,)."""
        R, M, ar = self.R, self.M, self.ar
        a, o = self._forward(x)
        pm = self._model_probs()  # (R, G, M)

        # 1) which model scores each arm
        if self.mode == "nb3":
            m = torch.multinomial(pm.reshape(-1, M), 1).view(R, K)  # one model per action
            s = o.gather(1, m.unsqueeze(1)).squeeze(1)               # (R, K)
        else:
            m = torch.multinomial(pm[:, 0], 1).squeeze(1)            # (R,)
            s = o[ar, m]                                             # (R, K)

        # 2) epsilon-greedy over arms: P(k) = (1-g) 1[k = khat] + g/K
        P = torch.full((R, K), self.gamma / K, device=self.dev)
        P[ar, s.argmax(1)] += 1 - self.gamma
        kt = torch.multinomial(P, 1).squeeze(1)
        y = (kt == labels).float()

        iw = 1.0 / P[ar, kt]
        if self.iw_clip is not None:
            iw = iw.clamp(max=self.iw_clip)

        # 3) update played arm's network in EVERY model (eq. 1)
        a_k = a[ar, :, kt]                   # (R, M, H)
        o_k = o[ar, :, kt]                   # (R, M)
        W2k = self.W2[ar, :, kt]             # (R, M, H)
        d_o = (o_k - y[:, None]) * o_k * (1 - o_k)
        st = self.lr[None] * iw[:, None]     # (R, M)
        d_a = d_o.unsqueeze(-1) * W2k * a_k * (1 - a_k)

        self.W2[ar, :, kt] = W2k - (st * d_o).unsqueeze(-1) * a_k
        self.b2[ar, :, kt] = self.b2[ar, :, kt] - st * d_o
        self.b1[ar, :, kt] = self.b1[ar, :, kt] - st.unsqueeze(-1) * d_a
        self.W1[ar, :, :, kt] = (self.W1[ar, :, :, kt]
                                 - x[:, :, None, None] * (st.unsqueeze(-1) * d_a).unsqueeze(1))

        # 4) EXP3 update (eq. 3), only for the model that was actually played
        if self.mode != "nb1":
            if self.mode == "nb3":
                g, mm = kt, m[ar, kt]        # EXP3 of the played action
            else:
                g, mm = torch.zeros_like(kt), m
            p = pm[ar, g, mm]
            self.logw[ar, g, mm] += self.gm * y / (p * M)
            self.logw -= self.logw.max(-1, keepdim=True).values  # numerical stability
        return y


class LinUCB:
    """Disjoint LinUCB (Li et al. 2010): one ridge regression per arm,
    score_k = theta_k.x + alpha * sqrt(x^T A_k^{-1} x). Deterministic (no epsilon).
    A_k^{-1} is kept up to date with Sherman-Morrison, in float64 (float32 on MPS).
    Batched over R independent runs, same step() interface as NeuralBandit."""

    def __init__(self, R, d, alpha=0.5, device="cpu"):
        self.R, self.d, self.alpha, self.dev = R, d, alpha, device
        # float64 avoids drift in the rank-1 updates, but MPS (Apple GPU) has no float64
        dt = torch.float32 if torch.device(device).type == "mps" else torch.float64
        self.dt = dt
        self.Ainv = torch.eye(d, dtype=dt, device=device).expand(R, K, d, d).clone()
        self.b = torch.zeros(R, K, d, dtype=dt, device=device)
        self.ar = torch.arange(R, device=device)

    @torch.no_grad()
    def step(self, x, labels):
        ar = self.ar
        x = x.to(self.dt)                                          # (R, d)
        Ainv_x = torch.einsum("rkde,re->rkd", self.Ainv, x)       # A_k^{-1} x
        theta = torch.einsum("rkde,rke->rkd", self.Ainv, self.b)  # A_k^{-1} b_k
        mean = (theta * x.unsqueeze(1)).sum(-1)                   # (R, K)
        var = (Ainv_x * x.unsqueeze(1)).sum(-1).clamp_min(0)
        kt = (mean + self.alpha * var.sqrt()).argmax(1)
        y = (kt == labels).to(self.dt)

        v = Ainv_x[ar, kt]                                        # (R, d), A^{-1} is symmetric
        denom = 1.0 + var[ar, kt]
        new = self.Ainv[ar, kt] - v.unsqueeze(2) * v.unsqueeze(1) / denom[:, None, None]
        self.Ainv[ar, kt] = 0.5 * (new + new.transpose(1, 2))  # keep symmetric (matters in float32)
        self.b[ar, kt] = self.b[ar, kt] + y.unsqueeze(-1) * x
        return y.float()


# --------------------------------------------------------------------------
# Experiment loop
# --------------------------------------------------------------------------
def run(mode, X, Y, R, T, models, drift_every=None, log_every=1000,
        gamma=0.005, gamma_model=0.1, iw_clip=None, seed=0, device="cpu", alpha=0.5):
    torch.manual_seed(seed)
    N, d = X.shape
    if mode == "linucb":
        agent = LinUCB(R, d, alpha, device)
    else:
        agent = NeuralBandit(mode, R, d, models, gamma, gamma_model, iw_clip, device)
    pos = torch.randint(0, N, (R,), device=device)  # random start per run
    cum = torch.zeros(R, device=device)
    curve, t0 = [], time.time()
    window, last = 50 * log_every, np.zeros(R)
    for t in range(T):
        labels = Y[pos]
        if drift_every:  # cyclic label shift, cumulative: 1->2, 2->3, ..., 7->1
            labels = (labels + t // drift_every) % K
        cum += agent.step(X[pos], labels)
        pos = (pos + 1) % N
        if (t + 1) % log_every == 0:
            curve.append(cum.cpu().numpy().copy())
        if (t + 1) % window == 0:
            acc = (curve[-1] - last).mean() / window  # mean over runs
            last = curve[-1]
            print(f"[{mode}] t={t+1:>8}  recent acc={acc:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return np.array(curve)  # (T/log_every, R) cumulative rewards


def plot(npz_path, ref_acc, log_every):
    import matplotlib.pyplot as plt
    z = np.load(npz_path)
    for name in z.files:
        cum = z[name]
        steps = np.arange(1, len(cum) + 1) * log_every
        plt.plot(steps, (ref_acc * steps[:, None] - cum).mean(1), label=name)
    plt.xlabel("time step"); plt.ylabel("cumulated regret"); plt.legend();
    plt.savefig("regret.png", dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["nb1"], choices=["nb1", "nb2", "nb3", "linucb"])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--drift-every", type=int, default=None)
    p.add_argument("--gamma", type=float, default=0.005)
    p.add_argument("--gamma-model", type=float, default=0.1)
    p.add_argument("--nb1-hidden", type=int, default=25)
    p.add_argument("--nb1-lr", type=float, default=0.1)
    p.add_argument("--iw-clip", type=float, default=None,
                   help="optional cap on 1/P(k); the paper does not use one")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="LinUCB exploration width (the paper does not report its value; tune it)")
    p.add_argument("--ref-acc", type=float, default=0.93)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default="results.npz")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()

    X, Y = load_covtype(a.device)
    grid = list(itertools.product(HIDDEN, LRS))  # 15 models
    out = {}
    for mode in a.modes:
        models = [(a.nb1_hidden, a.nb1_lr)] if mode == "nb1" else grid  # unused by linucb
        out[mode] = run(mode, X, Y, a.runs, a.steps, models, a.drift_every,
                        gamma=a.gamma, gamma_model=a.gamma_model,
                        iw_clip=a.iw_clip, device=a.device, alpha=a.alpha)
    np.savez(a.out, **out)
    if a.plot:
        plot(a.out, a.ref_acc, 1000)


if __name__ == "__main__":
    main()
