"""Approximate Thompson sampling with an epinet (Osband et al., 2023, "Approximate
Thompson Sampling via Epistemic Neural Networks") on the Covertype bandit.

Setup (ENN-DQN with discount 0, i.e. a one-step bandit):
  * ENN f(x, z) -> K logits (one per arm); P(reward=1 | x, arm a, z) = sigmoid(f(x, z)_a).
  * Each round: sample ONE epistemic index z ~ N(0, I), play argmax_a f(x, z)_a.
    The same z is used for all arms, so the sampled model is coherent across arms
    (this is where joint predictions matter).
  * Store (x, a, r) in a replay buffer (10,000). After every observation take one Adam
    step on a batch of 128 transitions and n_idx=5 index samples; loss is binary
    cross-entropy on the played arm's logit + L2 annealed as wd / N_seen.

Epinet:  f(x,z) = mu(x) + sigma_L([sg(phi(x)), z])^T z + sigma_P(x, z)
  * mu: MLP base network, phi: its last hidden layer, sg = stop-gradient.
  * sigma_L: small MLP g -> R^{dz x K}, contracted with z.
  * sigma_P: fixed random prior = sum_j z_j * (random MLP_j)(x), scaled, not trained.

Output file has the same layout as neuralbandit.py: cumulative rewards, shape
(T/log_every, R), keyed by agent name, so the plotting/regret code carries over.

Examples:
    python epinet_ts.py --steps 20000 --runs 1               # smoke test
    python epinet_ts.py --steps 500000 --runs 3 --device cuda
    python epinet_ts.py --agent mlp --steps 500000           # greedy MLP ablation
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralbandit import load_covtype, plot

K = 7


class BatchedMLP(nn.Module):
    """n independent MLPs evaluated in parallel: x (B, d) -> (n, B, out)."""

    def __init__(self, n, sizes):
        super().__init__()
        self.n = n
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for i, o in zip(sizes[:-1], sizes[1:]):
            self.W.append(nn.Parameter(torch.randn(n, i, o) * (2.0 / i) ** 0.5))
            self.b.append(nn.Parameter(torch.zeros(n, 1, o)))

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.n, -1, -1)
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.baddbmm(b, h, W)
            if l < len(self.W) - 1:
                h = F.relu(h)
        return h


class EpinetNet(nn.Module):
    def __init__(self, d, hidden=50, epi_hidden=15, dz=8, prior_hidden=50, prior_scale=1.0):
        super().__init__()
        self.dz, self.prior_scale = dz, prior_scale
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, K)
        self.g = nn.Sequential(nn.Linear(hidden + dz, epi_hidden), nn.ReLU(),
                               nn.Linear(epi_hidden, epi_hidden), nn.ReLU(),
                               nn.Linear(epi_hidden, dz * K))
        self.prior = BatchedMLP(dz, [d, prior_hidden, prior_hidden, K])
        for p in self.prior.parameters():
            p.requires_grad_(False)

    def learnable(self):
        return [p for n, p in self.named_parameters() if not n.startswith("prior.")]

    def forward(self, x, z):
        feat = self.body(x)
        mu = self.head(feat)
        phi = feat.detach()  # stop-gradient into the epinet
        g = self.g(torch.cat([phi, z], -1)).view(-1, self.dz, K)
        learn = (g * z.unsqueeze(-1)).sum(1)
        with torch.no_grad():
            prior = torch.einsum("nbk,bn->bk", self.prior(x), z)
            prior = prior * self.prior_scale / self.dz ** 0.5
        return mu + learn + prior


class MLPNet(nn.Module):
    """Baseline: same base network, no epistemic index (z is ignored)."""
    dz = 1

    def __init__(self, d, hidden=50):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, K))

    def learnable(self):
        return list(self.parameters())

    def forward(self, x, z):
        return self.net(x)


class ENNTSAgent:
    def __init__(self, net, d, device, buffer_size=10_000, batch=128, n_idx=5,
                 lr=1e-3, wd=0.1, epsilon=0.0, update_every=1):
        self.net, self.dev = net.to(device), device
        self.cap, self.batch, self.n_idx = buffer_size, batch, n_idx
        self.wd, self.eps, self.update_every = wd, epsilon, update_every
        self.dz = net.dz
        self.opt = torch.optim.Adam(net.learnable(), lr=lr)
        self.bx = torch.zeros(buffer_size, d, device=device)
        self.ba = torch.zeros(buffer_size, dtype=torch.long, device=device)
        self.br = torch.zeros(buffer_size, device=device)
        self.n = 0

    @torch.no_grad()
    def act(self, x):
        if self.eps > 0 and random.random() < self.eps:
            return torch.randint(0, K, (1,), device=self.dev)
        z = torch.randn(1, self.dz, device=self.dev)  # one index per round (Thompson sampling)
        return self.net(x, z).argmax(1)

    def observe(self, x, a, r):
        i = self.n % self.cap
        self.bx[i], self.ba[i], self.br[i] = x[0], a[0], r
        self.n += 1
        if self.n % self.update_every == 0:
            self._update()

    def _update(self):
        size = min(self.n, self.cap)
        idx = torch.randint(0, size, (self.batch,), device=self.dev)
        x, a, r = self.bx[idx], self.ba[idx], self.br[idx]
        # n_idx independent index samples; each z_j is shared by the whole batch
        z = torch.randn(self.n_idx, 1, self.dz, device=self.dev)
        z = z.expand(-1, self.batch, -1).reshape(-1, self.dz)
        logits = self.net(x.repeat(self.n_idx, 1), z)
        sel = logits.gather(1, a.repeat(self.n_idx).unsqueeze(1)).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(sel, r.repeat(self.n_idx))
        l2 = sum(p.pow(2).sum() for p in self.net.learnable())
        loss = loss + (self.wd / self.n) * l2  # L2 annealed with 1/N
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


def run_all(args, X, Y):
    """Steps `args.runs` independent agents in lock-step so progress can be
    reported as the mean over runs, exactly like neuralbandit.py."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    N, d = X.shape
    agents, pos = [], []
    for _ in range(args.runs):
        if args.agent == "epinet":
            net = EpinetNet(d, args.hidden, args.epi_hidden, args.dz,
                            args.prior_hidden, args.prior_scale)
        else:
            net = MLPNet(d, args.hidden)
        agents.append(ENNTSAgent(net, d, args.device, args.buffer, args.batch, args.n_idx,
                                 args.lr, args.wd, args.epsilon, args.update_every))
        pos.append(int(torch.randint(0, N, (1,))))  # random start per run
    cum = torch.zeros(args.runs, device=args.device)
    curve, t0 = [], time.time()
    window, last = 50 * args.log_every, np.zeros(args.runs)
    for t in range(args.steps):
        # same cumulative cyclic label shift as neuralbandit.py
        shift = t // args.drift_every if args.drift_every else 0
        for i, agent in enumerate(agents):
            x = X[pos[i]:pos[i] + 1]
            label = (Y[pos[i]] + shift) % K
            a = agent.act(x)
            r = (a[0] == label).float()
            agent.observe(x, a, r)
            cum[i] += r
            pos[i] = (pos[i] + 1) % N
        if (t + 1) % args.log_every == 0:
            curve.append(cum.cpu().numpy().copy())
        if (t + 1) % window == 0:
            acc = (curve[-1] - last).mean() / window  # mean over runs
            last = curve[-1]
            print(f"[{args.agent}] t={t+1:>8}  recent acc={acc:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return np.array(curve)  # (T/log_every, R) cumulative rewards


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["epinet", "mlp"], default="epinet")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--runs", type=int, default=1, help="independent agents, stepped in lock-step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drift-every", type=int, default=None)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--hidden", type=int, default=50)
    p.add_argument("--epi-hidden", type=int, default=15)
    p.add_argument("--dz", type=int, default=8)
    p.add_argument("--prior-hidden", type=int, default=50)
    p.add_argument("--prior-scale", type=float, default=1.0)
    p.add_argument("--wd", type=float, default=0.1, help="lambda in L2 = (lambda/N)*||theta||^2; tune it")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--buffer", type=int, default=10_000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n-idx", type=int, default=5)
    p.add_argument("--update-every", type=int, default=1)
    p.add_argument("--epsilon", type=float, default=0.0, help="only used by the mlp baseline")
    p.add_argument("--ref-acc", type=float, default=0.93)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default="epinet_results.npz")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()

    X, Y = load_covtype(a.device)
    np.savez(a.out, **{a.agent: run_all(a, X, Y)})  # (n_logs, R)
    print("saved", a.out)
    if a.plot:
        plot(a.out, a.ref_acc, 1000)


if __name__ == "__main__":
    main()
