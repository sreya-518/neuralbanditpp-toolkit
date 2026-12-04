from __future__ import annotations
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

# data: Forest Cover Type

N_CONTINUOUS = 10   # elevation, aspect, slope, 3 distances, 3 hillshades, fire-point distance

def equal_frequency_onehot(col: np.ndarray, n_bins: int = 5) -> np.ndarray:
  order = np.argsort(col, kind = "mergesort")
  ranks = np.empty(len(col), dtype = float)
  ranks[order] = np.arange(1, len(col) + 1)

  sorted_vals = col[order]
  starts = np.r_[0, np.flatnonzero(np.diff(sorted_vals)) +1]
  ends = np.r_[starts[1:], len(col)]
  avg = (starts + 1 + ends) / 2.0
  ranks[order] = np.repeat(avg, ends - starts)
  bins = np.minimum((ranks / len(col) * n_bins).astype(int), n_bins - 1)
  onehot = np.zeros((len(col), n_bins), dtype = np.uint8)
  onehot[np.arange(len(col)), bins] = 1
  return onehot

def load_covtype(path: str | None = None, seed: int = 0):
  if path:
    import pandas as pd
    raw = pd.read_csv(path, header=None).to_numpy()
    data, target = raw[:, :54].astype(float), raw[:, 54].astype(int)
  else:
    from sklearn.datasets import fetch_covtype
    d = fetch_covtype()
    data, target = d.data, d.target.astype(int)

  cont = [equal_frequency_onehot(data[:, j]) for j in range(N_CONTINUOUS)]
  cat = data[:, N_CONTINUOUS:54].astype(np.uint8)
  bias = np.ones((len(data), 1), dtype=np.uint8)
  X = np.hstack(cont + [cat, bias])
  y = target - 1

  perm = np.random.default_rng(seed).permutation(len(X))
  return X[perm], y[perm]

# building blocks

def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class MLPBank:
  """`n_models` NeuralBandit1 models that share the same hidden size C.

  Model j holds K one-hidden-layer networks N^{j,k}: x ↦ σ(w₂ · σ(W₁ x)), one per action,
  and its own learning rate λⱼ. Stacking them lets one NumPy call evaluate all of them.
  """

  def __init__(self, n_models, n_actions, dim, hidden, lrs, rng, init=0.5):
    self.W1 = rng.uniform(-init, init, (dim, n_actions, n_models, hidden))
    self.W2 = rng.uniform(-init, init, (n_actions, n_models, hidden + 1))   # last = bias
    self.lr = np.asarray(lrs, dtype=float)
    self.shape = (n_actions, n_models, hidden)

  def forward(self, x, nz):
    xs = x[nz]
    h = sigmoid((xs @ self.W1[nz].reshape(len(nz), -1)).reshape(self.shape))
    out = sigmoid((self.W2[..., :-1] * h).sum(-1) + self.W2[..., -1])
    self._xs, self._nz, self._h, self._out = xs, nz, h, out
    return out.T

  def backward(self, action, target, iw):
    h = self._h[action]
    o = self._out[action]
    d_out = (target - o) * o * (1.0 - o)
    w2 = self.W2[action]
    d_hid = d_out[:, None] * w2[:, :-1] * h * (1.0 - h)
    step = self.lr * iw
    w2[:, :-1] += (step * d_out)[:, None] * h
    w2[:, -1] += step * d_out
    self.W1[self._nz, action] += self._xs[:, None, None] * (step[:, None] * d_hid)
  
class Committee:
  """All M models of NB2 / NB3. Models are grouped by hidden size into MLPBanks.
  `configs` is a list of (hidden size C, learning rate λ)."""

  def __init__(self, configs, n_actions, dim, rng):
    self.configs = sorted(configs)
    self.banks = []
    for C in sorted({c for c, _ in self.configs}):
        lrs = [lr for c, lr in self.configs if c == C]
        self.banks.append(MLPBank(len(lrs), n_actions, dim, C, lrs, rng))

  def forward(self, x):
    nz = np.flatnonzero(x)
    return np.concatenate([b.forward(x, nz) for b in self.banks])

  def backward(self, action, target, iw):
    for b in self.banks:
        b.backward(action, target, iw)

class EXP3:
  def __init__(self, n_inst, n_arms, gamma):
    self.logw = np.zeros((n_inst, n_arms))
    self.gamma, self.M = gamma, n_arms

  def probs(self):
    w = np.exp(self.logw - self.logw.max(axis=1, keepdims=True))
    return (1 - self.gamma) * w / w.sum(axis=1, keepdims=True) + self.gamma / self.M

  def sample(self, rng):
    P = self.probs()
    u = rng.random((len(P), 1))
    arms = np.minimum((np.cumsum(P, axis=1) < u).sum(axis=1), self.M - 1)
    return arms, P[np.arange(len(P)), arms]

  def update(self, inst, arms, reward, p):
    self.logw[inst, arms] += self.gamma * reward / (p * self.M)


def importance_weight(p, clip):
  w = 1.0 / p
  return min(w, clip) if clip and clip > 0 else w


def epsilon_greedy(k_hat, n_actions, gamma, rng):
  k = k_hat if rng.random() >= gamma else int(rng.integers(n_actions))
  return k, (1 - gamma) * (k == k_hat) + gamma / n_actions

# policies: every policy has act(x) -> action and learn (reward)

class Policy:
  name = "policy"

  def act(self, x: np.ndarray) -> int:
      raise NotImplementedError

  def learn(self, reward: float) -> None:
      raise NotImplementedError


class NeuralBandit1(Policy):
  """Algorithm 1: one MLP per action, γ-greedy, importance-weighted backprop."""

  name = "NB1"

  def __init__(self, n_actions, dim, hidden=25, lr=0.1, gamma=0.005, iw_clip=5.0, seed=0):
    self.rng = np.random.default_rng(seed)
    self.K, self.gamma, self.iw_clip = n_actions, gamma, iw_clip
    self.bank = MLPBank(1, n_actions, dim, hidden, [lr], self.rng)

  def act(self, x):
    scores = self.bank.forward(x, np.flatnonzero(x))[0]
    self._k, self._p = epsilon_greedy(int(scores.argmax()), self.K, self.gamma, self.rng)
    return self._k

  def learn(self, reward):
    self.bank.backward(self._k, reward, importance_weight(self._p, self.iw_clip))


class NeuralBandit2(Policy):
  """Algorithm 2: one EXP3 chooses which NB1 model acts; all models learn from the outcome."""

  name = "NB2"

  def __init__(self, n_actions, dim, configs, gamma=0.005, gamma_model=0.1,
              propensity="mixture", iw_clip=5.0, seed=0):
    self.rng = np.random.default_rng(seed)
    self.K, self.gamma, self.propensity, self.iw_clip = n_actions, gamma, propensity, iw_clip
    self.committee = Committee(configs, n_actions, dim, self.rng)
    self.exp3 = EXP3(1, len(configs), gamma_model)

  def act(self, x):
    S = self.committee.forward(x)
    k_hat = S.argmax(axis=1)
    q = self.exp3.probs()[0]
    m = min(int((np.cumsum(q) < self.rng.random()).sum()), len(q) - 1)
    k, p_k = epsilon_greedy(int(k_hat[m]), self.K, self.gamma, self.rng)
    if self.propensity == "mixture":
        p_k = (1 - self.gamma) * q[k_hat == k].sum() + self.gamma / self.K
    self._m, self._qm, self._k, self._p = m, q[m], k, p_k
    return k

  def learn(self, reward):
    iw = importance_weight(self._p, self.iw_clip)
    self.committee.backward(self._k, reward, iw)
    self.exp3.update(0, self._m, reward, self._qm)


class NeuralBandit3(Policy):
  """Algorithm 3: one EXP3 per action chooses which model scores that action."""

  name = "NB3"

  def __init__(self, n_actions, dim, configs, gamma=0.005, gamma_model=0.1,
              exp3_update="all", iw_clip=5.0, seed=0):
    self.rng = np.random.default_rng(seed)
    self.K, self.gamma, self.exp3_update, self.iw_clip = n_actions, gamma, exp3_update, iw_clip
    self.committee = Committee(configs, n_actions, dim, self.rng)
    self.exp3 = EXP3(n_actions, len(configs), gamma_model)
    self._all = np.arange(n_actions)

  def act(self, x):
    S = self.committee.forward(x)
    m_k, q_k = self.exp3.sample(self.rng)
    s = S[m_k, self._all]
    k, p_k = epsilon_greedy(int(s.argmax()), self.K, self.gamma, self.rng)
    self._m, self._q, self._k, self._p = m_k, q_k, k, p_k
    return k

  def learn(self, reward):
    self.committee.backward(self._k, reward, importance_weight(self._p, self.iw_clip))
    if self.exp3_update == "all":
      self.exp3.update(self._all, self._m, reward, self._q)
    else:
      k = self._k
      self.exp3.update(k, self._m[k], reward, self._q[k])


class RandomPolicy(Policy):
  name = "Random"

  def __init__(self, n_actions, seed=0):
    self.rng, self.K = np.random.default_rng(seed), n_actions

  def act(self, x):
    return int(self.rng.integers(self.K))

  def learn(self, reward):
    pass


class Banditron(Policy):
  name = "Banditron"

  def __init__(self, n_actions, dim, gamma=0.005, seed=0):
    self.rng = np.random.default_rng(seed)
    self.K, self.gamma = n_actions, gamma
    self.W = np.zeros((n_actions, dim))

  def act(self, x):
    self._x, self._k_hat = x, int((self.W @ x).argmax())
    self._k, self._p = epsilon_greedy(self._k_hat, self.K, self.gamma, self.rng)
    return self._k

  def learn(self, reward):
    self.W[self._k_hat] -= self._x
    if reward > 0:
        self.W[self._k] += self._x / self._p


class _LinearDisjoint(Policy):
  def __init__(self, n_actions, dim, seed=0):
    self.rng = np.random.default_rng(seed)
    self.K = n_actions
    self.A_inv = np.tile(np.eye(dim), (n_actions, 1, 1))
    self.b = np.zeros((n_actions, dim))
    self.theta = np.zeros((n_actions, dim))

  def _mean_and_width(self, x):
    nz = np.flatnonzero(x)
    Ax = self.A_inv[:, :, nz] @ x[nz]
    self._x, self._Ax = x, Ax
    return self.theta @ x, np.sqrt(np.maximum(Ax @ x, 0.0))

  def learn(self, reward):
    k, x, Ax = self._k, self._x, self._Ax[self._k]
    self.A_inv[k] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
    self.b[k] += reward * x
    self.theta[k] = self.A_inv[k] @ self.b[k]


class LinUCB(_LinearDisjoint):
  name = "LinUCB"

  def __init__(self, n_actions, dim, alpha=0.1, seed=0):
    super().__init__(n_actions, dim, seed)
    self.alpha = alpha

  def act(self, x):
    mean, width = self._mean_and_width(x)
    self._k = int((mean + self.alpha * width).argmax())
    return self._k


class ContextualTS(_LinearDisjoint):
  name = "CTS"

  def __init__(self, n_actions, dim, v=0.1, seed=0):
    super().__init__(n_actions, dim, seed)
    self.v = v

  def act(self, x):
    mean, width = self._mean_and_width(x)
    self._k = int((mean + self.v * width * self.rng.standard_normal(self.K)).argmax())
    return self._k


def model_grid(hidden=(1, 5, 25, 50, 100), lrs=(0.01, 0.1, 1.0)):
  return [(int(c), float(lr)) for c in hidden for lr in lrs]


def make_policy(algo, n_actions, dim, args, seed):
  configs = model_grid(args.hidden, args.lrs)
  if algo == "random":
    return RandomPolicy(n_actions, seed)
  if algo == "banditron":
    return Banditron(n_actions, dim, args.gamma, seed)
  if algo == "linucb":
    return LinUCB(n_actions, dim, args.alpha, seed)
  if algo == "cts":
    return ContextualTS(n_actions, dim, args.cts_v, seed)
  if algo == "nb1":
    return NeuralBandit1(n_actions, dim, args.nb1_hidden, args.nb1_lr, args.gamma, args.iw_clip, seed)
  if algo == "nb2":
    return NeuralBandit2(n_actions, dim, configs, args.gamma, args.gamma_model,
                          args.nb2_propensity, args.iw_clip, seed)
  if algo == "nb3":
    return NeuralBandit3(n_actions, dim, configs, args.gamma, args.gamma_model,
                          args.nb3_exp3_update, args.iw_clip, seed)
  raise ValueError(f"unknown algorithm {algo!r}")

  # Simulation

_X = _Y = None   # dataset, set once per worker process


def _init_worker(X, Y):
  global _X, _Y
  _X, _Y = X, Y


def run_one(algo, setting, run, args):
  X, Y = _X, _Y
  n, K, D = len(X), int(Y.max()) + 1, X.shape[1]
  start = int(np.random.default_rng(args.seed + run).integers(n))
  drift = args.drift_every if setting == "nonstationary" else 0
  policy = make_policy(algo, K, D, args, seed=args.seed * 1000 + run)

  T = args.steps
  correct = np.empty(T, dtype=np.uint8)
  t0 = time.time()
  for t in range(T):
    i = (start + t) % n
    label = Y[i] if not drift else (Y[i] + t // drift) % K
    a = policy.act(X[i].astype(np.float64))
    r = 1.0 if a == label else 0.0
    policy.learn(r)
    correct[t] = r

  cum_reward = np.cumsum(correct, dtype=np.int64)
  steps = np.arange(args.log_every, T + 1, args.log_every)
  regret = args.ref_acc * steps - cum_reward[steps - 1]
  last_acc = correct[-min(100_000, T):].mean()
  return algo, setting, run, steps, regret, last_acc, time.time() - t0

# output

LABELS = {"random": "Random", "banditron": "Banditron", "linucb": "LinUCB", "cts": "CTS",
          "nb1": "NB1", "nb2": "NB2", "nb3": "NB3"}

COLORS = {"nb2": "#257de0", "nb3": "#f47230", "banditron": "#00b894", "linucb": "#f2a600",
          "cts": "#ee7fac", "nb1": "#008a17", "random": "#666666"}


def plot_figure1(curves, settings, args, path):
  import matplotlib
  import matplotlib.ticker
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  titles = {"stationary": "Stationary stream",
            "nonstationary": f"Non-stationary (classes rotate every {args.drift_every:,} steps)"}
  fig, axes = plt.subplots(1, len(settings), figsize=(6.2 * len(settings), 4.6),
                          sharey=True, squeeze=False)
  for ax, setting in zip(axes[0], settings):
    for algo in sorted(curves[setting], key=lambda a: list(COLORS).index(a)):
      steps, mean = curves[setting][algo]
      ax.plot(steps, mean, color=COLORS[algo], lw=1.6,
              ls=":" if algo == "random" else "-", label=LABELS[algo])
    if setting == "nonstationary":
      for d in range(args.drift_every, args.steps, args.drift_every):
          ax.axvline(d, color="#c2c2c2", lw=0.8, ls="--", zorder=0)
    ax.set_title(titles[setting], fontsize=11, color="#191919", loc="left")
    ax.set_xlabel("Time step", color="#666666")
    ax.grid(True, color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
      ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
      lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else (f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}")))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
  axes[0][0].set_ylabel(f"Cumulative regret (vs. {args.ref_acc:.0%} offline reference)",
                      color="#666666")
  axes[0][-1].legend(frameon=False, loc="upper left", fontsize=9)
  fig.suptitle("Cumulative regret on Forest Cover Type (mean over runs)",
              x=0.01, ha="left", fontsize=12, color="#191919")
  fig.tight_layout()
  fig.savefig(path, dpi=150)
  plt.close(fig)


def main():
  p = argparse.ArgumentParser(description = (__doc__ or "NeuralBandit replication").split("\n\n")[0],
                              formatter_class = argparse.RawDescriptionHelpFormatter)
  p.add_argument("--data", default=None, help="path to covtype.data(.gz); default: sklearn download")
  p.add_argument("--steps", type=int, default=2_500_000)
  p.add_argument("--runs", type=int, default=10)
  p.add_argument("--algos", default="random,banditron,linucb,cts,nb2,nb3",
                  help="comma list from random,banditron,linucb,cts,nb1,nb2,nb3")
  p.add_argument("--settings", default="stationary,nonstationary")
  p.add_argument("--drift-every", type=int, default=500_000)
  p.add_argument("--gamma", type=float, default=0.005, help="action exploration γ")
  p.add_argument("--gamma-model", type=float, default=0.1, help="EXP3 exploration γ_model")
  p.add_argument("--hidden", default="1,5,25,50,100", help="hidden sizes of the model grid")
  p.add_argument("--lrs", default="0.01,0.1,1", help="learning rates λ of the model grid")
  p.add_argument("--nb1-hidden", type=int, default=25)
  p.add_argument("--nb1-lr", type=float, default=0.1)
  p.add_argument("--nb2-propensity", choices=["mixture", "chosen"], default="mixture")
  p.add_argument("--nb3-exp3-update", choices=["all", "played"], default="all")
  p.add_argument("--iw-clip", type=float, default=5.0,
                  help="cap on the importance weight 1/P of Eq. (1); 0 = no cap (paper-literal)")
  p.add_argument("--alpha", type=float, default=0.1, help="LinUCB exploration α")
  p.add_argument("--cts-v", type=float, default=0.1, help="CTS posterior scale v")
  p.add_argument("--ref-acc", type=float, default=0.93, help="offline reference accuracy")
  p.add_argument("--log-every", type=int, default=10_000)
  p.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", default="results")
  args = p.parse_args()
  args.hidden = [int(v) for v in args.hidden.split(",")]
  args.lrs = [float(v) for v in args.lrs.split(",")]
  algos = [a.strip().lower() for a in args.algos.split(",")]
  settings = [s.strip().lower() for s in args.settings.split(",")]
  os.makedirs(args.out, exist_ok=True)

  X, Y = load_covtype(args.data, args.seed)
  print(f"data: {X.shape[0]:,} contexts × {X.shape[1] - 1} binary features (+bias), "
        f"{int(Y.max()) + 1} actions")

  tasks = [(a, s, r) for s in settings for r in range(args.runs) for a in algos]
  results = []
  if args.jobs > 1:
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker, initargs=(X, Y)) as ex:
      futs = [ex.submit(run_one, a, s, r, args) for a, s, r in tasks]
      for f in as_completed(futs):
        results.append(f.result())
        a, s, r, *_, acc, sec = results[-1]
        print(f"  {LABELS[a]:9s} {s:13s} run {r}: last-100k acc {acc:.3f}  ({sec:.0f}s)")
  else:
    _init_worker(X, Y)
    for a, s, r in tasks:
      results.append(run_one(a, s, r, args))
      print(f"  {LABELS[a]:9s} {s:13s} run {r}: last-100k acc {results[-1][5]:.3f}  "
            f"({results[-1][6]:.0f}s)")

  # aggregate over runs
  curves = {s: {} for s in settings}
  rows = []
  for s in settings:
    for a in algos:
      res = [x for x in results if x[0] == a and x[1] == s]
      regrets = np.stack([x[4] for x in res])
      accs = np.array([x[5] for x in res])
      curves[s][a] = (res[0][3], regrets.mean(axis=0))
      rows.append((s, LABELS[a], regrets[:, -1].mean(), regrets[:, -1].std(),
                  accs.mean(), accs.std()))

  with open(os.path.join(args.out, "summary.csv"), "w") as f:
    f.write("setting,algorithm,final_regret_mean,final_regret_std,"
            "last100k_acc_mean,last100k_acc_std\n")
    for row in rows:
      f.write("{},{},{:.1f},{:.1f},{:.4f},{:.4f}\n".format(*row))
  for s in settings:
    steps = next(iter(curves[s].values()))[0]
    cols = np.column_stack([steps] + [curves[s][a][1] for a in algos])
    np.savetxt(os.path.join(args.out, f"regret_{s}.csv"), cols, delimiter=",",
              header="step," + ",".join(LABELS[a] for a in algos), comments="", fmt="%.1f")
  plot_figure1(curves, settings, args, os.path.join(args.out, "figure1.png"))

  print(f"\n{'setting':14s} {'algorithm':10s} {'final regret':>14s} {'last-100k acc':>14s}")
  for s, a, rm, rs, am, as_ in rows:
    print(f"{s:14s} {a:10s} {rm:14,.0f} {am:10.3f} ± {as_:.3f}")
  print(f"\nsaved summary.csv, regret_*.csv and figure1.png to {args.out}/")


if __name__ == "__main__":
    main()