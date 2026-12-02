"""
extension.py
Change-point extension of NeuralBandit for recurring / adversarial drift.

CusumDetector        detects a rise in the loss stream.
ModelLibrary         bounded store (LRU) of model snapshots, one per regime seen so far.
NeuralBanditCPM      NeuralBandit2 + detector + recall-or-spawn (or reset / oracle variants).
make_extension(name) factory used by run.py (names listed in EXT_DEFAULT).
"""
import re

import torch

from algorithms.bandits import NeuralBandit2, _eps_greedy

class CusumDetector:
    """One-sided CUSUM that detects an INCREASE in a loss stream with values in [0, 1]
    (e.g. 1 - reward, or the squared error of the reward model).

        g_t = max(0, g_{t-1} + (loss_t - ref_t - slack));   alarm when g_t > threshold

    ref_t is a slow exponential moving average of the loss (running mean during the first `warmup`
    steps). It is frozen while evidence is accumulating (g > threshold / 4), so a change is not
    absorbed into the baseline.

    After an alarm the agent is busy adapting, so the detector is quiet for `refractory` steps and then
    re-baselines on the current (fast-averaged) loss: a new alarm needs a further worsening, not the
    leftovers of the old one. `update(loss)` returns True on an alarm.

    Rule of thumb: false-alarm probability per excursion ~ exp(-2 * slack * threshold / var(loss)).
    """

    def __init__(self, slack=0.2, threshold=20.0, rate=1e-3, fast_rate=0.01,
                 refractory=5000, warmup=1000):
        self.slack, self.h = slack, threshold
        self.rate, self.fast_rate = rate, fast_rate
        self.refractory, self.warmup = refractory, warmup
        self.reset()

    def reset(self):
        """Forget everything and start a new warm-up."""
        self.t = 0
        self.ref = 0.0
        self.fast = 0.0
        self.g = 0.0
        self.quiet_until = self.warmup
        self.after_alarm = False
    
    def silence(self):
        """Enter the post-alarm quiet period without having fired (another detector raised the alarm)."""
        self.g = 0.0
        self.quiet_until = self.t + self.refractory
        self.after_alarm = True
    
    def update(self, loss):
        self.t += 1
        t = self.t
        self.fast = loss if t == 1 else self.fast + self.fast_rate * (loss - self.fast)
        if t <= self.quiet_until:
            if not self.after_alarm:                      # initial warm-up: running mean as the reference
                self.ref += (loss - self.ref) / t
            elif t == self.quiet_until:                   # end of refractory: re-baseline on the current level
                self.ref, self.after_alarm = self.fast, False
            return False
        d = loss - self.ref
        self.g = max(0.0, self.g + d - self.slack)
        if self.g < 0.25 * self.h:                        # freeze the reference while evidence builds up
            self.ref += self.rate * d
        if self.g > self.h:
            self.g = 0.0
            self.quiet_until = t + self.refractory
            self.after_alarm = True
            return True
        return False

class OpponentSurprise:
    """Second detector signal: how surprising is the opponent's observed action?

    Keeps a running estimate P[prev, next] of the opponent's transition probabilities (count-based at first, then an
    exponential average with `rate`) and returns loss = 1 - P[prev, action] in [0, 1] BEFORE learning from the action.
    The loss rises when the opponent switches strategy, whatever the agent does."""

    def __init__(self, n_actions, rate=0.002):
        self.P = torch.full((n_actions, n_actions), 1.0 / n_actions)
        self.n = [0] * n_actions
        self.rate, self.prev = rate, None

    def update(self, action):
        loss = 0.0
        if self.prev is not None:
            row = self.P[self.prev]
            loss = 1.0 - float(row[action])
            r = max(1.0 / (self.n[self.prev] + 2), self.rate)
            row *= 1 - r
            row[action] += r
            self.n[self.prev] += 1
        self.prev = action
        return loss
class NeuralOpponentModel:
    """Neural version of OpponentSurprise: a small MLP (one-hot previous action -> tanh hidden layer -> softmax) trained
    online by SGD to predict the opponent's next action. update(action) returns loss = 1 - p(action) in [0, 1] BEFORE
    the gradient step, so the loss rises when the opponent's strategy changes and falls again as the network adapts.
    Hand-written backprop; own generator (does not touch the global random state)."""

    def __init__(self, n_actions, hidden=16, lr=0.02, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W1 = torch.rand(n_actions, hidden, generator=g) - 0.5      # row j = hidden pre-activation for previous action j
        self.b1 = torch.zeros(hidden)
        self.W2 = (torch.rand(hidden, n_actions, generator=g) - 0.5) * 0.1
        self.b2 = torch.zeros(n_actions)
        self.lr, self.prev, self.n = lr, None, n_actions

    @torch.no_grad()
    def update(self, action):
        loss = 0.0
        if self.prev is not None:
            h = torch.tanh(self.W1[self.prev] + self.b1)
            p = torch.softmax(h @ self.W2 + self.b2, -1)
            loss = 1.0 - float(p[action])
            d = p.clone()
            d[action] -= 1.0                                            # d cross-entropy / d logits
            dh = (self.W2 @ d) * (1 - h * h)
            self.W2 -= self.lr * torch.outer(h, d)
            self.b2 -= self.lr * d
            self.W1[self.prev] -= self.lr * dh
            self.b1 -= self.lr * dh
        self.prev = action
        return loss


# ---------------------------------------------------------------- memory
class ModelLibrary:
    """Bounded store of model snapshots (weights of all M x K networks + the EXP3 log-weights).
    Least-recently-used entries are evicted when it is full."""

    def __init__(self, size):
        self.size, self.entries, self._next = size, [], 0

    def add(self, state, t):
        if self.size <= 0:
            return None
        if len(self.entries) >= self.size:
            self.entries.remove(min(self.entries, key=lambda e: e["used"]))
        e = {"id": self._next, "born": t, "used": t, "state": state}
        self._next += 1
        self.entries.append(e)
        return e

    def nbytes(self):
        """Float32 bytes of the stored parameters (padding of the smaller models not counted separately)."""
        return sum(v.numel() * 4 for e in self.entries for v in e["state"].values())


# ---------------------------------------------------------------- agent
class NeuralBanditCPM(NeuralBandit2):
    """NeuralBandit2 with change detection and memory.

    watch    : feed 1 - reward to the detector (or, for the ORACLE variants, use the true change points).
    on alarm : on_alarm="recall": snapshot the current model into the library (in place if it is a recalled
                 entry) and PROBE the stored models; on_alarm="reset": restart from the initial weights.
    probe    : right after a change the logged data is almost all failures (the old policy keeps playing the old
               arm), so stored models cannot be told apart by scoring them on it. Instead each stored model
               (most recently used first, the snapshot just taken excluded) acts greedily for `n_probe` rounds and
               its REAL hit rate is measured. The first model whose hit rate recovers `accept` of its skill above
               chance (1/K) from when it was saved is RECALLED (weights + EXP3 state); if none passes, SPAWN: keep
               the current model, which keeps learning (also during the probe, from the probe rounds) and becomes a
               new regime model. Probing is cheap because the current model is failing right after a change anyway.
    Without alarms the agent is identical to NeuralBandit2 (same random stream).
    fresh: on SPAWN (no stored model matches) restart from the initial weights instead of keeping the adapting model.
    signal: what the detectors watch, joined with "+" (an alarm is raised when ANY of them fires):
        "reward"    1 - reward
        "model"     squared error of the neural reward model: sum_m P(model m) * (predicted reward of the played arm - reward)^2
        "opponent"  surprise of the opponent's observed action under a count-based transition table   (games only)
        "neural"    surprise under a small neural network trained online to predict the opponent's action (games only)
        "both" = "reward+opponent".
    Logs: .events (alarm steps), .decisions (step, 1 = recall / 0 = spawn, born step of the recalled entry)."""

    def __init__(self, dim, n_arms, library_size=8, n_probe=100, accept=0.6, on_alarm="recall",
                 detector=None, oracle=None, signal="reward", fresh=False, seed=0, **kw):
        super().__init__(dim, n_arms, seed=seed, **kw)
        assert on_alarm in ("recall", "reset")
        self.on_alarm, self.n_probe, self.accept, self.fresh = on_alarm, n_probe, accept, fresh
        self.oracle = None if oracle is None else set(int(c) for c in oracle)
        signals = signal.replace("both", "reward+opponent").split("+")
        assert set(signals) <= {"reward", "model", "opponent", "neural"}, signal
        self.dets, self.opp_models, self._loss = {}, {}, {}                # detectors / opponent models by signal
        if self.oracle is None:                                            # (no detectors for the oracle)
            for sig in signals:
                self.dets[sig] = (detector or CusumDetector()) if sig == "reward" else \
                    CusumDetector(slack=0.05 if sig == "model" else 0.15)      # squared error has a smaller range
            if "opponent" in signals:                                      # these need agent.observe(opponent_action) each round
                self.opp_models["opponent"] = OpponentSurprise(dim)
            if "neural" in signals:
                self.opp_models["neural"] = NeuralOpponentModel(dim, lr=0.005, seed=seed)
        self.lib = ModelLibrary(library_size)
        self.init_state = self._state()
        self.current = None                  # library entry the current model was recalled from (None = new regime)
        self.acc = 0.0                       # running hit rate of the current model (stored with each snapshot)
        self.t, self.probe = 0, None         # probe = {"queue": [entries], "n": rounds so far, "hits": hits so far}
        self.events, self.decisions = [], []

    # -- model state
    def _state(self):
        return {"W1": self.bank.W1.clone(), "W2": self.bank.W2.clone(), "logw": self.exp3.logw.clone()}

    def _load(self, s):
        self.bank.W1.copy_(s["W1"])
        self.bank.W2.copy_(s["W2"])
        self.exp3.logw.copy_(s["logw"])

    # -- acting
    def act(self, x):
        if self.probe is not None:
            return self._probe_act(x)
        p_model = self.exp3.probs()
        m = int(self.exp3.sample(p_model)[0])
        scores = self.bank.scores(x)
        p_arm = _eps_greedy(scores, self.gamma)
        self._p_model, self._p_mix, self._scores = p_model[0], p_model[0] @ p_arm, scores
        self.last_model = m
        return int(torch.multinomial(p_arm[m], 1, generator=self.g))

    @torch.no_grad()
    def _probe_act(self, x):
        """Greedy arm of the stored model being probed (its EXP3-weighted mixture of the M models)."""
        s = self.probe["queue"][0]["state"]
        M = s["logw"].shape[-1]
        h = torch.sigmoid(torch.einsum("d,mkdc->mkc", x, s["W1"])) * self.bank.mask[:, None, :]
        out = torch.sigmoid((h * s["W2"]).sum(-1))                                      # [M, K]
        w = (1 - self.exp3.gm) * torch.softmax(s["logw"][0], -1) + self.exp3.gm / M
        return int((w @ out).argmax())

    def update(self, x, arm, reward):
        if self.probe is not None:
            self._probe_update(x, arm, reward)
            return
        self._loss["model"] = float(self._p_model @ (self._scores[:, arm] - reward) ** 2)     # reward-model error, before learning
        super().update(x, arm, reward)
        self.t += 1
        self.acc += (reward - self.acc) / min(self.t, 2000)
        if self._detect(reward):
            self._silence()
            if self.dets:
                self.events.append(self.t - 1)
            self._on_alarm()

    def observe(self, opponent_action):
        """Games only: the opponent's action in this round, called BEFORE update()."""
        for name, m in self.opp_models.items():
            self._loss[name] = m.update(int(opponent_action))

    def _detect(self, reward):
        if self.oracle is not None:
            return self.t in self.oracle
        fired = False
        for name, d in self.dets.items():                                  # every detector sees every round
            if name == "reward":
                loss = 1.0 - reward
            elif name not in self._loss:
                raise RuntimeError(f"signal={name!r} needs agent.observe(opponent_action) every round")
            else:
                loss = self._loss[name]
            fired |= d.update(loss)
        return fired

    def _silence(self):
        for d in self.dets.values():
            d.silence()

    def _probe_update(self, x, arm, reward):
        self._scores, self._p_model = self.bank.scores(x), self.exp3.probs()[0]
        self._loss["model"] = float(self._p_model @ (self._scores[:, arm] - reward) ** 2)
        self.bank.update(x, arm, reward, torch.ones(self.bank.M))      # the current model keeps learning (plain SGD)
        self.t += 1
        if self._detect(reward):                                       # alarms during a probe are ignored,
            self._silence()                                            # but all detectors go quiet
        p = self.probe
        p["n"] += 1
        p["hits"] += reward
        if p["n"] < self.n_probe:
            return
        entry, hit_rate = p["queue"].pop(0), p["hits"] / p["n"]
        if hit_rate >= 1 / self.K + self.accept * (entry["acc"] - 1 / self.K):   # this stored model works in the new regime
            self._load(entry["state"])
            self.acc = entry["acc"]
            entry["used"], self.current, self.probe = self.t, entry, None
            self.decisions.append((self.t, 1, entry["born"]))
        elif p["queue"]:
            p["n"], p["hits"] = 0, 0.0                                 # next candidate
        else:
            self.probe = None                                          # nothing matches: SPAWN
            if self.fresh:
                self._load(self.init_state)                            # ... a fresh model (else keep the adapting one)
            self.decisions.append((self.t, 0, -1))

    # -- change handling
    def _on_alarm(self):
        if self.on_alarm == "reset":
            self._load(self.init_state)
            return
        if self.current is not None:                                   # recalled model: update its entry in place
            entry = self.current
            entry["state"], entry["used"], entry["acc"] = self._state(), self.t, self.acc
        else:
            entry = self.lib.add(self._state(), self.t)
            if entry is not None:
                entry["acc"] = self.acc
        self.current = None                                            # the model now adapts to a new regime
        queue = sorted((e for e in self.lib.entries if e is not entry), key=lambda e: -e["used"])
        if queue:
            self.probe = {"queue": queue, "n": 0, "hits": 0.0}
        else:
            self.decisions.append((self.t, 0, -1))                     # nothing stored to try: SPAWN
            if self.fresh:
                self._load(self.init_state)

    def memory_bytes(self):
        return self.lib.nbytes()


# ---------------------------------------------------------------- factory (names used by run.py)
EXT_DEFAULT = ["nb2_cpm", "nb2_reset", "nb2_oracle_reset", "nb2_oracle_cpm"]
_BASES = {"nb2_cpm": dict(), "nb2_cpm_opp": dict(signal="opponent"), "nb2_cpm_both": dict(signal="both"),
          "nb2_cpm_rm": dict(signal="model"), "nb2_cpm_nn": dict(signal="neural"),
          "nb2_cpm_rmnn": dict(signal="model+neural"),
          "nb2_reset": dict(on_alarm="reset"),
          "nb2_oracle_reset": dict(on_alarm="reset", oracle=True), "nb2_oracle_cpm": dict(oracle=True)}
_OPTS = {"F": ("fresh", lambda v: bool(int(v))), "S": ("library_size", int), "w": ("n_probe", int), "m": ("accept", float)}


def _parse(name):
    toks = name.split("_")
    opts = {}
    while len(toks) > 2 and re.fullmatch(r"[FSwm]\d+(\.\d+)?", toks[-1]):
        key, typ = _OPTS[toks[-1][0]]
        opts[key] = typ(toks.pop()[1:])
    base = "_".join(toks)
    return (base, opts) if base in _BASES else (None, None)


def is_extension(name):
    return _parse(name)[0] is not None


def make_extension(name, dim, n_arms, seed, change_points=None):
    """name = base[_S<library size>][_w<probe rounds>][_m<accept fraction>], e.g. nb2_cpm_S4_w200; _F1 = fresh spawn."""
    base, opts = _parse(name)
    kw = dict(_BASES[base], **opts)
    if kw.pop("oracle", False):
        kw["oracle"] = change_points or []
    return NeuralBanditCPM(dim, n_arms, seed=seed, **kw)

if __name__ == "__main__":
    # Self-test on simulated loss streams shaped like our runs (binary 1 - reward):
    #  (1) stationary: no alarms;  (2) abrupt drift every 250k steps followed by a slow recovery.
    import numpy as np

    rng = np.random.default_rng(0)
    T = 2_250_000
    p = np.full(T, 0.22)
    loss = (rng.random(T) < p).astype(float).tolist()
    det = CusumDetector()
    alarms = [t for t, l in enumerate(loss) if det.update(l)]
    print(f"stationary, T={T:,}: false alarms = {len(alarms)}")

    p = np.full(T, 0.22)
    cps = list(range(250_000, T, 250_000))
    for c in cps:                                         # loss jumps to 0.92, then decays with tau = 40k
        s = np.arange(T - c)
        p[c:] = np.maximum(p[c:], 0.22 + 0.70 * np.exp(-s / 40_000))
    loss = (rng.random(T) < p).astype(float).tolist()
    det = CusumDetector()
    alarms = [t for t, l in enumerate(loss) if det.update(l)]
    delays = [next((a - c for a in alarms if c <= a < c + 5000), None) for c in cps]
    extra = [a for a in alarms if not any(c <= a < c + 5000 for c in cps)]
    print(f"drift, changes at {cps}")
    print(f"  alarms = {len(alarms)}, delay per change = {delays}, alarms outside detection windows = {len(extra)}")