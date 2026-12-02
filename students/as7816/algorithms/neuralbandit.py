"""NeuralBandit1/2/3 [allesiardo2014]."""

from array import array

import numpy as np
from scipy.special import expit

from algorithms.base import Bandit
from exploration.egreedy import egreedy
from exploration.exp3 import EXP3
from models.mlp import MLPStack
from nonstationary.controller import CONTROLLERS
from nonstationary.drift import make_detector, worse_by_2se
from nonstationary.forgetting import fade_toward_init
from nonstationary.window import Notebook


class NeuralBandit1(Bandit):
    """NeuralBandit1 [allesiardo2014, §3, Alg. 1, pp. 3-4].

    One network per action (d -> hidden -> 1, sigmoid, no biases) estimates P(reward = 1 | x).
    Play epsilon-greedy over the network outputs with gamma. Update as Eq. 1 is printed
    [allesiardo2014, Eq. 1 + Theorem 1, p. 4]: indicator 1[k_hat = k], so only the greedy action's
    network is updated, and only when it was played (its reward is only known then), with one
    gradient step of size lam weighted by 1 / P(k_hat) ~ 1.004 (plan D2-D6, D4 revised Nov 15).
    Reading Alg. 1's unmarked k_t as the played action instead makes explored updates x1,400 and
    kills the sigmoid networks (paper/RESEARCH_LOG.md, section 7).
    """

    def __init__(self, n_actions, d=94, hidden=25, lam=0.1, gamma=0.005, seed=0):
        super().__init__(n_actions, seed)
        self.d = d
        self.hidden = hidden
        self.lam = lam
        self.gamma = gamma
        self.reset()

    def _init_state(self):
        self.net = MLPStack(1, self.n_actions, self.d, self.hidden, [self.lam], self.rng)

    def select(self, context, candidates=None, avail=None):
        self._h, self._o = self.net.forward(context)  # cached for update (same context)
        a, self._greedy, self.last_probs = egreedy(self._o[0], self.gamma, self.rng, avail)
        return a

    def update(self, context, action, reward, candidates=None):
        if action == self._greedy:  # Eq. 1: 1[k_hat = k]
            self.net.update(context, self._h, self._o, action, reward, 1.0 / self._p_greedy(action))

    def _p_greedy(self, action):
        """P(k_hat) for Eq. 1's 1/P weight (NeuralBandit1Ctrl holds it at the base gamma while exploration is raised, 6e E12)."""
        return self.last_probs[action]


class NeuralBandit1SW(NeuralBandit1):
    """NeuralBandit1 + sliding window: reset + retrain on the last W steps (plan phase-6b, Q1-Q3; [gama2014, §3.1.1,
    §3.3.2] blind periodic retraining).

    Every Eq. 1 update NB1 makes is also logged (x, action, reward, weight 1/P). At the end of update, when
    (t - offset) % R == 0 and t > W (R = W // 5), the log is trimmed to the last W steps, a fresh network is drawn (paper init,
    from self.rng) and trained by one in-order pass of the logged updates with NB1's own step. In between, NB1 learns
    online as usual. Not literally "an NB1 that started W steps ago": the logged rows are gated by the old network's
    greedy action (plan R5). W may be changed and retrain() called from outside (6c/6d controllers).
    """

    def __init__(self, n_actions, W=50_000, offset=0, **kw):
        self.W, self.offset = W, offset  # offset shifts the reset schedule (timing-sensitivity check, RESEARCH_LOG §6)
        super().__init__(n_actions, **kw)

    def _init_state(self):
        super()._init_state()
        self.t = 0
        self.notebook = Notebook(self.d)
        self.retrain_steps = []

    def update(self, context, action, reward, candidates=None):
        super().update(context, action, reward)
        self.t += 1
        if action == self._greedy:  # log exactly the updates NB1 made (Eq. 1 gate)
            self.notebook.add(self.t, context, action, reward, 1.0 / self.last_probs[action])
        if (self.t - self.offset) % max(self.W // 5, 1) == 0 and self.t > self.W:  # max: a bad W reaches retrain's check
            self.retrain()

    def retrain(self):
        """Forget everything older than W steps: fresh network, one in-order pass over the logged updates."""
        if self.W < 5:
            raise ValueError(f"window W = {self.W} < 5 steps")
        self.notebook.trim(self.t, self.W)
        self.net = MLPStack(1, self.n_actions, self.d, self.hidden, [self.lam], self.rng)
        for x, a, r, w in self.notebook:
            h, o = self.net.forward(x)
            self.net.update(x, h, o, a, r, w)
        self.retrain_steps.append(self.t)

    def diagnostics(self):
        return {"retrain_steps": np.array(self.retrain_steps, dtype=np.int64)}


class NeuralBandit1Fade(NeuralBandit1):
    """NeuralBandit1 + gradual forgetting (plan phase-6b2, Q2/Q3/Q10/Q11): after NB1's own Eq. 1 update, at every step,
    every arm's network (both layers) is pulled toward its own initial draw, theta <- theta - rho (theta - theta_0)
    [kumar2024, L2 Init, §3; App. A.3, up to an O(alpha rho) term]. rho = 0 is NB1 exactly; rho may be changed during a
    run (6c/6d). Traces per 1,000 steps (Q9/R7/R13): mean |W1| and |w2| at the block's end, and the share of played
    actions whose estimate is within 0.02 of that arm's own starting estimate for the same context.
    """

    def __init__(self, n_actions, rho=1e-5, **kw):
        self.rho = rho
        super().__init__(n_actions, **kw)

    def _init_state(self):
        super()._init_state()
        self.W1_0, self.w2_0 = self.net.W1.copy(), self.net.w2.copy()  # exact copy, no rng draw
        self.t, self._near, self._trace = 0, 0, []

    def update(self, context, action, reward, candidates=None):
        super().update(context, action, reward)
        idx = np.flatnonzero(context)  # the played arm's starting estimate for this context (trace only)
        o0 = expit(expit(context[idx] @ self.W1_0[0, action, idx]) @ self.w2_0[0, action])
        self._near += abs(self._o[0, action] - o0) <= 0.02
        fade_toward_init(self.net, self.W1_0, self.w2_0, self.rho)
        self.t += 1
        if self.t % 1000 == 0:
            self._trace.append((np.abs(self.net.W1).mean(), np.abs(self.net.w2).mean(), self._near / 1000))
            self._near = 0

    def diagnostics(self):
        W1, w2, near = (np.array(c) for c in zip(*self._trace)) if self._trace else (np.zeros(0),) * 3
        return {"mean_abs_W1": W1, "mean_abs_w2": w2, "near_start_rate": near}


class NeuralBandit1Ctrl(NeuralBandit1Fade):
    """NB1 + slow fade + Page-Hinkley alarm + controller (plan phase-6c §2/§5; phase-6d §2/§4).

    PH watches NB1's surprise, reward minus the played arm's pre-update estimate, on every step (Q2). On an alarm (a "look"),
    CONTROLLERS[controller](self) returns a decision dict or None (no change):
      {"rho", "length"}  boost: replaces the base fade rate for `length` steps (rho in [0, 1), length >= 1, else no change);
      {"recheck": n}     (6d) first look only: change nothing, pause PH, and look again (look 2) after n steps;
      anything else      no change. Every other field (e.g. label, action, reason, summary) is logged as given.
    During a boost or a recheck wait PH is not fed and alarms are ignored. At a boost's end the base rate returns and PH restarts
    (Q5); after a final no-change on look 2 PH restarts too; after a no-change on look 1 river restarts PH by itself.
    schedule_every > 0 (6d "-detector"): no PH; a look every schedule_every steps from a per-seed random first look in
    [recent, recent + schedule_every), drawn from its own generator (seed, 6) so NB1's own random stream (self.rng) is untouched
    and the LLM controller and -detector share NB1's exploration draws; looks falling in a boost
    or a recheck wait are skipped and counted. Every step's (arm, reward, estimate) is kept for summary() (the LLM's input).
    6e: a decision may also carry {"gamma", "gamma_length"}: NB1's exploration rate is raised for that many steps through the
    same boost path (rho kept unless the decision sets it), so the alarm is paused and PH restarts after; _calm() restores gamma.
    While gamma is raised, Eq. 1's 1/P weight is held at its base-gamma value (E12). The summary adds `explored_share` (played
    arm != greedy) to summary() (E10); it is on for the 6e menus ("explore", "noforget").
    6g (plan phase-6g-category-check.md R10, R11): first_wait > 0 = an alarm starts a wait of that many steps (own countdown
    wait_at, PH not fed), then look 1; the alarm's own step is logged as alarm_at (= step when first_wait is 0). The check
    action is a recheck with gamma raised for its wait (6e's path); `explored_share` is on for the "check" menu too.
    theta_0 never changes. The controller is named by a string and the boost is a param, so both are in the saved-run key.
    save_surprise (Forest plan): diagnostics also hold the per-step surprise, for the alarm calibration and the spike check.
    warmup (Forest plan, user Nov 22): PH is not fed during the first `warmup` steps (0 = as before: MIND unchanged).
    """

    def __init__(self, n_actions, rho=1e-5, threshold=50.0, controller="rule", boost_rho=1 / 20_000, boost_length=20_000,
                 schedule_every=0, llm=None, recent=3_000, before=20_000, min_plays=30, recheck_after=3_000,
                 explore_gamma=0.2, gamma=0.005, save_surprise=False, warmup=0, first_wait=0, **kw):
        self.base_rho, self.threshold, self.controller = rho, threshold, controller
        self.save_surprise, self.warmup, self.first_wait = save_surprise, warmup, first_wait
        self.boost_rho, self.boost_length = boost_rho, boost_length
        # 6d windows (D7) and recheck wait (D6); set in configs/phase6d_*.yaml
        self.RECENT, self.BEFORE, self.MIN_PLAYS, self.RECHECK_AFTER = recent, before, min_plays, recheck_after
        self.explore = bool(llm) and llm.get("menu", "base") in ("explore", "noforget", "check")  # 6e/6g menus: explored_share in the summary (E10)
        self.explore_gamma, self.base_gamma = explore_gamma, gamma  # 6e E3
        self.schedule_every, self.llm = schedule_every, llm  # llm: {model, effort, prompt, cache} for the "llm" controller
        super().__init__(n_actions, rho=rho, gamma=gamma, **kw)

    def _init_state(self):
        super()._init_state()
        self.alarms = []  # one dict per look: {"step", "look", **decision}
        self._arm, self._rew, self._est, self._exp = array("b"), array("b"), array("f"), array("b")
        self.look, self.recheck_at, self.prev, self.skipped = 1, 0, None, 0
        self.wait_at, self.alarm_at = 0, 0  # 6g: first-look wait countdown; step the current alarm fired
        every = self.schedule_every
        # first look at a per-seed random step in [recent, recent + every): never on a near-empty window
        self.next_look = self.RECENT + int(np.random.default_rng([self.seed, 6]).integers(every)) if every else 0
        self._calm()

    def _calm(self):
        """Base fade rate, no boost, a fresh PH."""
        self.rho, self.gamma, self.boost_end, self.ph = self.base_rho, self.base_gamma, 0, make_detector(self.threshold)

    def update(self, context, action, reward, candidates=None):
        est = float(self._o[0, action])  # cached by select: the estimate before this update
        self._arm.append(action), self._rew.append(int(reward)), self._est.append(est), self._exp.append(action != self._greedy)
        super().update(context, action, reward)  # NB1 step, then the fade at the current rho; t += 1
        busy = self.boost_end or self.recheck_at or self.wait_at  # read before _calm(): the boost's last step is not fed to PH (as 6c)
        if self.boost_end and self.t >= self.boost_end:
            self._calm()
        if self.recheck_at and self.t >= self.recheck_at:
            self.recheck_at = 0
            return self._decide(2)
        if self.wait_at and self.t >= self.wait_at:  # 6g: the first look comes first_wait steps after the alarm
            self.wait_at = 0
            return self._decide(1)
        if self.schedule_every:
            if self.t >= self.next_look:
                self.next_look += self.schedule_every
                if busy:
                    self.skipped += 1
                else:
                    self.alarm_at = self.t
                    self._decide(1)
        elif not busy and self.t > self.warmup:  # Forest: PH ignores NB1's start-up learning (warmup steps)
            self.ph.update(reward - est)
            if self.ph.drift_detected:
                self.alarm_at = self.t
                if self.first_wait:
                    self.wait_at = self.t + self.first_wait
                else:
                    self._decide(1)

    def _p_greedy(self, action):
        if self.gamma == self.base_gamma:
            return self.last_probs[action]
        k = np.count_nonzero(self.last_probs)  # available arms this step
        return self.base_gamma / k + (1 - self.base_gamma)  # E12: as if gamma were at its base value (egreedy's order)

    def _decide(self, look):
        self.look = look
        d = CONTROLLERS[self.controller](self) or {}
        entry = {"step": self.t, "look": look, "alarm_at": self.alarm_at,
                 **{k: v for k, v in d.items() if k not in ("rho", "length", "recheck", "gamma", "gamma_length")}}
        rc = "recheck" in d
        rechecking = rc and look == 1  # a recheck on look 2 is invalid = no change
        if rechecking:
            self.recheck_at = self.t + int(d["recheck"])
        elif 0 <= d.get("rho", -1) < 1 and int(d.get("length", 0)) >= 1:
            self.rho, self.boost_end = d["rho"], self.t + int(d["length"])
            entry.update(rho=d["rho"], length=int(d["length"]))
        if not (rc and look == 2) and 0 <= d.get("gamma", -1) <= 1 and int(d.get("gamma_length", 0)) >= 1:
            self.gamma, self.boost_end = d["gamma"], max(self.boost_end, self.t + int(d["gamma_length"]))  # 6e: boost path
            entry.update(gamma=d["gamma"])
        if not rechecking:
            if look == 2 and not self.boost_end:
                self.ph = make_detector(self.threshold)  # final no-change after a recheck: PH restarts
            applied = "rho" in entry or "gamma" in entry
            action = d.get("action", "boost") if applied else "no_change"  # as applied
            if "gamma" in entry and d.get("explore_more"):
                action += " + explore_more"
            bef = np.frombuffer(self._rew, np.int8)[self.windows()[1]]
            self.prev = {"step": self.t, "action": action, "before": bef.mean() if len(bef) else np.nan}
        self.alarms.append(entry)

    def windows(self):
        """(recent, before) slices of the per-step arrays: the last 3k steps and the 20k before them (shorter early on)."""
        t = len(self._rew)
        r0 = max(0, t - self.RECENT)
        return slice(r0, t), slice(max(0, r0 - self.BEFORE), r0)

    def surprises(self, start=0):
        return np.frombuffer(self._rew, np.int8)[start:] - np.frombuffer(self._est, np.float32)[start:].astype(float)

    def summary(self):
        """The LLM's JSON input (plan phase-6d §6). No step number, no category names; arms are arm_0 .. arm_{K-1}."""
        t, (rec, bef) = self.t, self.windows()
        s0 = bef.start  # only the last RECENT + BEFORE steps are needed (plus the history mean below)
        rec, bef = slice(rec.start - s0, rec.stop - s0), slice(0, bef.stop - s0)
        arm = np.frombuffer(self._arm, np.int8)[s0:]
        rew = np.frombuffer(self._rew, np.int8)[s0:].astype(float)
        est = np.frombuffer(self._est, np.float32)[s0:].astype(float)
        sur = rew - est

        def r3(x):
            return round(float(x), 3) if np.isfinite(x) else None

        def both(v, on=None):  # {"recent", "before"} means of v, optionally only on the steps where `on` is True
            out = {}
            for k, sl in (("recent", rec), ("before", bef)):
                x = v[sl] if on is None else v[sl][on[sl]]
                out[k] = r3(x.mean()) if len(x) else None
            return out

        n_r, n_b = np.bincount(arm[rec], minlength=self.n_actions), np.bincount(arm[bef], minlength=self.n_actions)
        rows, worse = [], 0
        for k in np.flatnonzero(n_r >= self.MIN_PLAYS):
            on = arm == k
            worse += worse_by_2se(sur[rec][on[rec]], sur[bef][on[bef]])
            rows.append({"arm": f"arm_{k}",
                         "play_share": {"recent": r3(n_r[k] / n_r.sum()), "before": r3(n_b[k] / n_b.sum()) if n_b.sum() else None},
                         "click_rate": both(rew, on), "estimate": both(est, on)})
        history = None
        if self.prev:  # same keys in alarm and schedule mode; the prompt calls it the previous alarm / check
            rew_all = np.frombuffer(self._rew, np.int8)
            history = {"steps_since_previous": t - self.prev["step"], "last_action": self.prev["action"],
                       "click_rate_change_since_previous": r3(rew_all[self.prev["step"]:].mean() - self.prev["before"])
                       if t > self.prev["step"] else None}
        out = {"look": self.look, "click_rate": both(rew), "mean_surprise": both(sur),
               "arms_played_enough": len(rows), "arms_worse": int(worse), "arms": rows, "history": history}
        if self.explore:  # 6e E10: share of random exploration plays (played arm != greedy)
            out["explored_share"] = both(np.frombuffer(self._exp, np.int8)[s0:].astype(float))
        return out

    def diagnostics(self):
        get = lambda k, fill, dt: np.array([a.get(k, fill) for a in self.alarms], dtype=dt)  # noqa: E731
        return {**super().diagnostics(), "alarm_steps": get("step", 0, np.int64), "alarm_at": get("alarm_at", 0, np.int64),
                "alarm_rho": get("rho", np.nan, np.float64),  # NaN = no change
                "alarm_length": get("length", 0, np.int64),
                "alarm_look": get("look", 1, np.int64), "alarm_action": get("action", "", str),
                "alarm_label": get("label", "", str), "alarm_reason": get("reason", "", str),
                "alarm_summary": get("summary", "", str), "alarm_gamma": get("gamma", np.nan, np.float64),
                "skipped_looks": np.int64(self.skipped),
                **({"surprise": self.surprises().astype(np.float32)} if self.save_surprise else {})}


class _Committee(Bandit):
    """Shared part of NB2/NB3: the 15 NB1 models of the grid C x lam [allesiardo2014, §4-5, pp. 4-5].

    Stored as one MLPStack per C holding len(lam) models; model index m = c_index * len(lam) + lam_index.
    Every model is trained in parallel (plan D5): on a greedy step (played action == committee k_hat)
    network k of every model gets one step weighted by 1 / P(k_hat) (Eq. 1 as printed, plan D1/D2).
    """

    def __init__(self, n_actions, d=94, hidden=(1, 5, 25, 50, 100), lam=(0.01, 0.1, 1),
                 gamma=0.005, gamma_model=0.1, seed=0):
        super().__init__(n_actions, seed)
        self.d, self.hidden, self.lam = d, list(hidden), list(lam)
        self.gamma, self.gamma_model = gamma, gamma_model
        self.M = len(self.hidden) * len(self.lam)
        self.reset()

    def _init_state(self):
        self.stacks = [MLPStack(len(self.lam), self.n_actions, self.d, C, self.lam, self.rng)
                       for C in self.hidden]

    def _forward(self, x):
        """All models' outputs O (M, K); each stack's (h, o) is cached for the update."""
        self._ho = [s.forward(x) for s in self.stacks]
        return np.concatenate([o for _, o in self._ho])

    def _update_models(self, x, a, r):
        """Eq. 1, 1[k_hat = k]: update network a of every model only if a was the greedy action."""
        if a == self._greedy:
            for s, (h, o) in zip(self.stacks, self._ho):
                s.update(x, h, o, a, r, 1.0 / self._P[a])


class NeuralBandit2(_Committee):
    """NeuralBandit2 [allesiardo2014, Alg. 2, p. 6]: one EXP3 (Eq. 2-3) picks the model that plays.

    The chosen model m_t plays epsilon-greedy with gamma (plan D6). Its k_hat and P gate and weight the
    update of network a of every model (plan D1 revised, D5); EXP3 is rewarded with y at m_t.
    last_probs is the true action probability sum_m P_model(m) P_m(k) (for logging only).
    """

    def _init_state(self):
        super()._init_state()
        self.exp3 = EXP3(self.M, self.gamma_model, self.rng)

    def select(self, context, candidates=None, avail=None):
        O = self._forward(context)
        self._m = self.exp3.draw()
        a, self._greedy, self._P = egreedy(O[self._m], self.gamma, self.rng, avail)
        if avail is not None:  # plan Q11: only available arms can be greedy or explored
            O = np.where(avail, O, -np.inf)
        greedy = O.argmax(1)
        greedy[self._m] = self._greedy
        K = self.n_actions
        explore = self.gamma / K if avail is None else self.gamma / avail.sum() * avail
        self.last_probs = explore + (1 - self.gamma) * np.bincount(
            greedy, weights=self.exp3.probs(), minlength=K)
        return a

    def update(self, context, action, reward, candidates=None):
        self._update_models(context, action, reward)
        self.exp3.update(self._m, reward)

    def diagnostics(self):
        """EXP3's final model probabilities, shape (M,)."""
        return {"model_probs": self.exp3.probs()}


class NeuralBandit3(_Committee):
    """NeuralBandit3 [allesiardo2014, Alg. 3, p. 6]: one EXP3 per action picks that action's model.

    Score s_k = N^{m_k, k}(x) with m_k ~ EXP3_k; play epsilon-greedy on s with gamma. Alg. 3's k_hat and
    P gate and weight the update of network a of every model (plan D2). Only the played action's EXP3
    receives y (plan D3): the other actions' rewards are never observed.
    """

    def _init_state(self):
        super()._init_state()
        self.exp3s = [EXP3(self.M, self.gamma_model, self.rng) for _ in range(self.n_actions)]

    def select(self, context, candidates=None, avail=None):
        O = self._forward(context)
        self._ms = [e.draw() for e in self.exp3s]  # all K EXP3s draw (same rng use as without avail)
        a, self._greedy, self._P = egreedy(O[self._ms, np.arange(self.n_actions)], self.gamma, self.rng,
                                           avail)
        self.last_probs = self._P
        return a

    def update(self, context, action, reward, candidates=None):
        self._update_models(context, action, reward)
        self.exp3s[action].update(self._ms[action], reward)

    def diagnostics(self):
        """Each action's EXP3 final model probabilities, shape (K, M)."""
        return {"model_probs": np.array([e.probs() for e in self.exp3s])}
