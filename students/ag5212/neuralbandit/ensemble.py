"""EnsembleBandit: NeuralBandit++ and the ensemble ablations (paper, Sections 4 and 6).

Plays from an ensemble of NeuralBandit1 networks, either by averaging the members
(mode='ucb', beta=0: NeuralBandit++), averaging plus a spread bonus (mode='ucb',
beta>0) or ensemble Thompson sampling (mode='ts': act on one random member).
Plugs into bandit.run() via choose(x) / update(x, action, reward).
Uses CommitteeScorer, summarize and train_cached from committee.py.

Update rules:
  A: train only when played = predicted (argmax of the committee mean),
     step = lr * min(1/P, cap). Under ensemble TS, P is the vote fraction and
     can be far below 1, so rule A is capped too.
  C: train on every play, step = lr * min(1/P, cap).
  E: train on every play, step = lr. This is the standard-weight Rule C;
     it is the rule used by NeuralBandit++.

loss='ce' trains every member with cross-entropy instead of squared error.
"""
import numpy as np
from .committee import CommitteeScorer, summarize, train_cached
from .bandit import NeuralBandit1

HIDDEN = [1, 5, 25, 50, 100]
LRS = [0.01, 0.1, 1]


def make_committee(seed, hidden=HIDDEN, lrs=LRS, n_actions=7, n_features=94):
    """NB2's 15 heterogeneous NB1 members (hidden x lr), index = 3 * hidden position + lr position.

    Used for the "NB2 committee as an ensemble" ablation (Section 6). Each member's
    own gamma is 0 and unused (the ensemble does its own exploration). The members
    are seeded here, not as in NeuralBandit2, so their starting weights differ from NB2's.
    """
    members = []
    for i, C in enumerate(hidden):
        for j, lr in enumerate(lrs):
            members.append(NeuralBandit1(n_actions, n_features, C, lr, gamma=0.0,
                                         seed=seed * 100 + 3 * i + j))
    return members


def make_bootstrap(seed, n_members=10, hidden=100, lr=1.0, n_actions=7, n_features=94):
    """n copies of one architecture (default 100 hidden units, lr 1), different initial weights.

    This is NeuralBandit++'s ensemble. With boot_p=1.0 in EnsembleBandit every member
    trains on every step; boot_p=0.8 gives the bootstrapped ablation (each member trains
    on a step with probability 0.8), as in the BootstrappedNN baseline of Zhou et al.
    """
    return [NeuralBandit1(n_actions, n_features, hidden, lr, gamma=0.0,
                          seed=seed * 100 + 50 + i)
            for i in range(n_members)]


class EnsembleBandit:
    def __init__(self, members, mode="ts", beta=1.0, rule="A", cap=10.0,
                 gamma=0.0, seed=0, boot_p=1.0, loss="mse"):
        """boot_p: probability that each member trains on a given training step.
        1.0 = every member trains (heterogeneous committee, as in NB2's shared training).
        0.8 = bootstrapped ensemble (each member sees a different random ~80% of the data)."""
        assert mode in ("ts", "ucb") and rule in ("A", "C", "E")
        self.members = members              # NB1 models, already built by the caller
        self.scorer = CommitteeScorer(members)
        self.M, self.K = self.scorer.M, self.scorer.K
        self.mode, self.beta, self.rule, self.cap, self.gamma = mode, beta, rule, cap, gamma
        # Separate random streams: one for picking a member (TS), one for gamma
        # exploration, so a 1-member committee with gamma = 0 reproduces NB1.
        self.rng_member = np.random.default_rng(seed)
        self.rng_explore = np.random.default_rng(seed + 1)
        self.rng_boot = np.random.default_rng(seed + 2)   # own stream, so boot_p=1 changes nothing
        self.boot_p = boot_p
        assert loss in ("mse", "ce")
        self.loss = loss
        self._cache = None
        # Logging
        self.n_steps = 0      # update() calls
        self.n_trained = 0    # steps on which the networks trained
        self.n_capped = 0     # trained steps where 1/P exceeded the cap

    def choose(self, x):
        x = x.astype(float)
        S, H = self.scorer.scores(x, return_hidden=True)
        mean, std, votes = summarize(S)
        predicted = int(np.argmax(mean))

        if self.mode == "ts":
            k = int(self.rng_member.integers(self.M))
            selected = int(np.argmax(S[k]))
            p_select = votes                # P(each class) under uniform member draws
        else:
            selected = int(np.argmax(mean + self.beta * std))
            p_select = np.zeros(self.K)
            p_select[selected] = 1.0        # UCB is deterministic

        # gamma exploration: with probability gamma, play a uniformly random class
        played = selected
        if self.rng_explore.random() < self.gamma:
            played = int(self.rng_explore.integers(self.K))

        p_played = (1 - self.gamma) * p_select[played] + self.gamma / self.K

        self._cache = (x, S, H, played, predicted, p_played)
        return played

    def update(self, x, action, reward):
        # Same signature as NeuralBandit1.update, so the harness can call it unchanged.
        # x and action are ignored: the cached values from choose() are used.
        _, S, H, a, predicted, p = self._cache
        x = self._cache[0]
        assert action == a, "update() called with a different action than choose() returned"
        self.n_steps += 1

        if self.rule == "A":
            if a != predicted:
                return
            mult = min(1.0 / p, self.cap)
        elif self.rule == "C":
            mult = min(1.0 / p, self.cap)
        else:  # "E"
            mult = 1.0

        self.n_trained += 1
        if self.rule != "E" and 1.0 / p > self.cap:
            self.n_capped += 1

        if self.boot_p < 1.0:
            mask = self.rng_boot.random(self.M) < self.boot_p
        else:
            mask = np.ones(self.M, dtype=bool)
        for k, m in enumerate(self.members):
            if mask[k]:
                train_cached(m, x, a, reward, H[k][a], S[k, a], step=m.lr * mult, loss=self.loss)

    def stats(self):
        """Fraction of steps that trained, and fraction of trained steps that hit the cap."""
        trained = self.n_trained / max(self.n_steps, 1)
        capped = self.n_capped / max(self.n_trained, 1)
        return trained, capped