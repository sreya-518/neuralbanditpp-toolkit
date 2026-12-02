"""
envs.py
Simulated repeated game against an opponent whose strategy changes over time (regime-switching opponent).

Round t:
  context  = one-hot of the opponent's PREVIOUS action                      (what the agent sees)
  arm      = the agent's action k
  reward   = 1 with probability payoff[k, opponent's action at t], else 0   (bandit feedback: only for the played arm)
  after the round the opponent's action is revealed (the detector may monitor it).

Opponent regimes. Regime r (a "shift" s_r) is a Markov strategy: after playing j the opponent plays (j + s_r) % K with
probability `follow`, otherwise one of the other actions uniformly. The payoff matrix rewards "beating" the opponent's
action (arm (j + 1) % K beats j). So the best arm in context c under regime r is (c + s_r + 1) % K: a different map
from context to arm in every regime, like the label rotation in the Forest Cover drift.

Schedule: dwell="fixed" cycles through `regimes` every `drift_every` steps (recurring, like --shifts);
          dwell="random" holds each regime for a random time in [0.5, 1.5] x drift_every and then jumps to a random
          OTHER regime (regimes still recur, but irregularly).

Everything is pre-drawn from the seed, so a step is a pure function of (t, arm): runs are reproducible.
The opponent is oblivious (it does not react to the agent); an adaptive opponent is a possible extension.

Self-test:  python envs.py
"""
import numpy as np
import torch


class GameStream:
    def __init__(self, T, K=4, drift_every=250_000, regimes=(0, 1, 2), dwell="fixed",
                 follow=0.7, win=0.9, lose=0.1, seed=0):
        assert dwell in ("fixed", "random")
        self.T, self.K, self.n_arms, self.dim = T, K, K, K
        self.drift_every, self.dwell = drift_every, dwell
        self.shifts = [1 + (r % (K - 1)) for r in range(max(regimes) + 1)]       # regime r -> shift 1, 2, 3, 1, ...
        self.follow = follow
        g = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)

        # payoff[k, j]: arm k against opponent action j (arm (j+1)%K beats j)
        self.payoff = np.full((K, K), lose, dtype=np.float64)
        for j in range(K):
            self.payoff[(j + 1) % K, j] = win

        # regime id at every step
        self.regime_at = np.zeros(T, dtype=np.int8)
        regimes = list(regimes)
        if dwell == "fixed":
            for k in range(0, T // drift_every + 1):
                self.regime_at[k * drift_every:(k + 1) * drift_every] = regimes[k % len(regimes)]
        else:
            t, cur = 0, regimes[0]
            while t < T:
                n = int(rng.integers(drift_every // 2, drift_every * 3 // 2 + 1))
                self.regime_at[t:t + n] = cur
                t += n
                cur = int(rng.choice([r for r in regimes if r != cur]))

        # opponent actions (a Markov chain whose transition matrix follows the regime) and reward uniforms
        u_follow, u_other, self.u_reward = (torch.rand(T, generator=g).numpy() for _ in range(3))
        opp = np.zeros(T, dtype=np.int64)
        prev = int(torch.randint(0, K, (1,), generator=g))
        self.first_prev = prev
        for t in range(T):
            f = (prev + self.shifts[self.regime_at[t]]) % K
            if u_follow[t] < follow:
                prev = f
            else:
                prev = (f + 1 + int(u_other[t] * (K - 1))) % K          # one of the K-1 other actions, uniformly
            opp[t] = prev
        self.opp = opp

    # ---- what the agent sees / gets
    def prev_action(self, t):
        return self.opp[t - 1] if t > 0 else self.first_prev

    def context(self, t):
        x = torch.zeros(self.K)
        x[self.prev_action(t)] = 1.0
        return x

    def reward(self, t, arm):
        return 1.0 if self.u_reward[t] < self.payoff[arm, self.opp[t]] else 0.0

    def opponent_action(self, t):
        """The opponent's action in round t (revealed after the round)."""
        return int(self.opp[t])

    # ---- ground truth (for regret and analysis only; agents never see these)
    def regime(self, t):
        return int(self.regime_at[t])

    def transition_row(self, t):
        """P(opponent action at t | its previous action) in the regime at t: vector [K]."""
        p = np.full(self.K, (1 - self.follow) / (self.K - 1))
        p[(self.prev_action(t) + self.shifts[self.regime_at[t]]) % self.K] = self.follow
        return p

    def expected_payoff(self, t, arm):
        return float(self.transition_row(t) @ self.payoff[arm])

    def best_arm(self, t):
        return (self.prev_action(t) + self.shifts[self.regime_at[t]] + 1) % self.K

    def best_value(self, t):
        return self.expected_payoff(t, self.best_arm(t))

    def regret(self, t, arm):
        """Pseudo-regret of playing `arm` in round t: expected payoff of the best arm minus that of `arm`."""
        return self.best_value(t) - self.expected_payoff(t, arm)

    def change_points(self, T=None):
        """Steps at which the regime changes."""
        T = T or self.T
        r = self.regime_at[:T]
        return [int(t) for t in np.nonzero(r[1:] != r[:-1])[0] + 1]


if __name__ == "__main__":
    T = 60_000
    g = GameStream(T, drift_every=10_000, seed=0)
    print("regimes at 0, 10k, ..., 50k:", [g.regime(t) for t in range(0, T, 10_000)], "| change points:", g.change_points())
    print("best arm per (previous opponent action) in each regime:")
    for r, s in enumerate(g.shifts):
        print(f"  regime {r} (shift {s}):", [(c + s + 1) % g.K for c in range(g.K)])

    # the opponent follows its Markov strategy and the best arm earns best_value on average
    hit, n = 0, 0
    pay = []
    for t in range(1, 10_000):                                    # regime 0
        hit += g.opp[t] == (g.opp[t - 1] + g.shifts[0]) % g.K
        n += 1
        pay.append(g.reward(t, g.best_arm(t)))
    print(f"regime 0: opponent follows its shift {hit / n:.3f} (target {g.follow}); best arm earns {np.mean(pay):.3f} "
          f"(expected {g.best_value(5):.3f}); a random arm earns {np.mean([g.reward(t, t % g.K) for t in range(1, 10_000)]):.3f}")
    assert abs(hit / n - g.follow) < 0.02 and abs(np.mean(pay) - g.best_value(5)) < 0.02
    assert g.regret(5, g.best_arm(5)) == 0 and g.regret(5, (g.best_arm(5) + 1) % g.K) > 0.3

    gr = GameStream(500_000, drift_every=100_000, dwell="random", regimes=(0, 1, 2), seed=1)
    print("random dwell: change points", gr.change_points(), "regimes", [gr.regime(t) for t in [0] + gr.change_points()])
    print("OK")