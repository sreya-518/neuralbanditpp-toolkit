"""Online metrics for bandit runs.

The hot loop only calls `Metrics.record(reward)`, which writes one byte into a
preallocated array. Every `log_every` steps the runner may call `snapshot()` to
store time-dependent extras (e.g. EXP3 weights). All reward-derived columns are
computed vectorized at the end from the stored rewards.

Definitions (t = number of steps played so far, 1-based):
  cumulative_reward  sum of rewards over steps 1..t
  regret_oracle93    0.93 * t - cumulative_reward     (paper's offline oracle)
  regret_perfect     t - cumulative_reward
  rolling_acc        mean reward over the last `rolling_window` steps (fewer at start)
  acc_last100k       mean reward over the last 100k steps (fewer at start)

"Accuracy" is the classification rate of the *played* arm, i.e. the mean reward;
see docs/assumptions.md (M1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ORACLE_ACC = 0.93
ROLLING_WINDOW = 10_000
FINAL_WINDOW = 100_000


def _trailing_mean(cum: np.ndarray, steps: np.ndarray, window: int) -> np.ndarray:
    """Mean over the `window` steps ending at each 1-based `step`, from a 0-padded cumsum."""
    lo = np.maximum(steps - window, 0)
    return (cum[steps] - cum[lo]) / (steps - lo)


class Metrics:
    def __init__(
        self,
        horizon: int,
        log_every: int = 1000,
        rolling_window: int = ROLLING_WINDOW,
        final_window: int = FINAL_WINDOW,
    ):
        self.horizon = int(horizon)
        self.log_every = int(log_every)
        self.rolling_window = rolling_window
        self.final_window = final_window
        self.rewards = np.zeros(self.horizon, dtype=np.uint8)
        self.t = 0
        self._extras: dict[int, dict] = {}

    def record(self, reward: float) -> bool:
        """Store one reward. Returns True when a log point was just reached."""
        self.rewards[self.t] = reward
        self.t += 1
        return self.t % self.log_every == 0 or self.t == self.horizon

    def snapshot(self, extras: dict | None = None) -> None:
        """Attach extra scalar/array values to the current log step."""
        if not extras:
            return
        row = {}
        for k, v in extras.items():
            v = np.asarray(v)
            if v.ndim == 0:
                row[k] = v.item()
            else:
                for i, x in enumerate(v.ravel()):
                    row[f"{k}_{i}"] = float(x)
        self._extras[self.t] = row

    def cumulative(self) -> np.ndarray:
        """0-padded cumulative reward: cum[t] = reward over the first t steps."""
        cum = np.zeros(self.t + 1, dtype=np.int64)
        np.cumsum(self.rewards[: self.t], out=cum[1:])
        return cum

    def to_frame(self) -> pd.DataFrame:
        steps = np.arange(self.log_every, self.t + 1, self.log_every, dtype=np.int64)
        if self.t and (len(steps) == 0 or steps[-1] != self.t):
            steps = np.append(steps, self.t)
        cum = self.cumulative()
        df = pd.DataFrame(
            {
                "step": steps,
                "cumulative_reward": cum[steps],
                "regret_oracle93": ORACLE_ACC * steps - cum[steps],
                "regret_perfect": steps - cum[steps],
                "rolling_acc": _trailing_mean(cum, steps, self.rolling_window),
                "acc_last100k": _trailing_mean(cum, steps, self.final_window),
            }
        )
        if self._extras:
            ex = pd.DataFrame.from_dict(self._extras, orient="index")
            df = df.merge(ex, left_on="step", right_index=True, how="left")
        return df

    def summary(self) -> dict:
        cum = self.cumulative()
        t = self.t
        lo = max(t - self.final_window, 0)
        return {
            "steps": t,
            "cumulative_reward": int(cum[t]),
            "regret_oracle93": float(ORACLE_ACC * t - cum[t]),
            "regret_perfect": float(t - cum[t]),
            "final_accuracy": float((cum[t] - cum[lo]) / (t - lo)) if t else float("nan"),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(path, index=False)
        return path


def recovery_times(
    rewards: np.ndarray,
    drift_steps: list[int],
    window: int = ROLLING_WINDOW,
    tol: float = 0.02,
) -> list[float]:
    """Steps after each drift until rolling accuracy is back within `tol` of its pre-drift level.

    Pre-drift level: mean reward over the `window` steps just before the drift.
    A step s counts as recovered only once its trailing window lies entirely
    after the drift, so the smallest measurable recovery time is `window`.
    Returns NaN if accuracy does not recover before the next drift (or the end).
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    T = len(rewards)
    cum = np.concatenate([[0.0], np.cumsum(rewards)])
    out = []
    bounds = list(drift_steps) + [T]
    for d, nxt in zip(drift_steps, bounds[1:]):
        if d < window or d + window > T:
            out.append(float("nan"))
            continue
        pre = (cum[d] - cum[d - window]) / window
        ends = np.arange(d + window, min(nxt, T) + 1)  # trailing window = (end-window, end]
        acc = (cum[ends] - cum[ends - window]) / window
        hit = np.nonzero(acc >= pre - tol)[0]
        out.append(float(ends[hit[0]] - d) if len(hit) else float("nan"))
    return out
