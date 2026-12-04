"""Reward-based online metrics and cross-seed curve aggregation.

Oracle regret is T - cumulative_reward, the exact mistake count in this binary
classification environment. It differs from the paper's offline-classifier
reference. This module never substitutes 0.93*T or uses unobserved labels.
No plotting, file writing, or model training occurs here.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real
from statistics import fmean, stdev
from typing import Iterable, Sequence

from configs.stationary import CONFIG


@dataclass(frozen=True)
class MetricPoint:
    """One checkpoint, including the actual sizes of its accuracy windows.

    round is one-based and counts observed actions. interval_accuracy describes
    rewards since the previous checkpoint; tail_accuracy describes the latest
    min(round, configured tail_window) rewards, even across checkpoint boundaries.
    """

    round: int
    cumulative_reward: int
    cumulative_accuracy: float
    interval_accuracy: float
    interval_rounds: int
    tail_accuracy: float
    tail_window_actual: int
    oracle_regret: int
    regret_reference: str = "oracle"


class MetricsTracker:
    """Record one observed binary reward per round using bounded reward memory.

    Retain only the most recent tail_window rewards and interval checkpoints,
    rather than keeping every reward for a multi-million-round experiment.
    finalize() records a final partial interval and closes the tracker.
    """

    def __init__(self, *, config: dict | None = None) -> None:
        selected = CONFIG if config is None else config
        settings = deepcopy(selected["evaluation"])
        self.log_interval = settings["log_interval"]
        self.tail_window = settings["tail_window"]
        for name, value in (("log_interval", self.log_interval), ("tail_window", self.tail_window)):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if settings["regret_reference"] != "oracle":
            raise ValueError("Only exact oracle regret is currently supported")
        self.rounds = 0
        self.cumulative_reward = 0
        self._tail: deque[int] = deque(maxlen=int(self.tail_window))
        self._tail_reward = 0
        self._last_logged_round = 0
        self._last_logged_reward = 0
        self._points: list[MetricPoint] = []
        self._finalized = False

    @property
    def curve(self) -> list[dict]:
        """Return checkpoint dictionaries suitable for JSON, CSV, or replotting."""
        return [asdict(point) for point in self._points]

    def record(self, reward: float) -> MetricPoint | None:
        """Observe exactly one action's reward; emit a point at each log interval.

        Even rounds that do not emit checkpoints contribute to every metric.
        Invalid rewards and calls after finalization leave the state unchanged.
        """
        if self._finalized:
            raise RuntimeError("Cannot record rewards after finalize()")
        if not isinstance(reward, Real) or not math.isfinite(reward) or reward not in (0, 1):
            raise ValueError("Reward must be the observed binary value 0 or 1")
        value = int(reward)
        if len(self._tail) == self.tail_window:
            self._tail_reward -= self._tail[0]
        self._tail.append(value)
        self._tail_reward += value
        self.rounds += 1
        self.cumulative_reward += value
        if self.rounds % self.log_interval == 0:
            return self._checkpoint()
        return None

    def _checkpoint(self) -> MetricPoint:
        """Append a point for a nonempty interval, without resetting tail rewards."""
        interval_rounds = self.rounds - self._last_logged_round
        if interval_rounds <= 0:
            raise RuntimeError("A checkpoint requires new observations")
        point = MetricPoint(
            round=self.rounds,
            cumulative_reward=self.cumulative_reward,
            cumulative_accuracy=self.cumulative_reward / self.rounds,
            interval_accuracy=(self.cumulative_reward - self._last_logged_reward) / interval_rounds,
            interval_rounds=interval_rounds,
            tail_accuracy=self._tail_reward / len(self._tail),
            tail_window_actual=len(self._tail),
            oracle_regret=self.rounds - self.cumulative_reward,
        )
        self._points.append(point)
        self._last_logged_round = self.rounds
        self._last_logged_reward = self.cumulative_reward
        return point

    def summary(self) -> dict:
        """Describe currently observed rewards; empty-run accuracies are undefined.

        tail_window_complete explicitly distinguishes a genuine full-size window
        from a short-run estimate. All accuracies are fractions in [0, 1].
        """
        return {
            "rounds": self.rounds,
            "cumulative_reward": self.cumulative_reward,
            "cumulative_accuracy": self.cumulative_reward / self.rounds if self.rounds else None,
            "oracle_regret": self.rounds - self.cumulative_reward,
            "regret_reference": "oracle",
            "tail_accuracy": self._tail_reward / len(self._tail) if self._tail else None,
            "tail_window_requested": int(self.tail_window),
            "tail_window_actual": len(self._tail),
            "tail_window_complete": len(self._tail) == self.tail_window,
        }

    def finalize(self) -> dict:
        """Record the last partial interval once and return the final summary.

        Repeated calls are harmless. An empty run produces no curve points.
        """
        if self.rounds > self._last_logged_round:
            self._checkpoint()
        self._finalized = True
        return self.summary()


def evaluate_rewards(rewards: Iterable[float], *, config: dict | None = None) -> dict:
    """Compute the same metrics from an existing reward sequence in memory."""
    tracker = MetricsTracker(config=config)
    for reward in rewards:
        tracker.record(reward)
    summary = tracker.finalize()
    return {"summary": summary, "curve": tracker.curve}


def aggregate_curves(curves: Sequence[Sequence[dict]]) -> list[dict]:
    """Average aligned curves for one algorithm/protocol across independent seeds.

    The caller groups matching algorithms, configurations, and NB3 reward rules.
    Require identical checkpoint rounds and window sizes; never silently truncate
    shorter runs or interpolate results. Standard deviations use ddof=1 for two
    or more seeds; for one seed, dispersion is reported as zero by convention.
    """
    if not curves:
        raise ValueError("At least one seed curve is required")
    if any(len(curve) != len(curves[0]) for curve in curves):
        raise ValueError("Seed curves must contain the same number of checkpoints")
    fields = (
        "cumulative_reward", "cumulative_accuracy", "interval_accuracy",
        "tail_accuracy", "oracle_regret",
    )
    output = []
    previous_round = 0
    for index in range(len(curves[0])):
        points = [curve[index] for curve in curves]
        first = points[0]
        alignment = ("round", "interval_rounds", "tail_window_actual", "regret_reference")
        if any(any(point[key] != first[key] for key in alignment) for point in points):
            raise ValueError("Checkpoint rounds, windows, and regret references must align")
        if first["regret_reference"] != "oracle":
            raise ValueError("Only oracle-regret curves are supported")
        current_round = first["round"]
        if not isinstance(current_round, Integral) or current_round <= previous_round:
            raise ValueError("Checkpoint rounds must be strictly increasing positive integers")
        if first["interval_rounds"] != current_round - previous_round:
            raise ValueError("Checkpoint interval size does not match its round range")
        if not 0 < first["tail_window_actual"] <= current_round:
            raise ValueError("Actual tail window must lie within the observed round range")
        row = {key: first[key] for key in alignment}
        row["seed_count"] = len(points)
        for field in fields:
            values = [point[field] for point in points]
            if any(not isinstance(value, Real) or not math.isfinite(value) for value in values):
                raise ValueError(f"Metric {field} must contain finite numeric values")
            mean = fmean(values)
            std = stdev(values) if len(values) > 1 else 0.0
            row[f"{field}_mean"] = mean
            row[f"{field}_std"] = std
            row[f"{field}_sem"] = std / math.sqrt(len(values))
        output.append(row)
        previous_round = current_round
    return output
