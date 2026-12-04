"""Turn classification records into a partial-feedback contextual bandit stream.

Each round follows next_context() -> step(action). Only the selected action's
binary reward is returned. Labels remain inside the environment.
"""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from configs.stationary import CONFIG


class ClassificationStream:
    """Manage record order, repeated playback, label drift, and reward feedback.

    Pass configs.abrupt_drift.CONFIG for the nonstationary experiment. A copy of
    the selected configuration is retained so later changes do not affect a run.
    Algorithms receive contexts and rewards, not this environment instance.
    """

    def __init__(
        self,
        contexts: np.ndarray,
        labels: np.ndarray,
        *,
        config: dict | None = None,
        seed: int | None = None,
    ) -> None:
        self._config = deepcopy(CONFIG if config is None else config)
        data = self._config["data"]
        environment = self._config["environment"]
        experiment = self._config["experiment"]
        x = np.asarray(contexts)
        y = np.asarray(labels)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != data["context_dim"]:
            raise ValueError("Contexts must be a nonempty array with the configured width")
        if not np.issubdtype(x.dtype, np.number) or not np.isfinite(x).all():
            raise ValueError("Contexts must contain finite numeric values")
        if not np.isin(x, [0, 1]).all():
            raise ValueError("Prepared contexts must contain binary values")
        self._n_actions = data["n_actions"]
        offset = environment["label_offset"]
        if y.shape != (len(x),) or not np.isin(
            y, np.arange(offset, offset + self._n_actions)
        ).all():
            raise ValueError("Labels must match the row count and configured class range")
        self._mode = environment["mode"]
        if self._mode not in ("stationary", "abrupt_drift"):
            raise ValueError("Environment mode must be stationary or abrupt_drift")
        self._drift_interval = environment["drift_interval"]
        self._drift_step = environment.get("drift_step", 0)
        schedule = environment.get("drift_schedule")
        self._drift_schedule = tuple(schedule) if schedule is not None else None
        if self._drift_schedule is not None and (
            self._mode != "abrupt_drift" or self._drift_interval is not None
            or any(not isinstance(t, Integral) or isinstance(t, bool) or t < 2
                   for t in self._drift_schedule)
            or tuple(sorted(set(self._drift_schedule))) != self._drift_schedule
        ):
            raise ValueError("Supply increasing first-new-mapping rounds or a periodic drift interval")
        if self._mode == "stationary":
            if self._drift_interval is not None:
                raise ValueError("A stationary stream must have drift_interval=None")
        else:
            if self._drift_schedule is None and (
                not isinstance(self._drift_interval, Integral)
                or isinstance(self._drift_interval, bool)
                or self._drift_interval <= 0
            ):
                raise ValueError("drift_interval must be a positive integer")
            if not isinstance(self._drift_step, Integral) or isinstance(self._drift_step, bool):
                raise ValueError("drift_step must be an integer")

        rounds = experiment["rounds"]
        if not isinstance(rounds, Integral) or isinstance(rounds, bool) or rounds <= 0:
            raise ValueError("Experiment rounds must be a positive integer")
        if seed is None:
            seed = experiment["seeds"][0]
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.seed = int(seed)
        # This RNG belongs only to the stream, never to an algorithm.
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self._config["randomness"]["stream_id"]])
        )
        self._contexts = np.array(x, dtype=np.uint8, copy=True)
        self._labels = y.astype(np.int64, copy=True) - offset
        self._contexts.flags.writeable = False
        self._labels.flags.writeable = False
        self._order = rng.permutation(len(x)) if environment["shuffle"] else np.arange(len(x))
        self._start = int(rng.integers(len(x))) if environment["random_start"] else 0
        # Replay the same permutation on each pass; do not reshuffle at wraparound.
        self._limit = int(rounds) if environment["loop"] else min(int(rounds), len(x))
        self._completed_rounds = 0
        self._pending_index: int | None = None
        self.metadata: dict = {}

    @classmethod
    def from_npz(
        cls,
        path: str | Path | None = None,
        *,
        config: dict | None = None,
        seed: int | None = None,
    ) -> ClassificationStream:
        """Load prepared arrays without pickle; never download or preprocess.

        Relative paths, including the configured default, resolve from the
        project root. Explicit absolute paths also work outside the workspace.
        """
        selected = CONFIG if config is None else config
        source = Path(selected["data"]["prepared_path"] if path is None else path).expanduser()
        if not source.is_absolute():
            source = Path(__file__).resolve().parents[3] / source
        with np.load(source, allow_pickle=False) as prepared:
            stream = cls(prepared["contexts"], prepared["labels"], config=selected, seed=seed)
            stream.metadata = json.loads(str(prepared["metadata"].item()))
        return stream

    @property
    def completed_rounds(self) -> int:
        """Return the number of actions already scored."""
        return self._completed_rounds

    @property
    def exhausted(self) -> bool:
        """Report whether the configured round limit has been reached."""
        return self._completed_rounds >= self._limit

    @property
    def drift_rounds(self) -> tuple[int, ...]:
        """Return first-new-mapping rounds for experiment evaluation."""
        if self._mode == "stationary":
            return ()
        if self._drift_schedule is not None:
            return tuple(int(t) for t in self._drift_schedule if t <= self._limit)
        interval = self._drift_interval
        return tuple(range(interval + 1, self._limit + 1, interval))

    @property
    def record_index(self) -> int:
        """Expose the current raw row index for evaluation alignment, not its label."""
        if self.exhausted:
            raise StopIteration("The classification stream is exhausted")
        position = (self._start + self._completed_rounds) % len(self._order)
        return int(self._order[position])

    def next_context(self) -> np.ndarray:
        """Reveal one context and require an action before revealing another.

        Return a separate array so callers cannot modify the stored dataset.
        The stream advances only after a valid action is scored by step().
        """
        if self._pending_index is not None:
            raise RuntimeError("Call step(action) before requesting another context")
        self._pending_index = self.record_index
        return self._contexts[self._pending_index].copy()

    def step(self, action: int) -> int:
        """Score one internal action (0..K-1), advance the stream, and return 0/1.

        Before round t, completed_rounds=t-1. Thus round 500,000 uses the old
        mapping, and round 500,001 uses the first shifted mapping.
        No reward for any unplayed action is returned.
        """
        if self._pending_index is None:
            raise RuntimeError("Call next_context() before step(action)")
        if (
            not isinstance(action, Integral)
            or isinstance(action, (bool, np.bool_))
            or not 0 <= action < self._n_actions
        ):
            raise ValueError(f"Action must be an integer in 0..{self._n_actions - 1}")
        shift = 0
        if self._mode == "abrupt_drift":
            changes = (bisect_right(self._drift_schedule, self._completed_rounds + 1)
                       if self._drift_schedule is not None
                       else self._completed_rounds // self._drift_interval)
            shift = changes * self._drift_step
        current_label = (int(self._labels[self._pending_index]) + shift) % self._n_actions
        reward = int(action == current_label)
        self._completed_rounds += 1
        self._pending_index = None
        return reward
