"""Shared helpers for the experiment scripts: every run writes one small JSON file into results/runs/<group>/,
so many runs can execute in parallel; experiments/aggregate.py turns them into tables."""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "results" / "runs"


def save_run(group, name, payload, curve=None):
    d = RUNS / group
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(payload))
    if curve is not None:
        np.save(d / f"{name}_curve.npy", curve)


def downsample_cumsum(values, every=1000):
    """Cumulative sum stored every `every` steps (enough to redraw the learning curves)."""
    return np.cumsum(values.astype(np.float64))[every - 1::every].astype(np.float32)


class Timer:
    def __enter__(self):
        self.t0 = time.time(); return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t0
