"""Frozen follow-up experiments on two OpenML datasets."""
import json

from .experiments import EVAL_SEEDS, _expand
from .reproduction import methods
from .stage1_experiments import SCALE_FILE, neural, tc


def policies():
    original = methods()
    scales = json.loads(SCALE_FILE.read_text())["nu"]
    return {
        "TC": tc(),
        "F7 per arm": tc(select="ewa_per_arm"),
        **{label: original[label] for label in (
            "NB2-printed (drawn model)", "NB3-printed", "NB2 (T1)",
            "NB3 (committee-wide)", "LinUCB", "LinTS", "Banditron",
        )},
        "NeuralUCB": neural("ucb", scales["ucb"]),
        "NeuralTS": neural("ts", scales["ts"]),
    }


def _study(dataset, seeds, crash_check=False):
    horizon = 100_000 if crash_check else 1_000_000
    streams = [("stationary", 0)]
    if not crash_check:
        streams.append(("rotation", 200_000))
    specs = []
    for label, config in policies().items():
        for stream, period in streams:
            specs.extend(_expand({f"{stream}/{label}": config}, seeds, horizon=horizon, drift=period))
    return dataset, specs


def followup_letter_check(seeds=(0,)):
    return _study("letter", seeds, crash_check=True)


def followup_pendigits_check(seeds=(0,)):
    return _study("pendigits", seeds, crash_check=True)


def followup_letter(seeds=EVAL_SEEDS):
    return _study("letter", seeds)


def followup_pendigits(seeds=EVAL_SEEDS):
    return _study("pendigits", seeds)
