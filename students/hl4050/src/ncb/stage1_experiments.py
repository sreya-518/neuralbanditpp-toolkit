"""Stage I on the paper streams. All labels are prefixed by the shared stream ID."""
from __future__ import annotations

import json
from pathlib import Path

from .experiments import (
    DEV_SEEDS, DRIFT_PERIOD, EVAL_SEEDS, HID, HORIZON, LRS, NB2_NOIW,
    NB2_PAPER, NB3_NOIW, NB3_PAPER, _expand, ours, plasticity, single,
)

SCALES = (0.01, 0.1, 1.0)
SCALE_FILE = Path(__file__).resolve().parents[2] / "configs/stage1_neural_scales.json"


def tc(**overrides):
    """The overnight proposal explicitly uses one global vector of weights."""
    return ours(**{"select": "ewa", **overrides})


def singles():
    return {f"Single h={h} lr={lr:g}": single(h, lr) for h, lr in zip(HID, LRS)}


LADDER = ["NB2 (T1)", "L1 all learn", "L2 weighted greedy", "L3 fixed share", "L4 IGW", "TC"]
ABLATIONS = ["F1 no share", "F2 greedy", "F3 uniform", "F4 EXP3", "L4 IGW", "F6 cross-entropy",
             "F7 per arm", "F8 unweighted", "F9 sample weighted"]
# L4 uses precisely the same configuration as F5. H's stale squared-error run
# also supplies the (100,1) baseline on C1, even if the other C1 singles are cut.
H_SQUARED = "Single h=100 lr=1"
H_LABELS = [H_SQUARED, "squared, reset at drift", "cross-entropy, stale", "cross-entropy, reset at drift"]


def both(algos, seeds, horizon, streams=("C0", "C1")):
    specs = []
    for stream in streams:
        labels = {f"{stream}/{label}": config for label, config in algos.items()}
        specs.extend(_expand(labels, seeds, horizon, drift=DRIFT_PERIOD if stream == "C1" else 0))
    return "covtype", specs


def stage1_core(seeds=EVAL_SEEDS, horizon=HORIZON):
    algos = {
        "TC": tc(),
        "NB2-literal": NB2_PAPER, "NB3-literal": NB3_PAPER,
        "NB1-literal h=25 lr=1": single(25, 1.0, ipw="literal"),
        "NB2-plain": NB2_NOIW, "NB3-plain": NB3_NOIW,
        LADDER[1]: ("committee", dict(select="exp3", ipw="none", gamma=0.0)),
        LADDER[2]: tc(hidden=HID, lrs=LRS, loss=0, explore="uniform", gamma=0.0, alpha=0.0),
        LADDER[3]: tc(hidden=HID, lrs=LRS, loss=0, explore="uniform", gamma=0.0),
        LADDER[4]: tc(hidden=HID, lrs=LRS, loss=0),
        ABLATIONS[0]: tc(alpha=0.0), ABLATIONS[1]: tc(explore="uniform", gamma=0.0),
        ABLATIONS[2]: tc(explore="uniform", gamma=0.005),
        ABLATIONS[3]: tc(select="exp3", gamma_model=0.1, explore="uniform", gamma=0.005),
        ABLATIONS[5]: tc(hidden=HID, lrs=LRS, loss=1),
    }
    # Interleave the two streams at each method, to finish both endpoints early.
    specs = [s for label, config in algos.items() for s in both({label: config}, seeds, horizon)[1]]
    for s in plasticity(seeds, horizon)[1]:
        s.label = "C1/" + (H_SQUARED if s.label == "squared, stale" else s.label)
        specs.append(s)
    return "covtype", specs


def stage1_singles_c0(seeds=EVAL_SEEDS, horizon=HORIZON):
    return both(singles(), seeds, horizon, ("C0",))


def stage1_singles_c1(seeds=EVAL_SEEDS, horizon=HORIZON):
    configs = singles()
    configs.pop(H_SQUARED)
    return both(configs, seeds, horizon, ("C1",))


def stage1_f7_f9(seeds=EVAL_SEEDS, horizon=HORIZON):
    configs = dict(zip(ABLATIONS[6:], (tc(select="ewa_per_arm"), tc(select="uniform_avg"),
                                       tc(select="ewa_sample"))))
    return both(configs, seeds, horizon)


def neural(mode, scale):
    return "neural_ucb", dict(mode=mode, nu=scale, hidden=100)


def stage1_g_tune(seeds=DEV_SEEDS, horizon=HORIZON):
    configs = {f"Neural{mode.upper()} nu={s:g}": neural(mode, s)
               for mode in ("ucb", "ts") for s in SCALES}
    return both(configs, seeds, horizon)


def stage1_g(seeds=EVAL_SEEDS, horizon=HORIZON):
    scales = json.loads(SCALE_FILE.read_text())["nu"]
    if set(scales) != {"ucb", "ts"} or any(v not in SCALES for v in scales.values()):
        raise ValueError(f"Invalid frozen scales in {SCALE_FILE}")
    configs = {f"Neural{mode.upper()}": neural(mode, s) for mode, s in scales.items()}
    return both(configs, seeds, horizon)


EXPERIMENTS = {f.__name__: f for f in (stage1_core, stage1_singles_c0, stage1_singles_c1,
                                       stage1_f7_f9, stage1_g_tune, stage1_g)}
