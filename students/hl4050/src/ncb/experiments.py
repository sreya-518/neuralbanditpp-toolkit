"""Named experiments of the paper.

Every experiment is a function that returns ``(dataset_name, specs)``.  Seeds:

* development seeds ``DEV_SEEDS = (0, 1, 2)`` were used for every design and
  tuning decision;
* all numbers in the paper come from the held-out ``EVAL_SEEDS = (10, ..., 19)``.

``scripts/run_experiment.py <name>`` runs one experiment and stores
``results/<name>.npz`` and ``results/<name>.json``.
"""
from __future__ import annotations

from .runner import RunSpec, paper_committee

DEV_SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(10, 20))

HORIZON = 2_500_000  # horizon of Figure 1 in Allesiardo et al. (2014)
DRIFT_PERIOD = 500_000  # "every 500.000 iterations"
PAPER_GAMMA = 0.005
PAPER_GAMMA_MODEL = 0.1

HID, LRS = paper_committee()

# --------------------------------------------------------------------------------------
# Algorithm configurations (kind, params).  Committee parameters default to the paper's:
# 15 models, gamma = 0.005, gamma_model = 0.1, importance-weighted update, squared error.
# --------------------------------------------------------------------------------------
NB2_PAPER = ("committee", dict(select="exp3", ipw="literal"))
NB3_PAPER = ("committee", dict(select="exp3_per_arm", ipw="literal", nb3_update_all=True))
NB3_PAPER_PLAYED = ("committee", dict(select="exp3_per_arm", ipw="literal", nb3_update_all=False))
NB2_NOIW = ("committee", dict(select="exp3", ipw="none"))
NB3_NOIW = ("committee", dict(select="exp3_per_arm", ipw="none", nb3_update_all=True))
NB3_NOIW_PLAYED = ("committee", dict(select="exp3_per_arm", ipw="none", nb3_update_all=False))

# Proposed method (see README / paper, Section "Method").  Values fixed on the development seeds.
OURS_ETA = 0.5  # largest rate for which the squared loss on [0, 1] is exp-concave
OURS_ALPHA = 1e-3  # fixed-share rate
OURS_GAMMA = 1e4  # inverse-gap-weighting parameter


def ours(**overrides):
    p = dict(select="ewa_per_arm", explore="igw", gamma=OURS_GAMMA, eta=OURS_ETA, alpha=OURS_ALPHA,
             ipw="none", hidden=HID + HID, lrs=LRS + LRS, loss=[0] * len(HID) + [1] * len(HID))
    p.update(overrides)
    return ("committee", p)


def single(hidden, lr, loss=0, gamma=PAPER_GAMMA, **kw):
    """One member trained alone (NeuralBandit1 without the importance weight unless ``ipw`` is given)."""
    p = dict(hidden=[hidden], lrs=[lr], loss=loss, select="exp3", gamma=gamma, ipw="none")
    p.update(kw)
    return ("committee", p)


def _expand(algos: dict, seeds, horizon=HORIZON, drift=0, log_every=5_000, **kw):
    specs = []
    for label, (kind, params) in algos.items():
        for s in seeds:
            specs.append(RunSpec(label=label, kind=kind, params=params, horizon=horizon, drift_period=drift,
                                 seed=s, log_every=log_every, **kw))
    return specs


# --------------------------------------------------------------------------------------
# E1. Reproduction of Figure 1 of Allesiardo et al. (2014): stationary and drifting stream.
# --------------------------------------------------------------------------------------
def reproduction_algos():
    return {
        "Banditron": ("banditron", dict(gamma=PAPER_GAMMA)),
        "LinUCB": ("linear", dict(mode="ucb", width=0.5)),
        "LinTS": ("linear", dict(mode="ts", width=0.3)),
        "NB2 (as written)": NB2_PAPER,
        "NB3 (as written)": NB3_PAPER,
        "NB3 (as written, played arm's EXP3 only)": NB3_PAPER_PLAYED,
        "NB2 (no IW)": NB2_NOIW,
        "NB3 (no IW)": NB3_NOIW,
        "NB3 (no IW, played arm's EXP3 only)": NB3_NOIW_PLAYED,
    }


def repro_stationary(seeds=EVAL_SEEDS, horizon=HORIZON):
    return "covtype", _expand(reproduction_algos(), seeds, horizon=horizon)


def repro_drift(seeds=EVAL_SEEDS, horizon=HORIZON):
    return "covtype", _expand(reproduction_algos(), seeds, horizon=horizon, drift=DRIFT_PERIOD)


# --------------------------------------------------------------------------------------
# E2. Diagnosis 1: cap on the importance weight 1 / P_t(k) of the gradient step.
# --------------------------------------------------------------------------------------
IW_CAPS = (1, 2, 5, 10, 30, 100, 300, 1400)


def iw_cap_sweep(seeds=EVAL_SEEDS, horizon=HORIZON):
    algos = {}
    for cap in IW_CAPS:
        algos[f"NB2 cap={cap}"] = ("committee", dict(select="exp3", ipw="literal", ipw_cap=cap))
        algos[f"NB3 cap={cap}"] = ("committee", dict(select="exp3_per_arm", ipw="literal", ipw_cap=cap))
    return "covtype", _expand(algos, seeds, horizon=horizon)


# --------------------------------------------------------------------------------------
# E3. Diagnosis 2: do members stay able to re-learn after drift?  One member trained alone
#     (100 hidden units), with the paper's squared error or with cross-entropy, kept as is
#     ("stale") or re-initialised at every drift ("reset", which uses the drift times).
# --------------------------------------------------------------------------------------
def plasticity(seeds=EVAL_SEEDS, horizon=HORIZON):
    algos = {
        "squared, stale": single(100, 1.0, loss=0),
        "squared, reset at drift": single(100, 1.0, loss=0, reset_period=DRIFT_PERIOD),
        "cross-entropy, stale": single(100, 1.0, loss=1),
        "cross-entropy, reset at drift": single(100, 1.0, loss=1, reset_period=DRIFT_PERIOD),
    }
    return "covtype", _expand(algos, seeds, horizon=horizon, drift=DRIFT_PERIOD)


# --------------------------------------------------------------------------------------
# E1b. Reproduction search (development seeds): which reading of the update reproduces
#      Figure 1?  See docs/HANDOFF_reproduction.md; compare with scripts/compare_figure1.py.
# --------------------------------------------------------------------------------------
REPRO_CAPS = (20, 30, 40, 50)


def _caps_algos():
    algos = {}
    for cap in REPRO_CAPS:
        algos[f"NB2 cap={cap}"] = ("committee", dict(select="exp3", ipw="literal", ipw_cap=cap))
        algos[f"NB3 cap={cap}"] = ("committee", dict(select="exp3_per_arm", ipw="literal", ipw_cap=cap,
                                                     nb3_update_all=True))
        algos[f"NB3 cap={cap} (played arm's EXP3 only)"] = (
            "committee", dict(select="exp3_per_arm", ipw="literal", ipw_cap=cap, nb3_update_all=False))
    return algos


def repro_caps_stationary(seeds=DEV_SEEDS, horizon=HORIZON):
    return "covtype", _expand(_caps_algos(), seeds, horizon=horizon)


def repro_caps_drift(seeds=DEV_SEEDS, horizon=HORIZON):
    return "covtype", _expand(_caps_algos(), seeds, horizon=horizon, drift=DRIFT_PERIOD)


def _smallstep_algos():
    """Plain steps with every learning step divided by 10 (hypothesis: smaller effective steps)."""
    small = [lr / 10.0 for lr in LRS]
    return {
        "NB2 plain, steps/10": ("committee", dict(select="exp3", ipw="none", lrs=small, hidden=HID)),
        "NB3 plain, steps/10": ("committee", dict(select="exp3_per_arm", ipw="none", lrs=small, hidden=HID,
                                                  nb3_update_all=True)),
        "NB3 plain, steps/10 (played arm's EXP3 only)": (
            "committee", dict(select="exp3_per_arm", ipw="none", lrs=small, hidden=HID, nb3_update_all=False)),
    }


def repro_smallsteps_stationary(seeds=DEV_SEEDS, horizon=HORIZON):
    return "covtype", _expand(_smallstep_algos(), seeds, horizon=horizon)


def repro_smallsteps_drift(seeds=DEV_SEEDS, horizon=HORIZON):
    return "covtype", _expand(_smallstep_algos(), seeds, horizon=horizon, drift=DRIFT_PERIOD)


def _baseline_grid():
    algos = {}
    for g in (0.005, 0.01, 0.02, 0.05):
        algos[f"Banditron gamma={g}"] = ("banditron", dict(gamma=g))
    for a in (0.01, 0.03, 0.1, 0.5):
        algos[f"LinUCB alpha={a}"] = ("linear", dict(mode="ucb", width=a))
    for v in (0.01, 0.03, 0.1, 0.3):
        algos[f"LinTS v={v}"] = ("linear", dict(mode="ts", width=v))
    return algos


def repro_baselines_stationary(seeds=(0, 1), horizon=HORIZON):
    return "covtype", _expand(_baseline_grid(), seeds, horizon=horizon)


def repro_baselines_drift(seeds=(0, 1), horizon=HORIZON):
    return "covtype", _expand(_baseline_grid(), seeds, horizon=horizon, drift=DRIFT_PERIOD)


EXPERIMENTS = {
    "repro_stationary": repro_stationary,
    "repro_drift": repro_drift,
    "iw_cap_sweep": iw_cap_sweep,
    "plasticity": plasticity,
    "repro_caps_stationary": repro_caps_stationary,
    "repro_caps_drift": repro_caps_drift,
    "repro_smallsteps_stationary": repro_smallsteps_stationary,
    "repro_smallsteps_drift": repro_smallsteps_drift,
    "repro_baselines_stationary": repro_baselines_stationary,
    "repro_baselines_drift": repro_baselines_drift,
}

# Import study modules when requested so unrelated experiments stay independent.
def _local_study(module, function):
    def build(**kwargs):
        from importlib import import_module
        return getattr(import_module("." + module, __package__), function)(**kwargs)
    return build


for _name in ("a6_replay", "repro_check", "repro_final"):
    EXPERIMENTS[_name] = _local_study("reproduction", _name)
for _name in ("stage1_core", "stage1_singles_c0", "stage1_singles_c1", "stage1_f7_f9", "stage1_g_tune", "stage1_g"):
    EXPERIMENTS[_name] = _local_study("stage1_experiments", _name)

from .stage2_experiments import EXPERIMENTS as STAGE2_EXPERIMENTS
EXPERIMENTS.update(STAGE2_EXPERIMENTS)

for _name in ("followup_letter_check", "followup_pendigits_check", "followup_letter", "followup_pendigits"):
    EXPERIMENTS[_name] = _local_study("followup_datasets", _name)

from .stage2_second_experiments import EXPERIMENTS as SECOND_MEMORY_EXPERIMENTS
EXPERIMENTS.update(SECOND_MEMORY_EXPERIMENTS)
