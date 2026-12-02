"""Shared experiment plumbing: algorithm registry and a single `run_algo` entry point."""
import time

import numpy as np

from .baselines import (ALG_BANDITRON, ALG_FIXED, ALG_LINTS, ALG_LINUCB, ALG_RANDOM,
                        run_baseline)
from .committee import (SELECT_ARM_EXP3, SELECT_DISAGREE, SELECT_GLOBAL_EXP3, WEIGHTS_EXP3,
                        WEIGHTS_HEDGE, init_committee, optimistic_pretrain, paper_grid,
                        run_committee, run_neuralucb)

PAPER_GAMMA = 0.005
PAPER_GAMMA_MODEL = 0.1


def committee_cfg(name):
    """Return a dict describing one committee variant (paper defaults, DisCo, ablations)."""
    Cs, lrs = paper_grid()
    base = dict(kind="committee", Cs=Cs, lrs=lrs, select=SELECT_GLOBAL_EXP3,
                weights=WEIGHTS_EXP3, gamma=PAPER_GAMMA, gamma_model=PAPER_GAMMA_MODEL,
                beta=0.0, eta=0.0, discount=1.0, ips=1, ips_clip=0.0, bootstrap=0,
                count_c=0.0, count_discount=0.999)
    # paper variants, optionally with a modified update rule:
    #   "NB2-noIPS"   plain SGD instead of the 1/P importance-weighted update
    #   "NB2-clip10"  1/P weight clipped at 10
    #   "NB2-eq1"     literal Eq. (1): update only when the played action is the greedy one
    stem = name.split("-")[0]
    if stem in ("NB1", "NB2", "NB3"):
        if stem == "NB1":
            base.update(Cs=np.array([25]), lrs=np.array([0.1]))
        elif stem == "NB3":
            base.update(select=SELECT_ARM_EXP3)
        if name.endswith("-noIPS"):
            base.update(ips=0)
        elif name.endswith("-eq1"):
            base.update(ips=2)
        elif "-clip" in name:
            base.update(ips_clip=float(name.split("-clip")[1]))
        elif name != stem:
            raise ValueError(name)
    elif name.startswith("DisCo"):
        # DisCo: committee mean + disagreement bonus, full-information discounted Hedge
        # over members, plain SGD (no 1/P), no epsilon floor. The online bootstrap of
        # the initial proposal is available as "+Boot" (it lowered Forest Cover accuracy).
        base.update(select=SELECT_DISAGREE, weights=WEIGHTS_HEDGE, gamma=0.0, beta=1.0,
                    eta=2.0, discount=0.999, ips=0, bootstrap=0)
        if "+Boot" in name:
            base.update(bootstrap=1)
        # ablations: "-noBonus" (no disagreement bonus; without "+S" the paper's epsilon
        # floor is used instead), "-uniform" (equal member weights instead of Hedge),
        # "-noDiscount" (Hedge without forgetting), "+IPS" (paper's 1/P update)
        if "noBonus" in name:
            if "+S" in name:
                # DisCo+S ablation: drop only the disagreement term, the staleness
                # bonus still provides exploration (no epsilon floor added)
                base.update(beta=0.0)
            else:
                base.update(beta=0.0, gamma=PAPER_GAMMA)
        if "noDiscount" in name:
            base.update(discount=1.0)
        if "uniform" in name:
            base.update(eta=0.0)  # equal committee weights instead of Hedge
        if "noBoot" in name:
            base.update(bootstrap=0)  # alias of plain DisCo, kept for older result files
        if "+S" in name:
            # DisCo+S (our method): staleness bonus c * sqrt(log tau / n_k) from discounted
            # play counts (discounted-UCB count term); c = 0.05, memory ~ 1000 steps
            base.update(count_c=0.05, count_discount=0.999)
        if "+eps" in name:
            # keep the paper's epsilon-greedy floor so that actions the committee
            # agrees on are still re-sampled (alternative to the staleness bonus)
            base.update(gamma=PAPER_GAMMA)
        if "+IPS" in name:
            base.update(ips=1, gamma=PAPER_GAMMA)
        # follow-up experiments on why the disagreement bonus fails (paper, Sec. 5.4):
        #   "-homo": 15 identical members (25 hidden units, lr 0.1 = NB1's setting) that
        #            differ only by random initialisation, so disagreement reflects
        #            missing data rather than differences in capacity / learning rate
        #   "+Opt" : optimistic initialisation (every network pre-trained towards reward
        #            1.0 on random contexts), so untried actions are not pessimistic
        if "-homo" in name:
            base.update(Cs=np.full(15, 25, dtype=np.int64), lrs=np.full(15, 0.1))
        if "+Opt" in name:
            base.update(opt_steps=200, opt_target=1.0, opt_lr=0.5)
    else:
        raise ValueError(name)
    return base


BASELINES = {
    "Random": dict(kind="baseline", alg=ALG_RANDOM),
    "LinUCB": dict(kind="baseline", alg=ALG_LINUCB, alpha=0.5),
    "CTS": dict(kind="baseline", alg=ALG_LINTS, v=0.25),
    "Banditron": dict(kind="baseline", alg=ALG_BANDITRON, gamma=PAPER_GAMMA),
}


def get_cfg(name, overrides=None):
    if name in BASELINES:
        cfg = dict(BASELINES[name])
    elif name.startswith("Fixed:"):
        cfg = dict(kind="baseline", alg=ALG_FIXED, fixed_arm=int(name.split(":")[1]))
    elif name == "NeuralUCB" or name.startswith("NeuralUCB-nu"):
        # NeuralUCB on NB1's network (25 sigmoid hidden units, lr 0.1); "NeuralUCB-nu0.01"
        # sets the exploration scale nu (default 0.1); lam = 1 (Z = lam I initially)
        nu = float(name[len("NeuralUCB-nu"):]) if name != "NeuralUCB" else 0.1
        cfg = dict(kind="neuralucb", C=25, lr=0.1, nu=nu, lam=1.0)
    elif name.startswith("LinUCB-a"):
        # exploration-width sweep, e.g. "LinUCB-a0.1" (LinUCB alone = alpha 0.5)
        cfg = dict(BASELINES["LinUCB"], alpha=float(name[len("LinUCB-a"):]))
    elif name.startswith("CTS-v"):
        # posterior-scale sweep, e.g. "CTS-v0.1" (CTS alone = v 0.25)
        cfg = dict(BASELINES["CTS"], v=float(name[len("CTS-v"):]))
    else:
        cfg = committee_cfg(name)
    if overrides:
        cfg.update(overrides)
    return cfg


def run_algo(name, idx, val, D, R, rows, seg, seed, active_from=None, overrides=None):
    cfg = get_cfg(name, overrides)
    K = R.shape[2]
    if active_from is None:
        active_from = np.zeros(K, dtype=np.int64)
    t0 = time.time()
    extra = {}
    if cfg["kind"] == "neuralucb":
        Cs = np.array([cfg["C"]], dtype=np.int64)
        W1, W2 = init_committee(1, K, D, Cs, seed)
        rew, act, bon = run_neuralucb(idx, val, R, rows, seg, active_from, W1, W2,
                                      int(cfg["C"]), float(cfg["lr"]), float(cfg["nu"]),
                                      float(cfg["lam"]), seed)
        extra = dict(bonus=bon)
    elif cfg["kind"] == "baseline":
        rew, act = run_baseline(idx, val, R, rows, seg, active_from, D, cfg["alg"],
                                cfg.get("alpha", 1.0), cfg.get("v", 1.0),
                                cfg.get("gamma", 0.0), cfg.get("fixed_arm", 0), seed)
    else:
        Cs = np.asarray(cfg["Cs"], dtype=np.int64)
        lrs = np.asarray(cfg["lrs"], dtype=np.float64)
        W1, W2 = init_committee(len(Cs), K, D, Cs, seed)
        if cfg.get("opt_steps", 0) > 0:
            optimistic_pretrain(W1, W2, Cs, idx, val, int(cfg["opt_steps"]),
                                float(cfg["opt_target"]), float(cfg["opt_lr"]),
                                seed + 7919)
        rew, act, dis, topw = run_committee(
            idx, val, R, rows, seg, active_from, W1, W2, Cs, lrs,
            cfg["select"], cfg["weights"], cfg["gamma"], cfg["gamma_model"], cfg["beta"],
            cfg["eta"], cfg["discount"], cfg["ips"], cfg["ips_clip"], cfg["bootstrap"],
            cfg["count_c"], cfg["count_discount"], seed)
        extra = dict(disagree=dis, topw=topw)
    return rew, act, time.time() - t0, extra
