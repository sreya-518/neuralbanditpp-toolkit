"""Main table, ladder and ablations (one run per call).

usage: python experiments/run_main.py CONFIG SETTING SEED
  SETTING: stat (no drift) | drift (labels rotate every 500k steps) | featuredrift (features change, limit test)
Protocol: 2.3M steps over the first 80% of rows (played in a loop); held-out accuracy on the last 20%.
"""
import sys
import numpy as np
from common import save_run, downsample_cumsum, Timer
from neuralbandit_pp.data import load_stream, train_test_split
from neuralbandit_pp.algorithms.neuralbandit import run_nb1, run_committee
from neuralbandit_pp.algorithms.linucb import run_linucb
from neuralbandit_pp.algorithms.nbpp import run_nbpp
from neuralbandit_pp.evaluation.metrics import (tail_accuracy, adaptation_time, n_params_nb1, n_params_committee,
                                                n_params_nbpp, n_params_linucb)

T, DRIFT = 2_300_000, 500_000
HID = np.repeat([1, 5, 25, 50, 100], 3); LRS = np.tile([0.01, 0.1, 1.0], 5)
NBPP = dict(H=800, lr0=0.04, decay=2e-6, wcap=3.0, g0=0.02, g1=0.002, ls=0.05, comp=1, use_map=1)

# name -> (encoding, kind, settings)
CONFIGS = {
    # baselines (paper encoding)
    "NB1_paper":   ("paper", "nb1", dict(C=25, wcap=30.0, use_map=0)),
    "NB2":         ("paper", "nb2", {}),
    "NB3":         ("paper", "nb3", {}),
    "LinUCB":      ("paper", "linucb", {}),
    # ladder: NB1 (100 hidden units per arm) -> NeuralBandit++
    "L0_NB1":            ("paper", "nb1", dict(C=100, wcap=30.0, use_map=0)),
    "L1_+encoding":      ("multires", "nb1", dict(C=100, wcap=30.0, use_map=0)),
    "L2_+cap":           ("multires", "nb1", dict(C=100, wcap=3.0, use_map=0)),
    "L3_+latent_map":    ("multires", "nb1", dict(C=100, wcap=3.0, use_map=1)),
    "L4_+shared_trunk_no_map": ("multires", "nbpp", dict(NBPP, use_map=0)),
    "NBPP_final":        ("multires", "nbpp", dict(NBPP)),
    # remove one component at a time from NBPP_final
    "A_no_encoding":        ("paper", "nbpp", dict(NBPP)),
    "A_no_compl_loss":      ("multires", "nbpp", dict(NBPP, comp=0)),
    "A_no_cap":             ("multires", "nbpp", dict(NBPP, wcap=30.0)),
    "A_no_label_smoothing": ("multires", "nbpp", dict(NBPP, ls=0.0)),
    "A_no_lr_decay":        ("multires", "nbpp", dict(NBPP, decay=0.0)),
    "A_no_explore_schedule": ("multires", "nbpp", dict(NBPP, g0=0.005, g1=0.005)),
    # (A_no_shared_trunk = L3_+latent_map, A_no_map = L4_+shared_trunk_no_map)
}


def main(config, setting, seed):
    enc, kind, c = CONFIGS[config]
    idx, y, D, _ = load_stream(enc)
    tr, te = train_test_split(len(y))
    drift = DRIFT if setting in ("drift", "featuredrift") else 0
    dkind = 1 if setting == "featuredrift" else 0
    args = (idx[tr], y[tr])
    hold = (idx[te], y[te])
    with Timer() as tm:
        if kind == "nb1":
            r, held, _ = run_nb1(*args, T, drift, D, c["C"], 0.1, seed, 0.005, c["wcap"], 0.05, c["use_map"], 0.999, 0, *hold)
            params = n_params_nb1(D, c["C"])
        elif kind in ("nb2", "nb3"):
            r, held, _ = run_committee(2 if kind == "nb2" else 3, *args, T, drift, D, HID, LRS, seed, 0.005, 0.1, 30.0, 0.05,
                                    1e-6 if kind == "nb2" else 0.0, *hold)
            params = n_params_committee(D, HID)
        elif kind == "linucb":
            r, held, _ = run_linucb(*args, T, drift, D, 0.1, seed, *hold)
            params = n_params_linucb(D)
        else:
            r, held, _ = run_nbpp(*args, T, drift, dkind, D, c["H"], c["lr0"], c["decay"], c["wcap"], c["g0"], c["g1"],
                               c["ls"], c["comp"], c["use_map"], 0.999, 0, seed, *hold)
            params = n_params_nbpp(D, c["H"])
    out = dict(config=config, setting=setting, seed=seed, heldout=float(held), tail=tail_accuracy(r),
               cum_reward=int(r.sum()), adaptation_steps=adaptation_time(r, drift), seconds=tm.seconds,
               us_per_step=1e6 * tm.seconds / T, params=int(params), encoding=enc)
    save_run("main", f"{config}__{setting}__{seed}", out, downsample_cumsum(r, 1000))
    print(out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
