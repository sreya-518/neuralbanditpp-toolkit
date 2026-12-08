"""Second data set: EV battery-pack fault diagnosis (CH-BatteryGen, 1,000 vehicles), one run per call.

usage: python experiments/run_ev.py CONFIG SETTING SEED
  SETTING: stat  - online segments in random order
           drift - the paper's protocol: the 4 diagnosis labels rotate every 125k steps
           chem  - a new battery chemistry enters the fleet: 250k steps on LFP packs only, then 250k on NCM only
Same algorithms and the same hyperparameters as on Covertype, with one rule for NeuralBandit++: its step size is
scaled by 42 / (number of active inputs per round), 42 being the Covertype value (so Covertype is unchanged). Here
21 continuous features x 4 resolutions + 2 flags = 86 active inputs; with the unscaled step the network diverges and
always answers "normal" (reported in the README). 4 arms. 500k steps over the
15,582 segments of the online vehicles; held-out = all 3,896 segments of 200 vehicles never seen online.
Scores: held-out accuracy, held-out macro-F1 (80% of the segments are "normal", so accuracy alone flatters a
method that always says "normal"), cumulative reward, steps to recover after a drift / the chemistry change.
"""
import os, sys
os.environ["NBPP_N_ARMS"] = "4"         # 4 arms; compiled separately (numba bakes the number of arms in)
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".numba_cache_4arms"))
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score
from common import save_run, downsample_cumsum, Timer
from neuralbandit_pp.ev_battery import ev_stream
from neuralbandit_pp.data import true_label
from neuralbandit_pp.algorithms.neuralbandit import run_nb1, run_committee
from neuralbandit_pp.algorithms.linucb import run_linucb
from neuralbandit_pp.algorithms.nbpp import run_nbpp
from neuralbandit_pp.evaluation.metrics import tail_accuracy, adaptation_time

T = 500_000
HID = np.repeat([1, 5, 25, 50, 100], 3); LRS = np.tile([0.01, 0.1, 1.0], 5)
NBPP = dict(H=800, lr0=0.04, decay=2e-6, wcap=3.0, g0=0.02, g1=0.002, ls=0.05, comp=1)
CONFIGS = {"NB1_paper": "paper", "NB2": "paper", "NB3": "paper", "LinUCB": "paper",
           "NBPP_paper_encoding": "paper", "NBPP_no_map": "multires", "NBPP_final": "multires"}


def make_stream(s, setting):
    """Returns (idx, y, drift_every, event step for the adaptation time)."""
    if setting == "chem":                       # explicit T-step stream: LFP rows (looped), then NCM rows (looped)
        lfp, ncm = np.nonzero(s["chem"] == 0)[0], np.nonzero(s["chem"] == 1)[0]
        rows = np.concatenate([np.resize(lfp, T // 2), np.resize(ncm, T - T // 2)])
        return s["idx"][rows], s["y"][rows], 0, T // 2
    drift = 125_000 if setting == "drift" else 0
    return s["idx"], s["y"], drift, drift


def main(config, setting, seed):
    s = ev_stream(CONFIGS[config])
    idx, y, drift, event = make_stream(s, setting)
    D, hidx, hy = s["n_features"], s["hidx"], s["hy"]
    with Timer() as tm:
        if config == "NB1_paper":
            r, held, hp = run_nb1(idx, y, T, drift, D, 25, 0.1, seed, 0.005, 30.0, 0.05, 0, 0.999, 0, hidx, hy)
        elif config in ("NB2", "NB3"):
            r, held, hp = run_committee(2 if config == "NB2" else 3, idx, y, T, drift, D, HID, LRS, seed, 0.005, 0.1,
                                        30.0, 0.05, 1e-6 if config == "NB2" else 0.0, hidx, hy)
        elif config == "LinUCB":
            r, held, hp = run_linucb(idx, y, T, drift, D, 0.1, seed, hidx, hy)
        else:
            m = 0 if config == "NBPP_no_map" else 1
            lr0 = NBPP["lr0"] * 42.0 / idx.shape[1]              # step-size rule (see the top of the file)
            r, held, hp = run_nbpp(idx, y, T, drift, 0, D, NBPP["H"], lr0, NBPP["decay"], NBPP["wcap"],
                                   NBPP["g0"], NBPP["g1"], NBPP["ls"], NBPP["comp"], m, 0.999, 0, seed, hidx, hy)
    yt = np.array([true_label(v, T - 1, drift) for v in hy])          # held-out labels in the final drift state
    per_chem = {c: float((hp[s["hchem"] == i] == yt[s["hchem"] == i]).mean()) for i, c in enumerate(("LFP", "NCM"))}
    out = dict(config=config, setting=setting, seed=seed, heldout=float(held),
               heldout_macro_f1=float(f1_score(yt, hp, average="macro")),
               heldout_balanced_acc=float(balanced_accuracy_score(yt, hp)),
               heldout_recall_per_class=[float((hp[yt == c] == c).mean()) for c in range(4)],
               heldout_acc_LFP=per_chem["LFP"], heldout_acc_NCM=per_chem["NCM"],
               tail=tail_accuracy(r, 50_000), cum_reward=int(r.sum()),
               adaptation_steps=adaptation_time(r, event, window=2000, before=10000, max_wait=100000) if event else None,
               seconds=tm.seconds)
    save_run("ev", f"{config}__{setting}__{seed}", out, downsample_cumsum(r, 1000))
    print(out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
