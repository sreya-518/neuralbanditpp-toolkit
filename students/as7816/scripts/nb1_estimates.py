"""Paper §4.2: NB1's per-arm estimates on MIND-large, real week (phase5c_mind_e3 NB1 settings), seeds 0-2.

From step 100k on, every 500 steps, over the arms shown in that impression:
- untrained: the same seed's network before any update (a copy of the initial weights),
- favorite: the trained network's estimate for its greedy arm,
- other: the mean of its estimates for the other shown arms.
Prints medians per seed. Run: python scripts/nb1_estimates.py  (about 3 min per seed)
"""
import copy
import sys

import numpy as np

sys.path.insert(0, ".")
from algorithms.neuralbandit import NeuralBandit1  # noqa: E402
from evaluation.runner import load_mind, mind_rows, mind_stream  # noqa: E402

data = load_mind("large")
for seed in (0, 1, 2):
    p = NeuralBandit1(n_actions=16, seed=seed, hidden=1, lam=1, gamma=0.005, d=19)
    init = copy.deepcopy(p.net)
    untrained, fav, other, rew = [], [], [], 0
    for t, (x, target, avail) in enumerate(mind_stream(data, mind_rows(data, seed))):
        a = p.select(x, avail=avail)
        if t >= 100_000 and t % 500 == 0:
            o, av, g = p._o[0], np.flatnonzero(avail), p._greedy
            untrained.append(init.forward(x)[1][0][av].mean())
            fav.append(o[g])
            if len(av) > 1:
                other.append(np.mean([o[k] for k in av if k != g]))
        r = int(target[a]); rew += r; p.update(x, a, r)
    print(f"seed {seed}: untrained {np.median(untrained):.3f} | favorite {np.median(fav):.3f} | "
          f"other shown arms {np.median(other):.3f} | click rate {rew / (t + 1):.4f}", flush=True)
