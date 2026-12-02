"""Algorithm registry shared by every experiment script."""
from .baselines import (Banditron, FixedArm, KNNRouter, LinTS, LinUCB, NeuralTS,
                        RandomPolicy)
from .neuralbandit import PAPER_GRID, NeuralBandit1, NeuralBandit2, NeuralBandit3
from .neuralbandit_pp import CROSS_GRID, NeuralBanditPP

ALGOS = {
    "NB1": (NeuralBandit1, {}),
    "NB2": (NeuralBandit2, {}),
    "NB3": (NeuralBandit3, {}),
    "NB++": (NeuralBanditPP, {}),
    # ablations of NB++: remove one component at a time
    "NB++ w/o TS": (NeuralBanditPP, {"thompson": False}),
    "NB++ w/o replay": (NeuralBanditPP, {"replay": 0}),
    "NB++ w/o discount": (NeuralBanditPP, {"discount": 1.0}),
    "NB++ w/o bootstrap": (NeuralBanditPP, {"bootstrap": False}),
    "NB++ w/o optimism": (NeuralBanditPP, {"optimistic": None}),
    # diagnostic: replay only (no committee exploration, bootstrap or discount)
    "NB++ lean": (NeuralBanditPP, {"thompson": False, "bootstrap": False, "discount": 1.0}),
    # diagnostic: the original NB3 without importance weights
    "NB3 w/o IPW": (NeuralBandit3, {"ipw": False}),
    "LinUCB": (LinUCB, {}),
    "LinTS": (LinTS, {}),
    "Banditron": (Banditron, {}),
    "NeuralTS": (NeuralTS, {}),
    "Random": (RandomPolicy, {}),
}


def make_policy(name, d, n_arms, sparse=False, seed=0, **overrides):
    cls, defaults = ALGOS[name]
    return cls(d, n_arms, sparse=sparse, seed=seed, **{**defaults, **overrides})


__all__ = ["ALGOS", "make_policy", "PAPER_GRID", "CROSS_GRID", "NeuralBandit1",
           "NeuralBandit2", "NeuralBandit3", "NeuralBanditPP", "LinUCB", "LinTS",
           "Banditron", "NeuralTS", "RandomPolicy", "FixedArm", "KNNRouter"]
