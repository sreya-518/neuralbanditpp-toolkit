"""Bandit algorithms and a name -> constructor registry used by run.py."""

from .base import Bandit
from .nb1 import NeuralBandit1
from .nb2 import NeuralBandit2
from .nb3 import NeuralBandit3
from .linucb import LinUCB
from .lints import LinTS
from .banditron import Banditron

REGISTRY = {
    "nb1": NeuralBandit1,
    "nb2": NeuralBandit2,
    "nb3": NeuralBandit3,
    "linucb": LinUCB,
    "lints": LinTS,
    "banditron": Banditron,
}


def make_bandit(name: str, n_features: int, n_arms: int, rng, **params) -> Bandit:
    if name not in REGISTRY:
        raise KeyError(f"unknown algorithm {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](n_features=n_features, n_arms=n_arms, rng=rng, **params)
