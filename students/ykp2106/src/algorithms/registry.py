"""Name -> policy factory."""
import numpy as np

from src.algorithms.original.banditron import Banditron
from src.algorithms.original.base import Policy
from src.algorithms.original.cts import ContextualTS
from src.algorithms.original.linucb import LinUCB
from src.algorithms.original.nb1 import NeuralBandit1
from src.algorithms.original.nb2 import NeuralBandit2
from src.algorithms.original.nb3 import NeuralBandit3
from src.algorithms.original.random import RandomPolicy

ALGOS: tuple[str, ...] = ("random", "banditron", "linucb", "cts", "nb1", "nb2", "nb3")


ALLOWED_HPARAMS: dict[str, tuple[str, ...]] = {
    "random": (), "banditron": ("gamma",), "linucb": ("alpha",), "cts": ("v",),
    "nb1": ("hidden", "lr", "gamma"), "nb2": ("gamma", "gamma_model"), "nb3": ("gamma", "gamma_model"),
}


def make_policy(name: str, dim: int, n_actions: int, rng: np.random.Generator, **hparams) -> Policy:
    if name in ALLOWED_HPARAMS:
        for key in hparams:
            if key not in ALLOWED_HPARAMS[name]:
                raise ValueError(f"unknown hparam {key!r} for {name}; allowed: {ALLOWED_HPARAMS[name]}")
    if name == "nb1":
        if "hidden" not in hparams or "lr" not in hparams:
            raise ValueError("nb1 requires hparams 'hidden' and 'lr'")
        kw = {"gamma": hparams["gamma"]} if "gamma" in hparams else {}
        return NeuralBandit1(dim, n_actions, hidden=int(hparams["hidden"]), lr=float(hparams["lr"]), rng=rng, **kw)
    if name in ("nb2", "nb3"):
        kw = {k: float(hparams[k]) for k in ("gamma", "gamma_model") if k in hparams}
        return (NeuralBandit2 if name == "nb2" else NeuralBandit3)(dim, n_actions, rng, **kw)
    if name == "random":
        return RandomPolicy(n_actions, rng)
    for algo, key, factory in (
        ("banditron", "gamma", lambda v: Banditron(dim, n_actions, v, rng)),
        ("linucb", "alpha", lambda v: LinUCB(dim, n_actions, v)),
        ("cts", "v", lambda v: ContextualTS(dim, n_actions, v, rng)),
    ):
        if name == algo:
            if key not in hparams:
                raise ValueError(f"{algo} requires hparam {key!r}")
            return factory(float(hparams[key]))
    raise ValueError(f"unknown algorithm {name!r}; known: {ALGOS}")
