"""Name -> routing policy factory (PLAN 4.3). Arms must be ordered cheapest -> most expensive."""
import numpy as np

from ..original.nb2 import NeuralBandit2
from ..original.nb3 import NeuralBandit3
from ..original.random import RandomPolicy
from .budget_controller import BudgetController, FixedLambda
from .cost_aware import CostAwareNeuralBandit
from .linear import CostAwareLinear
from .single_llm import AlwaysArm

_CTRL = ("controller", "eta", "lambda_max", "lam")
_NB = ("gamma", "gamma_model", "exp3_reward") + _CTRL
ROUTING_HPARAMS: dict[str, tuple[str, ...]] = {
    "random": (), "nb2": (), "nb3": (),
    "always_cheap": (), "always_mid": (), "always_exp": (),
    "ca_nb1": ("hidden", "lr", "gamma") + _CTRL,
    "ca_nb2": _NB, "ca_nb3": _NB,
    "ca_linucb": ("alpha",) + _CTRL, "ca_lints": ("v",) + _CTRL,
}
ROUTING_ALGOS = tuple(ROUTING_HPARAMS)
_ALWAYS = {"always_cheap": 0, "always_mid": 1, "always_exp": 2}


def _controller(budget: float | None, hp: dict):
    if "controller" not in hp:
        raise ValueError("hparam 'controller' ('budget' or 'fixed') is required")
    kind = hp["controller"]
    if kind == "budget":
        if "lam" in hp:
            raise ValueError("hparam 'lam' does not fit controller 'budget'")
        if budget is None or "eta" not in hp:
            raise ValueError("controller 'budget' requires the budget target B and hparam 'eta'")
        return BudgetController(target=budget, eta=float(hp["eta"]), lambda_max=float(hp.get("lambda_max", 2.0)))
    if kind == "fixed":
        if "lam" not in hp:
            raise ValueError("controller 'fixed' requires hparam 'lam'")
        if "eta" in hp:
            raise ValueError("hparam 'eta' does not fit controller 'fixed'")
        lmax = hp.get("lambda_max")  # EXP3 rescale only (X18)
        return FixedLambda(float(hp["lam"]), None if lmax is None else float(lmax))
    raise ValueError("controller must be 'budget' or 'fixed'")


def make_routing_policy(name: str, dim: int, n_arms: int, rng: np.random.Generator,
                        budget: float | None, cost_scale: float | None = None, **hp):
    """`cost_scale` (the stream's normalizer, B's units) is required for controller "budget": the
    controller then receives cost / cost_scale (EXTENSION X6). It is ignored for every other method."""
    if name not in ROUTING_HPARAMS:
        raise ValueError(f"unknown routing policy {name!r}; known: {ROUTING_ALGOS}")
    for key in hp:
        if key not in ROUTING_HPARAMS[name]:
            raise ValueError(f"unknown hparam {key!r} for {name}; allowed: {ROUTING_HPARAMS[name]}")
    if name == "random":
        return RandomPolicy(n_arms, rng)
    if name in ("nb2", "nb3"):
        return (NeuralBandit2 if name == "nb2" else NeuralBandit3)(dim, n_arms, rng)
    if name in _ALWAYS:
        if _ALWAYS[name] >= n_arms:
            raise ValueError(f"{name} needs at least {_ALWAYS[name] + 1} arms")
        return AlwaysArm(n_arms, _ALWAYS[name])
    ctrl = _controller(budget, hp)
    scale = None
    if hp["controller"] == "budget":
        if cost_scale is None:
            raise ValueError("controller 'budget' requires cost_scale (the stream's cost normalizer)")
        scale = float(cost_scale)
    if name in ("ca_linucb", "ca_lints"):
        key = "alpha" if name == "ca_linucb" else "v"
        if key not in hp:
            raise ValueError(f"{name} requires hparam {key!r}")
        return CostAwareLinear("linucb" if name == "ca_linucb" else "lints", dim, n_arms, rng, ctrl,
                               budget_scale=scale, **{key: float(hp[key])})
    kw = {k: float(hp[k]) for k in ("gamma", "gamma_model") if k in hp}
    if "exp3_reward" in hp:
        kw["exp3_reward"] = hp["exp3_reward"]
    if name == "ca_nb1":
        if "hidden" not in hp or "lr" not in hp:
            raise ValueError("ca_nb1 requires hparams 'hidden' and 'lr'")
        kw.update(hidden=int(hp["hidden"]), lr=float(hp["lr"]))
    return CostAwareNeuralBandit(dim, n_arms, rng, ctrl, base=name[3:], budget_scale=scale, **kw)
