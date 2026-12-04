"""Algorithm registry: the names used in result files, figures, tables, and the paper."""
import itertools
import re

from nb.algos.banditron import Banditron
from nb.algos.cts import CTS
from nb.algos.exp3 import EXP3
from nb.algos.linucb import LinUCB
from nb.algos.neuralbandit import NB1, NB2, NB3
from nb.algos.ours import NB3C1, FixedShareHedge
from nb.algos.random import Random

NAMES = ["Random", "Banditron", "LinUCB", "CTS", "NB1", "NB2", "NB3-raw", "NB3-clip",
         "NB3-clip+C1", "NB3-clip+C1-alpha0", "NB3-clip+EXP3-FS", "NB3-raw+C1", "NB3-clip+C1-grid", "NB1-clip"]

# Config section holding each tunable algorithm's hyperparameters.
SECTION = {"Banditron": "banditron", "LinUCB": "linucb", "CTS": "cts", "NB3-clip": "nb3_clip",
           "NB3-clip+C1": "c1", "NB3-clip+EXP3-FS": "exp3_fs"}


def committee_configs(hp):
    """The 15 (hidden size, learning step) models of the committee."""
    return list(itertools.product(hp["committee"]["hidden"], hp["committee"]["lr"]))


def nb1_name(hidden, lr, clip=False):
    return f"NB1-{'clip-' if clip else ''}h{hidden}-lr{lr:g}"


def c1_grid_name(eta, alpha):
    return f"NB3-clip+C1-eta{eta:g}-alpha{alpha:g}"


def c1_grid_names(hp):
    """`NB3-clip+C1` at the other points of its tuning grid; the selected point is `NB3-clip+C1` itself."""
    grid = hp["tuning"]["drift"]["grids"]["NB3-clip+C1"]
    chosen = (_tuned(hp, "c1", "eta"), _tuned(hp, "c1", "alpha"))
    return [c1_grid_name(eta, alpha) for eta, alpha in itertools.product(grid["eta"], grid["alpha"])
            if (eta, alpha) != chosen]


def expand(names, hp):
    """Replace 'NB1' and 'NB1-clip' by their 15 single-model configurations and 'NB3-clip+C1-grid' by the other
    C1 configurations."""
    out = []
    for name in names:
        if name in ("NB1", "NB1-clip"):
            out += [nb1_name(h, lr, name == "NB1-clip") for h, lr in committee_configs(hp)]
        elif name == "NB3-clip+C1-grid":
            out += c1_grid_names(hp)
        else:
            out.append(name)
    return out


def _tuned(hp, section, key):
    value = hp[section][key]
    if value is None:
        raise ValueError(f"{section}.{key} is not set in configs/base.yaml; run the tuning first")
    return value


def hyperparameters(name, hp):
    """Every configuration value that algorithm `name` uses; a result stays valid while these are unchanged."""
    if name == "Random":
        return {}
    if name == "Banditron":
        return {"gamma": _tuned(hp, "banditron", "gamma")}
    if name == "LinUCB":
        return {"alpha": _tuned(hp, "linucb", "alpha")}
    if name == "CTS":
        return {"v": _tuned(hp, "cts", "v")}
    shared = {"gamma": hp["gamma"], "init_scale": hp["init_scale"]}
    single = re.fullmatch(r"NB1-(clip-)?h(\d+)-lr([\d.]+)", name)
    if single:
        clip = {"clip": _tuned(hp, "nb3_clip", "c")} if single[1] else {}
        return {"hidden": int(single[2]), "lr": float(single[3]), **clip, **shared}
    shared["committee"] = committee_configs(hp)
    if name in ("NB2", "NB3-raw"):
        return {"gamma_model": hp["gamma_model"], **shared}
    if name == "NB3-raw+C1":
        return {"eta": _tuned(hp, "c1", "eta"), "alpha": _tuned(hp, "c1", "alpha"), "clip": None, **shared}
    shared["clip"] = _tuned(hp, "nb3_clip", "c")
    if name == "NB3-clip":
        return {"gamma_model": _tuned(hp, "nb3_clip", "gamma_model"), **shared}
    if name == "NB3-clip+EXP3-FS":
        return {"gamma_model": _tuned(hp, "exp3_fs", "gamma_model"), "alpha": _tuned(hp, "exp3_fs", "alpha"),
                **shared}
    if name == "NB3-clip+C1":
        return {"eta": _tuned(hp, "c1", "eta"), "alpha": _tuned(hp, "c1", "alpha"), **shared}
    if name == "NB3-clip+C1-alpha0":
        return {"eta": _tuned(hp, "c1", "eta"), "alpha": 0.0, **shared}
    grid = re.fullmatch(r"NB3-clip\+C1-eta([\d.e-]+)-alpha([\d.e-]+)", name)
    if grid:
        return {"eta": float(grid[1]), "alpha": float(grid[2]), **shared}
    raise KeyError(f"unknown algorithm {name!r}")


def make(name, hp, rng, n_arms, n_features):
    p = hyperparameters(name, hp)
    if name == "Random":
        return Random(n_arms, rng)
    if name == "Banditron":
        return Banditron(n_arms, n_features, p["gamma"], rng)
    if name == "LinUCB":
        return LinUCB(n_arms, n_features, p["alpha"])
    if name == "CTS":
        return CTS(n_arms, n_features, p["v"], rng)
    if name.startswith("NB1-"):
        return NB1(n_arms, n_features, p["hidden"], p["lr"], p["gamma"], p["init_scale"], rng, p.get("clip"))
    hidden, lr = zip(*p["committee"])
    n_models = len(hidden)
    shared = dict(n_arms=n_arms, n_features=n_features, hidden=hidden, lr=lr,
                  gamma=p["gamma"], init_scale=p["init_scale"], rng=rng)
    if name == "NB2":
        return NB2(gamma_model=p["gamma_model"], **shared)
    if name == "NB3-raw":
        return NB3(weighting=EXP3(n_arms, n_models, p["gamma_model"]), **shared)
    if name == "NB3-clip":
        return NB3(weighting=EXP3(n_arms, n_models, p["gamma_model"]), clip=p["clip"], **shared)
    if name == "NB3-clip+EXP3-FS":
        return NB3(weighting=EXP3(n_arms, n_models, p["gamma_model"], p["alpha"]), clip=p["clip"], **shared)
    return NB3C1(weighting=FixedShareHedge(n_arms, n_models, p["eta"], p["alpha"]), clip=p["clip"], **shared)
