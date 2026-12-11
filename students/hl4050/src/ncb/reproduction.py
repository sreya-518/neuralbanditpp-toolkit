"""Final Figure 1 readings. Labels explicitly distinguish the two readings of equation (1)."""
from .experiments import DEV_SEEDS, EVAL_SEEDS, HORIZON, PAPER_GAMMA, _expand, single
from .runner import paper_committee


T1 = ("committee", dict(select="exp3", gamma=0., ipw="none", selected_only=True))
NB3_MARGINAL = ("committee", dict(select="exp3_per_arm", ipw="marginal", nb3_update_all=True))
PRINTED = {
    "NB2-printed (per model)": ("committee", dict(select="exp3", ipw="printed_per_model")),
    "NB2-printed (drawn model)": ("committee", dict(select="exp3", ipw="printed_drawn")),
    "NB3-printed": ("committee", dict(select="exp3_per_arm", ipw="printed_drawn", nb3_update_all=True)),
}


def methods():
    algorithms = {"Banditron": ("banditron", {"gamma": PAPER_GAMMA})}
    for label, mode in [("LinUCB", "ucb"), ("LinTS", "ts")]:
        params = dict(mode=mode, ridge=1., width=.1)
        algorithms[label] = ("linear", params)
        algorithms[f"{label} (10k refresh)"] = ("linear", dict(params, refresh=10_000))
    algorithms.update({"NB2 (T1)": T1, "NB3 (committee-wide)": NB3_MARGINAL, **PRINTED})
    for hidden, lr in zip(*paper_committee()):
        algorithms[f"NB1-printed (h={hidden}, lr={lr:g})"] = single(hidden, lr, ipw="printed_drawn")
    return algorithms


def streams(algorithms, seeds, horizon):
    runs = []
    for stream, drift in [("C0", 0), ("C1", 500_000)]:
        named = {f"{stream}/{label}": policy for label, policy in algorithms.items()}
        runs.extend(_expand(named, seeds, horizon=horizon, drift=drift))
    return "covtype", runs


def a6_replay():
    return "covtype", _expand({"C0/NB2 (T1)": T1}, [10])


def repro_check(seeds=DEV_SEEDS, horizon=HORIZON):
    return streams(PRINTED, seeds, horizon)


def repro_final(seeds=EVAL_SEEDS, horizon=HORIZON):
    return streams(methods(), seeds, horizon)
