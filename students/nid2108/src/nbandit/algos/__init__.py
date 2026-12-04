"""Algorithm registry: name -> function(data, stream, **params) -> dict with at least `rewards`."""

from functools import partial

from .linear import run_banditron_algo, run_cts_algo, run_linucb_algo
from .neural import paper_grid, run_neural_bandit

ALGORITHMS = {
    "nb1": partial(run_neural_bandit, variant="nb1"),
    "nb2": partial(run_neural_bandit, variant="nb2"),
    "nb3": partial(run_neural_bandit, variant="nb3"),
    "banditron": run_banditron_algo,
    "linucb": run_linucb_algo,
    "cts": run_cts_algo,
}


def run_algorithm(name, data, stream, **params):
    try:
        fn = ALGORITHMS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown algorithm {name!r}; choose from {sorted(ALGORITHMS)}") from None
    return fn(data, stream, **params)


__all__ = ["ALGORITHMS", "run_algorithm", "paper_grid"]
