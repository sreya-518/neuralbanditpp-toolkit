"""Oracle: cheapest correct arm per prompt (EXTENSION X7, PLAN 4.3)."""
import numpy as np


def oracle_choice(correct: np.ndarray, cost: np.ndarray) -> int:
    """Cheapest correct arm; if none is correct, the cheapest arm (ties: lowest index)."""
    ok = np.flatnonzero(correct)
    if ok.size:
        return int(ok[np.argmin(cost[ok])])
    return int(np.argmin(cost))
