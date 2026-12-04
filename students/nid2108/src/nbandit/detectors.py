"""Offline Page-Hinkley detector, identical to the online one inside the NeuralBandit kernel.

Used to tune the detector on recorded residual sequences: in detect-only mode the detector does not change
the algorithm's behavior, so one recorded residual sequence can be scanned with many (delta, lambda) settings.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def page_hinkley(residual, delta, lam, warmup, cooldown):
    """Return alarm steps of the Page-Hinkley test for an increase in the mean of `residual`."""
    T = residual.shape[0]
    alarms = np.full(T // max(cooldown, 1) + 2, -1, dtype=np.int64)
    n_alarms = 0
    n = 0
    mean = 0.0
    m = 0.0
    m_min = 0.0
    ready = warmup
    for t in range(T):
        e = residual[t]
        n += 1
        mean += (e - mean) / n
        m += e - mean - delta
        if m < m_min:
            m_min = m
        if t >= ready and m - m_min > lam:
            alarms[n_alarms] = t
            n_alarms += 1
            ready = t + cooldown
            n = 0
            mean = 0.0
            m = 0.0
            m_min = 0.0
    return alarms[:n_alarms]


def score_alarms(alarms, drift_points, T, match_window=100_000):
    """Detection delay per drift (first alarm in [d, d + match_window)), misses, and false alarms."""
    alarms = np.asarray(alarms)
    delays, matched = [], np.zeros(len(alarms), dtype=bool)
    for d in drift_points:
        hit = np.nonzero((alarms >= d) & (alarms < d + match_window))[0]
        if len(hit):
            delays.append(int(alarms[hit[0]] - d))
            matched[hit] = True
        else:
            delays.append(None)
    return {"delays": delays, "missed": sum(x is None for x in delays), "false_alarms": int((~matched).sum())}


@njit(cache=True)
def page_hinkley_dual(residual, delta_f, lam_f, delta_s, lam_s, warmup, cooldown):
    """Two Page-Hinkley tests on the same residual: a fast one (sudden drift) and a slow, more sensitive one
    (gradual drift). An alarm from either restarts both and starts one shared cooldown. Identical to the
    kernel's dual-detector mode. Returns (alarm steps, which detector fired: 0 = fast, 1 = slow)."""
    T = residual.shape[0]
    alarms = np.full(T // max(cooldown, 1) + 2, -1, dtype=np.int64)
    which = np.full(alarms.shape[0], -1, dtype=np.int64)
    n_alarms = 0
    n = 0
    mean = 0.0
    mf = 0.0
    mf_min = 0.0
    ms = 0.0
    ms_min = 0.0
    ready = warmup
    for t in range(T):
        e = residual[t]
        n += 1
        mean += (e - mean) / n
        mf += e - mean - delta_f
        if mf < mf_min:
            mf_min = mf
        ms += e - mean - delta_s
        if ms < ms_min:
            ms_min = ms
        if t >= ready:
            fired = -1
            if mf - mf_min > lam_f:
                fired = 0
            elif ms - ms_min > lam_s:
                fired = 1
            if fired >= 0:
                alarms[n_alarms] = t
                which[n_alarms] = fired
                n_alarms += 1
                ready = t + cooldown
                n = 0
                mean = 0.0
                mf = 0.0
                mf_min = 0.0
                ms = 0.0
                ms_min = 0.0
    return alarms[:n_alarms], which[:n_alarms]
