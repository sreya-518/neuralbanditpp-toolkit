"""Shared metric definitions for the analysis scripts (paper, Section 3.2).

  regret      sum over steps of (0.93 - r_t); 0.93 is the offline reference the paper cites
  accuracy    mean reward, usually over the last 100k steps
  recovery    steps after a rotation until the 10k-step moving accuracy is back to 90% of
              its level in the 10k steps before the rotation; not recovered if this does not
              happen before the next rotation or the end of the run
"""
import sys
from pathlib import Path
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
REF = 0.93
SEEDS = range(10)
N_STEPS = 2_500_000
PERIOD = 500_000
SWITCHES = list(range(PERIOD, N_STEPS, PERIOD))       # 0.5M, 1M, 1.5M, 2M


def recovery_steps(r, s, window=10_000, frac=0.9, horizon=PERIOD):
    """Steps after switch s until the moving accuracy is back to frac x its pre-switch level.

    Returns None if that does not happen within `horizon` steps (the next rotation or the end).
    """
    before = r[s - window:s].mean()
    c = np.cumsum(np.concatenate([[0.0], r[s:s + horizon]]))
    mov = (c[window:] - c[:-window]) / window          # mean of r[s+i : s+i+window]
    hit = np.nonzero(mov >= frac * before)[0]
    return int(hit[0] + window) if len(hit) else None
