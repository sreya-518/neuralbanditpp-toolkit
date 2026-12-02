"""Spike check (plan phase-6d.md D5/D19/D23; plan forest-full-model.md F7): what natural alarms look like on calm data, and how
long natural drops last. python scripts/check_spikes.py [config]   (default phase6d_spike_check)

Reads results/raw/<config>/ (probe controller: never boosts, logs the LLM's would-be input at every alarm).
Click-rate dip = steps from the alarm until the trailing 3k-step click rate is back within 2 SE of the "before" click rate
(SE = sqrt(p (1 - p) / 3000), p = before rate). Surprise dip (only when the run saved its per-step surprise): before = the 20k steps
before the recent 3k; threshold = mean(before) - 2 SD(before, ddof 1) / sqrt(3000); duration = steps until the first trailing-3k
window ending at or after the alarm is >= threshold. Both searched up to 100k steps; NaN = not back (censored if the run ended
first). [N] (Forest F7) = the smallest multiple of 5,000 >= the longest recovered surprise dip, at least 5,000.
Writes results/<config>_alarms.csv.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import trailing_mean  # noqa: E402

W, B, CAP = 3_000, 20_000, 100_000


def first_back(trail, t, thr):
    """Steps from alarm step t (1-based) until a trailing window ending at t, t+1, ... is >= thr (trail[t - 1] = the window
    ending at t); NaN if not within CAP steps."""
    back = np.flatnonzero(trail[t - 1:t - 1 + CAP] >= thr)
    return int(back[0]) if len(back) else np.nan


def surprise_dip(s, t, trail):
    """Surprise dip: back at mean(before) - 2 SD(before)/sqrt(W), trail = trailing_mean(s, W)."""
    before = s[max(0, t - W - B):max(0, t - W)]  # an alarm in the first W steps has no "before"
    if len(before) < 2:
        return np.nan
    return first_back(trail, t, before.mean() - 2 * before.std(ddof=1) / np.sqrt(W))


def n_rule(longest):
    """Forest F7: the smallest multiple of 5,000 that is >= the longest recovered dip, at least 5,000."""
    return max(5_000, int(np.ceil(longest / 5_000)) * 5_000)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "phase6d_spike_check"
    rows, has_surprise = [], False
    for f in sorted((ROOT / f"results/raw/{name}").glob("*.npz")):
        d = np.load(f)
        rewards = d["rewards"]
        trail = trailing_mean(rewards, W)
        sur = d["surprise"].astype(float) if "surprise" in d.files else None
        has_surprise |= sur is not None
        strail = trailing_mean(sur, W) if sur is not None else None
        for t, s in zip(d["alarm_steps"], map(json.loads, d["alarm_summary"])):
            p = s["click_rate"]["before"]
            rows.append({"run": f.stem, "step": int(t), "arms_played_enough": s["arms_played_enough"], "arms_worse": s["arms_worse"],
                         "click_drop": p - s["click_rate"]["recent"] if p is not None else np.nan,
                         "surprise_drop": s["mean_surprise"]["before"] - s["mean_surprise"]["recent"],
                         "duration": first_back(trail, int(t), p - 2 * np.sqrt(p * (1 - p) / W)) if p is not None else np.nan,
                         "surprise_duration": surprise_dip(sur, int(t), strail) if sur is not None else np.nan,
                         "censored": t - 1 + CAP > len(rewards)})

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/{name}_alarms.csv", index=False)
    print(f"{len(df)} natural alarms in {df.run.nunique()} calm runs ({len(df) / df.run.nunique():.1f} per run)")
    print(df.drop(columns=["run", "censored"]).describe(percentiles=[.1, .5, .9]).round(3).to_string())
    print("share of playable arms that turned worse:", (df.arms_worse / df.arms_played_enough).describe().round(2).to_dict())
    print("click-rate dip (steps): median", df.duration.median(), "| range", df.duration.min(), "-", df.duration.max(),
          "| not back within 100k:", int(df.duration.isna().sum()))
    sd = df.surprise_duration
    if has_surprise:
        ok = sd.dropna()
        print(f"surprise dip (steps): median {ok.median():.0f} | 75th {ok.quantile(.75):.0f} | 90th {ok.quantile(.9):.0f} | "
              f"max {ok.max():.0f} | not back within 100k: {int((sd.isna() & ~df.censored).sum())} | "
              f"censored (run ended first): {int((sd.isna() & df.censored).sum())}")
        print(f"[N] rule -> {n_rule(ok.max())}; 'already over' sentence kept: {ok.median() == 0}" if len(ok)
              else "[N] cannot be set: no surprise dip recovered within 100k")
