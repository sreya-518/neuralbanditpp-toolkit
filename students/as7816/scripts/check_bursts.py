"""Burst check (plan phase-6g-category-check.md step 2, G10): what a category check shows and costs on calm data.
python scripts/check_bursts.py [config]   (default phase6g_burst_check)

Reads results/raw/<config>/NB1-CheckProbe_seed*.npz (always checks: gamma 0.2 for 3k after look 1) and NB1-CheckTwin_seed*.npz (the
same probe with gamma left at base). Look 1 comes 3k after each alarm; look 2 comes 3k after look 1.
  [K] = median arms with >= 30 plays at look 1 (probe);  [A] / [W] = median arms with >= 30 plays / arms_worse at look 2 (probe);
  [C] = median over alarms at the same look-1 step in probe and twin of (twin clicks - probe clicks) in the 3k steps after look 1,
        rounded to 10 (<= 0 -> "a small number of").
Writes results/<config>_looks.csv (one row per probe alarm) and results/<config>_pairs.csv (paired check costs).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WAIT = 3_000


def looks(f):
    d = np.load(f)
    s = [json.loads(x) for x in d["alarm_summary"]]
    return d["rewards"], list(zip(d["alarm_steps"], d["alarm_look"], s))


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "phase6g_burst_check"
    raw, rows, pairs = ROOT / f"results/raw/{name}", [], []
    for f in sorted(raw.glob("NB1-CheckProbe_seed*.npz")):
        seed = f.stem.rsplit("seed", 1)[1]
        rew, es = looks(f)
        trew, tes = looks(raw / f"NB1-CheckTwin_seed{seed}.npz")
        twin_l1 = {int(t) for t, lk, _ in tes if lk == 1}
        for i, (t, lk, s) in enumerate(es):
            if lk != 1 or i + 1 >= len(es) or es[i + 1][1] != 2:
                continue
            s2 = es[i + 1][2]
            rows.append({"seed": seed, "look1_step": int(t), "arms_look1": s["arms_played_enough"], "worse_look1": s["arms_worse"],
                         "arms_look2": s2["arms_played_enough"], "worse_look2": s2["arms_worse"],
                         "explored_share_look2": (s2.get("explored_share") or {}).get("recent")})
            if int(t) in twin_l1 and t + WAIT <= len(rew):
                pairs.append({"seed": seed, "look1_step": int(t), "probe_clicks": int(rew[t:t + WAIT].sum()),
                              "twin_clicks": int(trew[t:t + WAIT].sum())})
    df, pf = pd.DataFrame(rows), pd.DataFrame(pairs)
    pf["cost"] = pf.twin_clicks - pf.probe_clicks
    df.to_csv(ROOT / f"results/{name}_looks.csv", index=False)
    pf.to_csv(ROOT / f"results/{name}_pairs.csv", index=False)
    print(f"{len(df)} checked alarms in {df.seed.nunique()} calm runs; {len(pf)} paired with the twin "
          f"({pf.groupby('seed').size().to_dict()})")
    print(df.drop(columns=["seed", "look1_step"]).describe(percentiles=[.25, .5, .75]).round(3).to_string())
    print("\npaired cost per check (twin - probe clicks over 3k):", pf.cost.describe(percentiles=[.25, .5, .75]).round(1).to_dict())
    c = int(round(pf.cost.median(), -1))
    print(f"\nRULE -> [K] = {df.arms_look1.median():g}, [A] = {df.arms_look2.median():g}, [W] = {df.worse_look2.median():g}, "
          f"[C] = {c if c > 0 else 'a small number of'}")
