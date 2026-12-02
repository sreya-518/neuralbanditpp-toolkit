"""Phase 6d step 0: audit of saved 6c runs (no new runs).
(a) clicks lost at each planted shift, split at the method's first alarm in the window.
(b) on the real week (E3), clicks gained/lost in the 50k steps after each natural alarm vs the slow fade."""
import numpy as np
import pandas as pd

R, SEEDS, SHIFTS, W, POST = "results/raw", range(10), [300_000, 1_000_000, 1_500_000], 500_000, 50_000
load = lambda env, name, s: np.load(f"{R}/{env}/{name}_seed{s}.npz")
fade = {e: [load(f"phase6b2_mind_{e}", "NB1-Fade_987k", s)["rewards"].astype(float) for s in SEEDS] for e in ("e3", "e4")}

for m in ("B", "A"):
    e3 = [load("phase6c_mind_e3", f"NB1-Ctrl_{m}", s) for s in SEEDS]
    e4 = [load("phase6c_mind_e4", f"NB1-Ctrl_{m}", s) for s in SEEDS]
    r3 = [d["rewards"].astype(float) for d in e3]
    r4 = [d["rewards"].astype(float) for d in e4]

    # (a)
    rows = []
    for k, t in enumerate(SHIFTS, 1):
        for s in SEEDS:
            a = e4[s]["alarm_steps"]
            a = a[(a >= t) & (a < t + W)]
            cut = int(a[0]) if len(a) else t + W
            lm = r3[s][t:t + W] - r4[s][t:t + W]
            lf = fade["e3"][s][t:t + W] - fade["e4"][s][t:t + W]
            c = cut - t
            rows.append(dict(shift=k, seed=s, delay=c if len(a) else np.nan,
                             m_before=lm[:c].sum(), m_after=lm[c:].sum(), f_before=lf[:c].sum(), f_after=lf[c:].sum()))
    df = pd.DataFrame(rows)
    df["m_tot"], df["f_tot"] = df.m_before + df.m_after, df.f_before + df.f_after
    g = df.groupby("shift")
    out = pd.DataFrame({
        "m_before": g.m_before.mean(), "f_before": g.f_before.mean(),
        "sd_diff_before": g.apply(lambda x: (x.m_before - x.f_before).std(), include_groups=False),
        "m_after": g.m_after.mean(), "f_after": g.f_after.mean(),
        "sd_diff_after": g.apply(lambda x: (x.m_after - x.f_after).std(), include_groups=False),
        "m_tot": g.m_tot.mean(), "f_tot": g.f_tot.mean(),
        "delay_min": g.delay.min(), "delay_max": g.delay.max(), "no_alarm": g.delay.apply(lambda x: x.isna().sum())})
    print(f"\n=== (a) rule {m}: clicks lost at planted shifts, split at first E4 alarm (10-seed means) ===")
    print(out.round(0).to_string())

    # (b)
    rows = []
    for s in SEEDS:
        for a in e3[s]["alarm_steps"]:
            a = int(a)
            rows.append(dict(seed=s, step=a, eff=(r3[s][a:a + POST] - fade["e3"][s][a:a + POST]).sum(),
                             trunc=a + POST > len(r3[s])))
    b = pd.DataFrame(rows)
    deficit = np.mean([fade["e3"][s].sum() - r3[s].sum() for s in SEEDS])
    print(f"\n=== (b) rule {m}: E3 natural alarms, method - slow fade over [alarm, alarm+50k) ===")
    print(f"alarms {len(b)} ({len(b)/10:.1f}/run, per-seed {b.groupby('seed').size().reindex(SEEDS, fill_value=0).tolist()}), "
          f"mean {b.eff.mean():.1f} ± {b.eff.std():.1f} per alarm, helped {(b.eff > 0).sum()}, hurt {(b.eff < 0).sum()}, "
          f"truncated windows {b.trunc.sum()}")
    print(f"sum over alarms per run {b.eff.sum()/10:.0f}; whole-run E3 deficit vs slow fade {deficit:.0f} "
          f"(per-seed SD {np.std([fade['e3'][s].sum() - r3[s].sum() for s in SEEDS], ddof=1):.0f})")
    # overlapping windows check
    b = b.sort_values("step")
    ov = sum((x.step.diff() < POST).sum() for _, x in b.groupby("seed"))
    print(f"alarm pairs on the same seed closer than 50k (windows overlap): {ov}")
    # cluster across seeds: chain alarms within 5k
    b["ev"] = (b.step.diff() > 5_000).cumsum()
    ev = b.groupby("ev").agg(start=("step", "min"), end=("step", "max"), n=("step", "size"),
                             seeds=("seed", "nunique"), mean_eff=("eff", "mean"))
    print("events (alarms chained within ±5k across seeds), n>=3 shown:")
    print(ev[ev.n >= 3].round(1).to_string(index=False))
    print(f"singletons/pairs: {(ev.n < 3).sum()} events, {ev[ev.n < 3].n.sum()} alarms, mean eff {b[b.ev.isin(ev[ev.n < 3].index)].eff.mean():.1f}")
