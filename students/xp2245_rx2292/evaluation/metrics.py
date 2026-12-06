"""Metrics and tables. All metrics are computed per seed, then reported as mean +/- std over seeds.

| Metric               | Definition                                                                  |
|----------------------|-----------------------------------------------------------------------------|
| last-100k accuracy   | mean reward over the final 100,000 rounds (the paper's classification rate) |
| cumulative regret    | sum_t (0.93 - r_t): reward lost vs the paper's 93%-accurate offline model    |
| overall accuracy     | mean reward over the whole run                                              |
| rounds to 60%        | first round where the 10,000-round moving accuracy reaches 60% (speed)      |
| recovery rounds      | after a drift, rounds until the moving accuracy is back within 2 points of  |
|                      | its level just before the drift (averaged over drifts)                      |
| drifts not recovered | drifts after which that level is never reached before the next drift        |
"""
import numpy as np
import pandas as pd

ORACLE_ACCURACY = 0.93                 # the paper's offline reference model (regret comparator)
LAST_WINDOW = 100_000
SMOOTH_WINDOW = 10_000
TARGET_ACCURACY = 0.60
MAJORITY_ACCURACY = 283_301 / 581_012  # always predicting the most frequent class: 48.8%
RANDOM_ACCURACY = 1 / 7                # uniform random action: 14.3%


def moving_average(x, window=SMOOTH_WINDOW):
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    out = np.full(len(x), np.nan)
    out[window - 1:] = (c[window:] - c[:-window]) / window
    return out


def rounds_to_target(rewards, target=TARGET_ACCURACY):
    hit = np.flatnonzero(moving_average(rewards) >= target)
    return float(hit[0] + 1) if len(hit) else np.nan


def recovery_rounds(rewards, drift_interval, tolerance=0.02):
    """Rounds to recover after each drift (NaN = never recovered before the next drift)."""
    smooth, times = moving_average(rewards), []
    for d in range(drift_interval, len(rewards), drift_interval):
        before = rewards[max(0, d - 50_000):d].mean()
        after = smooth[d + SMOOTH_WINDOW - 1:min(len(rewards), d + drift_interval)]
        hit = np.flatnonzero(after >= before - tolerance)
        times.append(hit[0] + SMOOTH_WINDOW if len(hit) else np.nan)
    return np.array(times, dtype=float)


def run_metrics(rewards, drift_interval=None):
    m = {"last_100k": rewards[-LAST_WINDOW:].mean(),
         "overall": rewards.mean(),
         "regret": ORACLE_ACCURACY * len(rewards) - rewards.sum(),
         "rounds_to_60": rounds_to_target(rewards)}
    if drift_interval:
        rec = recovery_rounds(rewards, drift_interval)
        m["recovery"] = np.nanmean(rec) if np.isfinite(rec).any() else np.nan
        m["not_recovered"] = int(np.isnan(rec).sum())
    return m


def pm(values, fmt="{:.1%}"):
    """'mean ± std' over seeds, ignoring seeds where the value is undefined."""
    values = np.asarray(values, dtype=float)
    ok = values[np.isfinite(values)]
    if len(ok) == 0:
        return "—"
    s = fmt.format(ok.mean())
    if len(ok) > 1:
        s += " ± " + fmt.format(ok.std()).lstrip("+")
    if len(ok) < len(values):
        s += f" ({len(ok)}/{len(values)} seeds)"
    return s


def summarize(runs_by_method, drift_interval=None, paper=None):
    """runs_by_method: {display name: list of reward arrays (one per seed)}.
    Returns (table, per-method metrics) with mean ± std over seeds."""
    table, metrics = [], {}
    for name, curves in runs_by_method.items():
        if not curves:
            continue
        ms = [run_metrics(c, drift_interval) for c in curves]
        metrics[name] = ms
        get = lambda k: [m[k] for m in ms]
        row = {"method": name}
        if paper is not None:
            row["paper (last 100k)"] = paper.get(name, "—")
        row.update({"last-100k accuracy": pm(get("last_100k")),
                    "overall accuracy": pm(get("overall")),
                    "cumulative regret": pm(get("regret"), "{:,.0f}"),
                    "rounds to 60%": pm(get("rounds_to_60"), "{:,.0f}")})
        if drift_interval:
            row["recovery rounds"] = pm(get("recovery"), "{:,.0f}")
            row["drifts not recovered"] = int(np.sum(get("not_recovered")))
        row["seeds"] = len(curves)
        table.append(row)
    if not table:                      # no runs found: return an empty table instead of failing
        return pd.DataFrame(), metrics
    return pd.DataFrame(table).set_index("method"), metrics


def paired_table(metrics, baseline="SGD (baseline)"):
    """Change vs the baseline on the same seeds (same data streams). metrics: from summarize()."""
    if baseline not in metrics:
        return pd.DataFrame()
    base = metrics[baseline]
    rows = []
    for name, ms in metrics.items():
        if name == baseline or len(ms) != len(base):
            continue
        d_acc = np.array([m["last_100k"] - b["last_100k"] for m, b in zip(ms, base)]) * 100
        d_reg = np.array([(m["regret"] - b["regret"]) / b["regret"] for m, b in zip(ms, base)]) * 100
        rows.append({"method": name,
                     "Δ last-100k accuracy (points)": f"{d_acc.mean():+.1f} ± {d_acc.std():.1f}",
                     "Δ cumulative regret (%)": f"{d_reg.mean():+.1f} ± {d_reg.std():.1f}",
                     "seeds improved (accuracy)": f"{int((d_acc > 0).sum())}/{len(ms)}",
                     "seeds improved (regret)": f"{int((d_reg < 0).sum())}/{len(ms)}"})
    return pd.DataFrame(rows).set_index("method")


def per_drift_table(runs_by_method, drift_interval):
    """For each drift: accuracy dip right after it (points) and rounds to recover."""
    rows = []
    for name, curves in runs_by_method.items():
        n = len(curves[0])
        for k, t in enumerate(range(drift_interval, n, drift_interval), start=1):
            dips, recs = [], []
            for c in curves:
                before = c[t - 50_000:t].mean()
                dips.append((before - np.nanmin(moving_average(c)[t + SMOOTH_WINDOW - 1:t + 100_000])) * 100)
                recs.append(recovery_rounds(c, drift_interval)[k - 1])
            rows.append({"method": name, "drift": k, "dip (points)": pm(dips, "{:.1f}"),
                         "recovery rounds": pm(recs, "{:,.0f}")})
    return pd.DataFrame(rows).set_index(["method", "drift"])


def checkpoint_table(runs_by_method, checkpoints):
    """Cumulative regret at fixed rounds (how fast each method learns, not only where it ends)."""
    rows = []
    for name, curves in runs_by_method.items():
        row = {"method": name}
        for cp in checkpoints:
            row[f"regret @ {cp // 1000:,}k"] = pm([ORACLE_ACCURACY * cp - c[:cp].sum() for c in curves], "{:,.0f}")
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def to_latex(df, caption, label):
    """A booktabs LaTeX table (for the ACM template), with no extra dependencies."""
    esc = lambda s: (str(s).replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("&", "\\&")
                     .replace("_", "\\_").replace("±", "$\\pm$").replace("λ", "$\\lambda$").replace("Δ", "$\\Delta$")
                     .replace("×", "$\\times$").replace("#", "\\#").replace("†", "$^\\dagger$"))
    df = df.reset_index()
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{l" + "r" * (len(df.columns) - 1) + "}", "\\toprule",
             " & ".join(esc(c) for c in df.columns) + " \\\\", "\\midrule"]
    lines += [" & ".join(esc(v) for v in row) + " \\\\" for row in df.itertuples(index=False)]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines)
