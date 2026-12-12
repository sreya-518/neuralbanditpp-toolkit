"""Per-seed metrics, seed-level summaries and paired tests for every result suite.

Usage: python scripts/summarize.py results/main results/reproduction ...
Writes per_seed_metrics.csv, summary.csv and paired_comparisons.csv into each suite.
Nothing here is entered by hand: every number in the paper comes from these files.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

OURS = 'leader'


def ci(values):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(.975, len(x) - 1) * stats.sem(x))


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    idx = np.where(ok)[0]; order = idx[np.argsort(p[idx])]; n = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, p[i] * (n - rank))); out[i] = running
    return out


def per_seed(root):
    rows = []
    for path in sorted(Path(root).glob('*__*__s*.npz')):
        with np.load(path) as z:
            r, g = z['rewards'], z['regrets'].astype(np.float64); T = len(r)
            env, method, seed = str(z['env']), str(z['method']), int(z['seed'])
        w = max(2000, T // 20)                  # post-change window: 2k synthetic, 50k for 1M rounds
        last = min(100000, T // 10) if T >= 100000 else min(2000, T)
        rows.append({'environment': env, 'method': method, 'seed': seed, 'horizon': T,
                     'reward': r.sum(), 'reward_rate': r.mean(), 'regret': g.sum(),
                     'early_regret': g[:max(2000, T // 20)].sum(),
                     'last_window_reward_rate': r[-last:].mean(),
                     'last100k_reward_rate': r[-min(100000, T):].mean(),
                     'post_change_reward_rate': r[T // 2:T // 2 + w].mean(),
                     'post_change_regret': g[T // 2:T // 2 + w].sum()})
    return pd.DataFrame(rows)


METRICS = ['reward', 'reward_rate', 'regret', 'early_regret', 'last_window_reward_rate',
           'last100k_reward_rate', 'post_change_reward_rate', 'post_change_regret']


def summarize(root):
    root = Path(root); df = per_seed(root)
    if df.empty:
        print(root, 'no runs'); return df
    df.to_csv(root / 'per_seed_metrics.csv', index=False)
    rows = []
    for (env, method), part in df.groupby(['environment', 'method']):
        row = {'environment': env, 'method': method, 'n': len(part)}
        for m in METRICS:
            row[m + '_mean'], row[m + '_ci95'] = ci(part[m])
        rows.append(row)
    pd.DataFrame(rows).to_csv(root / 'summary.csv', index=False)
    comps = []
    methods = set(df.method)
    leader = 'leader_ips' if 'leader_ips' in methods else OURS
    if leader in methods:
        for env, part in df.groupby('environment'):
            for metric in ['regret', 'last_window_reward_rate', 'post_change_regret']:
                pv = part.pivot(index='seed', columns='method', values=metric)
                for other in pv.columns:
                    if other == leader:
                        continue
                    delta = (pv[leader] - pv[other]).dropna()
                    mean, interval = ci(delta)
                    p = float(stats.ttest_1samp(delta, 0).pvalue) if len(delta) > 1 and np.std(delta) > 0 else np.nan
                    comps.append({'environment': env, 'metric': metric, 'comparison': f'{leader} - {other}',
                                  'n': len(delta), 'delta_mean': mean, 'delta_ci95': interval,
                                  'relative_change_pct': 100 * (pv.loc[delta.index, leader].mean() / pv.loc[delta.index, other].mean() - 1),
                                  'wins': int((delta < 0).sum() if 'regret' in metric else (delta > 0).sum()),
                                  'p_paired_t': p})
        paired = pd.DataFrame(comps)
        paired['p_holm'] = np.nan
        for metric, part in paired.groupby('metric'):   # Holm within metric family per suite
            paired.loc[part.index, 'p_holm'] = holm(part.p_paired_t.values)
        paired.to_csv(root / 'paired_comparisons.csv', index=False)
    return df


if __name__ == '__main__':
    for root in sys.argv[1:]:
        df = summarize(root)
        if not df.empty:
            s = df.groupby(['environment', 'method'])[['regret', 'last_window_reward_rate', 'post_change_reward_rate']].mean()
            print(f'== {root} ({len(df)} runs)'); print(s.round(4).to_string())
