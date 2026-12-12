"""Paper figures from saved per-round results (run scripts/summarize.py first)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
FIG = Path('paper/figures'); FIG.mkdir(parents=True, exist_ok=True)
LABEL = {'nb2': 'NB2, unweighted SGD', 'nb2_ips': 'NB2, conditional IPS', 'nb2_ips_marginal': 'NB2, marginal IPS',
         'nb1': 'NeuralBandit1', 'leader': 'DL-Committee', 'leader_nofade': 'Leader, slow forgetting',
         'rw_mean': 'Loss-weighted mean', 'rwua': 'Weighted mean + disagreement', 'ua': 'Uniform UA',
         'linucb': 'LinUCB', 'reset_linucb': 'Reset LinUCB', 'bootstrap_ts': 'Bootstrap TS',
         'diag_neuralucb': 'Diag. NeuralUCB', 'random': 'Random', 'nb2_cap': 'NB2, IPS cap 10'}
COLOR = {'leader': '#c44536', 'nb2': '#284b63', 'linucb': '#419d78', 'reset_linucb': '#7b6ba6',
         'nb2_ips': '#9aa5b1', 'nb2_ips_marginal': '#c9ced6', 'rw_mean': '#e2a03b', 'rwua': '#d6a2ad',
         'leader_nofade': '#f08a5d', 'diag_neuralucb': '#718c9b', 'bootstrap_ts': '#b8b08d'}
ENVS = ['stationary', 'abrupt', 'gradual']


def load(root, step):
    out = {}
    for p in sorted(Path(root).glob('*__*__s*.npz')):
        with np.load(p) as z:
            out.setdefault((str(z['env']), str(z['method'])), []).append((z['rewards'], z['regrets']))
    return out


def band(ax, x, ys, name):
    ys = np.asarray(ys); m = ys.mean(0)
    e = stats.t.ppf(.975, len(ys) - 1) * ys.std(0, ddof=1) / np.sqrt(len(ys)) if len(ys) > 1 else 0 * m
    ax.plot(x, m, color=COLOR.get(name), lw=1.4, label=LABEL.get(name, name))
    ax.fill_between(x, m - e, m + e, color=COLOR.get(name), alpha=.15, lw=0)


def legend(fig, axes, ncol=4):
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=ncol, frameon=False, fontsize=7.5)


# 1. Synthetic cumulative pseudo-regret.
runs = load('results/main', 1)
methods = ['nb2', 'leader', 'rwua', 'diag_neuralucb', 'linucb', 'reset_linucb']
fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
for ax, env in zip(axes, ENVS):
    for m in methods:
        rs = runs.get((env, m), [])
        if rs:
            T = len(rs[0][1]); idx = np.arange(99, T, 100)
            band(ax, idx + 1, [np.cumsum(g)[idx] for _, g in rs], m)
    ax.set_title(env.title()); ax.set_xlabel('Round'); ax.grid(alpha=.2)
    if env == 'abrupt': ax.axvline(6000, color='k', lw=.6, ls='--')
    if env == 'gradual': ax.axvspan(4000, 8000, color='gray', alpha=.08)
axes[0].set_ylabel('Cumulative pseudo-regret')
legend(fig, axes, 3); fig.tight_layout(rect=(0, .14, 1, 1)); fig.savefig(FIG / 'main_regret.pdf'); plt.close(fig)

# 2. Covertype million-round accuracy over time (non-overlapping 20k blocks).
rep = load('results/reproduction', 1); lit = load('results/reproduction_literal_ips', 1)
rep.update(lit)
B = 20000
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.04), sharey=True)
for ax, env in zip(axes, ['stationary', 'abrupt']):
    for m in ['nb2_ips', 'linucb', 'nb2', 'leader']:
        rs = rep[(env, m)]
        T = len(rs[0][0])
        x = (np.arange(T // B) + 1) * B
        band(ax, x, [100 * r[:T // B * B].reshape(-1, B).mean(1) for r, _ in rs], m)
    if env == 'stationary':
        ax.axhline(76, color='#284b63', lw=.8, ls=':')
    else:
        ax.axvline(500000, color='k', lw=.7, ls='--')
    ax.set_title('Stationary' if env == 'stationary' else 'One class rotation', fontsize=7.5)
    ax.set_xlim(0, 1000000)
    ax.set_xticks([0, 500000, 1000000], ['0', '0.5', '1'])
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=.2)
axes[0].set_ylabel('Accuracy (%)', fontsize=7)
axes[0].set_ylim(0, 86)
fig.subplots_adjust(left=.14, right=.975, top=.87, bottom=.40, wspace=.16)
fig.text(.55, .22, 'Round (millions)', ha='center', fontsize=7)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=6.2, frameon=False,
           handlelength=1.9, columnspacing=1.0, bbox_to_anchor=(.53, -.015))
fig.savefig(FIG / 'reproduction_accuracy.pdf')
plt.close(fig)

# 3. Synthetic component ablation (environment average within seed).
df = pd.read_csv('results/main/per_seed_metrics.csv')
g = df.groupby(['seed', 'method']).regret.mean().unstack()
order = ['nb2_ips', 'nb2', 'ua', 'rwua', 'rw_mean', 'leader_nofade', 'leader']
vals = [(g[m].mean(), stats.t.ppf(.975, len(g) - 1) * stats.sem(g[m])) for m in order]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.barh(range(len(order)), [v[0] for v in vals], xerr=[v[1] for v in vals], capsize=2,
        color=[COLOR.get(m, '#a6b8c2') for m in order])
ax.set_yticks(range(len(order)), [LABEL[m] for m in order], fontsize=7.5)
ax.set_xlabel('Mean regret (3 environments)'); ax.grid(axis='x', alpha=.2)
ax.set_xlim(1400, max(v[0] for v in vals) * 1.05)
fig.tight_layout(); fig.savefig(FIG / 'ablation_bars.pdf'); plt.close(fig)

# 4. Sensitivity: forgetting rate and committee size.
sp = Path('results/sensitivity/per_seed_metrics.csv')
if sp.exists():
    s = pd.read_csv(sp).groupby(['seed', 'method']).regret.mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0))
    rhos = [0.001, 0.003, 0.01, 0.03, 0.1]
    m = [s[f'rho_{r}'].mean() for r in rhos]; e = [stats.t.ppf(.975, len(s) - 1) * stats.sem(s[f'rho_{r}']) for r in rhos]
    axes[0].errorbar(range(5), m, yerr=e, marker='o', ms=3, color=COLOR['leader'], capsize=2)
    axes[0].set_xticks(range(5), ['.001', '.003', '.01', '.03', '.1'], fontsize=6.5); axes[0].set_xlabel(r'Forgetting rate $\rho$')
    axes[0].set_ylabel('Mean regret')
    sizes = [1, 3, 5, 9, 15]
    for prefix, name in [('members_', 'leader'), ('nb2_members_', 'nb2')]:
        cols = [f'{prefix}{k}' for k in sizes[:-1]] + [name]
        if name not in s.columns:
            s[name] = pd.read_csv('results/main/per_seed_metrics.csv').query('seed<10').groupby(['seed', 'method']).regret.mean().unstack()[name]
        axes[1].errorbar(range(5), [s[c].mean() for c in cols],
                         yerr=[stats.t.ppf(.975, len(s) - 1) * stats.sem(s[c]) for c in cols],
                         marker='o', ms=3, color=COLOR[name], capsize=2, label='DL-Committee' if name == 'leader' else 'NB2')
    axes[1].set_xticks(range(5), sizes); axes[1].set_xlabel('Committee size $M$'); axes[1].legend(fontsize=6, frameon=False)
    for a in axes: a.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(FIG / 'sensitivity.pdf'); plt.close(fig)
print('figures written to', FIG)
