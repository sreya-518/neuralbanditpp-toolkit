"""Stationary results: table, paired comparisons and regret figure.

    python analysis/aggregate.py                                          # results/stationary (Table 2)
    python analysis/aggregate.py results/update_rules/stationary_ruleB   # any folder of <agent>_seed<k>.npy

Agents whose reward files are missing from the folder are skipped, and so are
paired comparisons that involve them.
"""
import sys
import numpy as np
import metrics  # noqa: F401  (utf-8 console output)
from pathlib import Path
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, no Tk needed
import matplotlib.pyplot as plt

# file prefix: (label, color, line style). Colours are fixed per algorithm.
AGENTS = {
    'nb2':       ('NeuralBandit2', '#2a78d6', '-'),
    'nb3':       ('NeuralBandit3', '#eb6834', '-'),
    'cts':       ('CTS',           '#1baf7a', '--'),
    'linucb':    ('LinUCB',        '#eda100', ':'),
    'banditron': ('Banditron',     '#e87ba4', '-.'),
    'random':    ('Random',        '#008300', '-'),
}
SEEDS = range(10)
ROOT = Path(__file__).resolve().parents[1]
REF = 0.93          # constant regret reference (decision 2)
EVERY = 10_000      # plot one point per 10,000 steps
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e6e5e0'


def results_folder(default):
    """Folder from the command line (relative to the current folder or the repo root)."""
    if len(sys.argv) < 2:
        return ROOT / default
    p = Path(sys.argv[1])
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.is_dir():
        sys.exit(f'No such results folder: {sys.argv[1]}')
    return p.resolve()


def load(name):
    """All seeds of one agent as a (seeds, steps) array, or None if any file is missing."""
    files = [RES / f'{name}_seed{s}.npy' for s in SEEDS]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        print(f'skipping {name}: {len(missing)} of {len(files)} files missing')
        return None
    return np.stack([np.load(f).astype(np.float64) for f in files])


RES = results_folder('results/stationary')
curves, acc_last, acc_mean, final_regret = {}, {}, {}, {}

for name in AGENTS:
    runs = load(name)
    if runs is None:
        continue
    regret = np.cumsum(REF - runs, axis=1)[:, EVERY - 1::EVERY]    # 10 x 250
    curves[name] = regret
    acc_last[name] = runs[:, -100_000:].mean(axis=1)
    acc_mean[name] = runs.mean(axis=1)
    final_regret[name] = regret[:, -1]
    del runs

present = [n for n in AGENTS if n in curves]
if not present:
    sys.exit(f'No complete agents in {RES}')

# ---------- table ----------
lines = ['| Algorithm | Accuracy, last 100k | Accuracy, whole run | Regret at 2.5M |',
         '|---|---|---|---|']
for name in present:
    label = AGENTS[name][0]
    a, m, r = acc_last[name], acc_mean[name], final_regret[name]
    lines.append(f'| {label} | {100*a.mean():.1f}% ± {100*a.std(ddof=1):.1f} '
                 f'| {100*m.mean():.1f}% ± {100*m.std(ddof=1):.1f} '
                 f'| {r.mean()/1e3:,.0f}k ± {r.std(ddof=1)/1e3:,.0f}k |')
table = '\n'.join(lines)
print(table)
with open(RES / 'results_table.md', 'w', encoding='utf-8') as f:
    f.write(table + '\n')

# ---------- paired comparisons (same start row per seed) ----------
def paired(a, b):
    if a not in curves or b not in curves:
        return
    da = acc_last[a] - acc_last[b]
    dr = final_regret[a] - final_regret[b]
    print(f'{a} - {b}: accuracy {100*da.mean():+.2f} pts ({(da > 0).sum()}/{len(SEEDS)} seeds higher), '
          f'regret {dr.mean()/1e3:+,.0f}k ({(dr < 0).sum()}/{len(SEEDS)} seeds lower)')

print()
paired('nb3', 'cts')
paired('nb3', 'linucb')
paired('nb2', 'nb3')
paired('cts', 'linucb')

# ---------- figure ----------
steps = np.arange(EVERY, 2_500_001, EVERY) / 1e6      # millions
fig, ax = plt.subplots(figsize=(7, 3.4))

for name in present:
    label, color, style = AGENTS[name]
    mean = curves[name].mean(axis=0) / 1e3
    sd = curves[name].std(axis=0, ddof=1) / 1e3
    ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
    ax.plot(steps, mean, color=color, linestyle=style, linewidth=2, label=label)

# direct labels at the line ends, nudged apart where they would collide
ends = sorted(((curves[n].mean(axis=0)[-1] / 1e3, AGENTS[n][0]) for n in present))
ymax = max(e[0] for e in ends)
gap, last_y = 0.045 * ymax, None
for y, label in ends:
    if last_y is not None and y - last_y < gap:
        y = last_y + gap
    ax.annotate(label, xy=(steps[-1], y), xytext=(6, 0), textcoords='offset points',
                va='center', fontsize=8, color=INK, annotation_clip=False)
    last_y = y

ax.set_xlim(0, 2.5)
ax.set_ylim(0, None)
ax.set_xlabel('Steps (millions)', color=INK)
ax.set_ylabel('Cumulative regret (thousands)', color=INK)
ax.grid(axis='y', color=GRID, linewidth=0.6)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
for side in ('left', 'bottom'):
    ax.spines[side].set_color(MUTED)
ax.tick_params(colors=MUTED, labelsize=8)
ax.legend(frameon=False, fontsize=8, loc='upper left')
fig.subplots_adjust(right=0.82)

fig.savefig(RES / 'regret_stationary.pdf', bbox_inches='tight')
fig.savefig(RES / 'regret_stationary.png', dpi=200, bbox_inches='tight')
print('\nSaved results_table.md, regret_stationary.pdf and .png in', RES)
