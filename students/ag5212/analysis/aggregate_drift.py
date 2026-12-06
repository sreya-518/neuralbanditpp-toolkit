"""Non-stationary (drift) results: tables, paired comparisons and figure (paper, Tables 4 and 6).

    python analysis/aggregate_drift.py                                   # results/drift
    python analysis/aggregate_drift.py results/update_rules/drift_ruleB

Labels rotate every 500k steps (rotations at 0.5M, 1M, 1.5M, 2M). Writes, in the folder:
  results_table_drift.md       reproduction agents (Table 4) and extension agents (Table 6)
  regret_drift.pdf / .png      cumulative regret (top) and accuracy per 10k steps (bottom)
Columns: last-100k accuracy, regret at 2.5M, mean accuracy in the 100k steps after each
rotation, median recovery time and rotations not recovered (definition in metrics.py).
Agents whose files are missing are skipped.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, no Tk needed
import matplotlib.pyplot as plt
from metrics import ROOT, REF, SEEDS, N_STEPS, SWITCHES, recovery_steps

# file prefix: (label, colour, line style, plotted)
REPRODUCTION = {
    'nb2':       ('NB2',       '#2a78d6', '-',  True),
    'nb3':       ('NB3',       '#eb6834', '-',  True),
    'banditron': ('Banditron', '#e87ba4', '-.', True),
    'linucb':    ('LinUCB',    '#eda100', ':',  True),
    'cts':       ('CTS',       '#1baf7a', '--', True),
    'random':    ('Random',    '#008300', '-',  True),
}
EXTENSION = {
    'ensce_g0.005_lr1':   ('Ens-CE (NeuralBandit++)',         '#5b3cc4', '-', True),
    'ensce_g0.005_lr0.1': ('Ens-CE, lr 0.1',                  None, None, False),
    'nb2':                ('NB2',                             None, None, False),
    'nb1ce_g0_lr0.1':     ('Single NB1, cross-entropy (lr 0.1)', None, None, False),
    'nb1g0_h100_lr1':     ('Single NB1 (squared error)',      None, None, False),
    'boot_avg_p1':        ('Ens-SE',                          None, None, False),
    'boot_avg_p1_g0.005': ('Ens-SE + gamma = 0.005',          None, None, False),
    'nb3':                ('NB3',                             None, None, False),
    'nucb_nu0.01_lam1.0': ('Neural UCB (nu = 0.01, lambda = 1)', None, None, False),
}
EVERY = 10_000                     # plotting window
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e6e5e0'


def results_folder(default):
    if len(sys.argv) < 2:
        return ROOT / default
    p = Path(sys.argv[1])
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.is_dir():
        sys.exit(f'No such results folder: {sys.argv[1]}')
    return p.resolve()


RES = results_folder('results/drift')
cache = {}


def summary(name):
    """Per-agent metrics over seeds 0-9, or None if any seed is missing."""
    if name in cache:
        return cache[name]
    files = [RES / f'{name}_seed{s}.npy' for s in SEEDS]
    if not all(f.exists() for f in files):
        cache[name] = None
        return None
    runs = np.stack([np.load(f).astype(np.float64) for f in files])
    rec = [recovery_steps(r, s) for r in runs for s in SWITCHES]
    ok = [x for x in rec if x is not None]
    cache[name] = dict(
        last=runs[:, -100_000:].mean(axis=1),
        regret=np.cumsum(REF - runs, axis=1)[:, EVERY - 1::EVERY],                   # seeds x 250
        windows=runs.reshape(len(SEEDS), -1, EVERY).mean(axis=2),                    # seeds x 250
        after=np.mean([runs[:, s:s + 100_000].mean() for s in SWITCHES]),
        median=np.median(ok) if ok else None,
        not_rec=len(rec) - len(ok), cases=len(rec))
    return cache[name]


def table(agents, title, ddof):
    rows = []
    for name, (label, *_) in agents.items():
        m = summary(name)
        if m is None:
            print(f'skipping {name}: files missing in {RES}')
            continue
        reg = m['regret'][:, -1]
        med = '–' if m['median'] is None else f"{m['median'] / 1e3:.0f}k"
        rows.append(f"| {label} | {100 * m['last'].mean():.1f}% ± {100 * m['last'].std(ddof=ddof):.1f} "
                    f"| {reg.mean() / 1e3:,.0f}k ± {reg.std(ddof=ddof) / 1e3:,.0f}k | {100 * m['after']:.1f}% "
                    f"| {med} | {m['not_rec']}/{m['cases']} |")
    if not rows:
        return ''
    head = ['| Algorithm | Acc. last 100k | Regret at 2.5M | Acc. in 100k after rotations '
            '| Median recovery | Not recovered |', '|---|---|---|---|---|---|']
    return '\n'.join([f'### {title}', ''] + head + rows)


parts = [table(REPRODUCTION, 'Reproduction agents (paper, Table 4)', ddof=1),
         table(EXTENSION, 'NeuralBandit++ and extension agents (paper, Table 6)', ddof=1)]
text = '\n\n'.join(p for p in parts if p)
if not text:
    sys.exit(f'No complete agents in {RES}')
text += ('\n\nTen seeds, mean ± sample std (ddof=1). Recovery: steps until the 10k-step moving accuracy is back to '
         '90% of its level in the 10k steps before the rotation; median over recovered cases; '
         'not recovered = not before the next rotation or the end (4 rotations x 10 seeds).\n')
print(text)
(RES / 'results_table_drift.md').write_text(text, encoding='utf-8')


# ---------- paired comparisons (same seed = same start row) ----------
def paired(a, b):
    ma, mb = summary(a), summary(b)
    if ma is None or mb is None:
        return
    da = ma['last'] - mb['last']
    dr = ma['regret'][:, -1] - mb['regret'][:, -1]
    n = len(SEEDS)
    print(f'{a} - {b}: accuracy {100 * da.mean():+.2f} pts ({(da > 0).sum()}/{n} seeds higher), '
          f'regret {dr.mean() / 1e3:+,.0f}k ({dr.mean() / mb["regret"][:, -1].mean():+.1%}; '
          f'{(dr < 0).sum()}/{n} seeds lower)')


print()
for a, b in [('nb2', 'nb3'), ('banditron', 'linucb'), ('nb2', 'banditron'), ('nb3', 'banditron'),
             ('ensce_g0.005_lr1', 'nb2'), ('ensce_g0.005_lr1', 'nb3'), ('ensce_g0.005_lr1', 'nucb_nu0.01_lam1.0'),
             ('ensce_g0.005_lr1', 'boot_avg_p1'), ('boot_avg_p1', 'nb2')]:
    paired(a, b)

# ---------- figure: regret (top) and windowed accuracy (bottom) ----------
plotted = {n: v for n, v in {**REPRODUCTION, **EXTENSION}.items() if v[3] and summary(n) is not None}
steps = np.arange(EVERY, N_STEPS + 1, EVERY) / 1e6
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True, gridspec_kw={'height_ratios': [1.1, 1]})
for name, (label, color, style, _) in plotted.items():
    m = summary(name)
    mean = m['regret'].mean(axis=0) / 1e3
    sd = m['regret'].std(axis=0, ddof=1) / 1e3
    ax1.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
    ax1.plot(steps, mean, color=color, linestyle=style, linewidth=2, label=label)
    ax2.plot(steps, m['windows'].mean(axis=0), color=color, linestyle=style, linewidth=1.6)

ends = sorted((summary(n)['regret'].mean(axis=0)[-1] / 1e3, v[0]) for n, v in plotted.items())
gap, last_y = 0.045 * ends[-1][0], None
for y, label in ends:                         # direct labels, nudged apart
    if last_y is not None and y - last_y < gap:
        y = last_y + gap
    ax1.annotate(label, xy=(steps[-1], y), xytext=(6, 0), textcoords='offset points',
                 va='center', fontsize=8, color=INK, annotation_clip=False)
    last_y = y

for ax in (ax1, ax2):
    for D in SWITCHES:
        ax.axvline(D / 1e6, color=MUTED, linestyle=(0, (3, 3)), linewidth=0.8)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
ax1.set_ylabel('Cumulative regret (thousands)', color=INK)
ax1.set_ylim(0, None)
ax1.legend(frameon=False, fontsize=8, loc='upper left')
ax2.set_ylabel('Accuracy per 10k steps', color=INK)
ax2.set_ylim(0, 1)
ax2.set_xlabel('Steps (millions); dashed lines mark label rotations', color=INK)
ax2.set_xlim(0, 2.5)
fig.subplots_adjust(right=0.78, hspace=0.12)
fig.savefig(RES / 'regret_drift.pdf', bbox_inches='tight')
fig.savefig(RES / 'regret_drift.png', dpi=200, bbox_inches='tight')
print('\nSaved results_table_drift.md, regret_drift.pdf and .png in', RES)
