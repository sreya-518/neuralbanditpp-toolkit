"""Update-rule table: regret and accuracy under rules A, B and C (paper, Table 3).

    python analysis/update_rule_table.py

Reads
  rule A                 results/stationary, results/drift, results/single_models
  rules B, C             results/update_rules/<stationary|drift>_rule<B|C>,
                         results/update_rules/singles_rule<B|C>
and writes results/update_rules/update_rule_table.md and .tex.
Works with partial results: missing cells print as "–".
"""
import sys
from pathlib import Path
import numpy as np
import metrics  # noqa: F401  (utf-8 console output)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'
U = R / 'update_rules'
SEEDS = range(10)
SIZES, LRS = [1, 5, 25, 50, 100], [0.01, 0.1, 1]
RULES = ['A', 'B', 'C']
HEAD = ['Setting', 'Rule A', 'Rule B (weight ≤ 10)', 'Rule C (weight 1)']

FOLDERS = {
    ('A', 'stationary'): [R / 'stationary'],
    ('A', 'drift'): [R / 'drift'],
    ('B', 'stationary'): [U / 'stationary_ruleB'],
    ('B', 'drift'): [U / 'drift_ruleB'],
    ('C', 'stationary'): [U / 'stationary_ruleC'],
    ('C', 'drift'): [U / 'drift_ruleC'],
}
SINGLES = {'A': R / 'single_models', 'B': U / 'singles_ruleB', 'C': U / 'singles_ruleC'}


def find(folders, name, seed):
    for f in folders:
        cand = f / f'{name}_seed{seed}.npy'
        if cand.exists():
            return cand
    return None


def load(path):
    r = np.load(path).astype(np.float64)
    return (0.93 - r).sum(), r[-100_000:].mean()


def k(x):
    return f'{x / 1e3:,.0f}k'


def seeds_of(rule, setting, name, seeds):
    out = {}
    for s in seeds:
        p = find(FOLDERS.get((rule, setting), []), name, s)
        if p:
            out[s] = load(p)
    return out


rows = []
for name, label in [('nb2', 'NB2'), ('nb3', 'NB3')]:
    # seed 0, stationary, all rules
    cells = []
    for rule in RULES:
        v = seeds_of(rule, 'stationary', name, [0]).get(0)
        cells.append('–' if v is None else f'{k(v[0])} ({100 * v[1]:.1f}%)')
    rows.append([f'{label}, stationary, seed 0'] + cells)

for setting in ['stationary', 'drift']:
    for name, label in [('nb2', 'NB2'), ('nb3', 'NB3')]:
        base = seeds_of('A', setting, name, SEEDS)
        cells = []
        for rule in RULES:
            d = seeds_of(rule, setting, name, SEEDS)
            if len(d) < 10:
                cells.append('–' if not d else f'{len(d)}/10 seeds done')
                continue
            g = np.array([d[s][0] for s in SEEDS]); a = np.array([d[s][1] for s in SEEDS])
            c = f'{k(g.mean())} ± {k(g.std(ddof=1))} ({100 * a.mean():.1f}%)'
            n_col = int((a < 0.2).sum())
            if n_col:
                c += f'; {n_col}/10 collapsed'
            if rule != 'A' and len(base) == 10:
                worse = sum(d[s][0] > base[s][0] for s in SEEDS)
                c += f'; higher regret than A on {worse}/10 seeds'
            cells.append(c)
        rows.append([f'{label}, {setting}, 10 seeds'] + cells)

# 15 single models, seed 0
cells, missing = [], {}
for rule in RULES:
    if rule not in SINGLES:
        cells.append('–')
        continue
    found = [(C, lr) + load(p) for C in SIZES for lr in LRS
             if (p := find([SINGLES[rule]], f'nb1_h{C}_lr{lr}', 0))]
    if len(found) < 15:
        cells.append('–')
        missing[rule] = len(found)
        continue
    g = [f[2] for f in found]
    best = min(found, key=lambda f: f[2])
    cells.append(f'{k(min(g))}–{k(max(g))} (best C={best[0]}, lr {best[1]})')
rows.append(['15 single models, stationary, seed 0'] + cells)

md = ['| ' + ' | '.join(HEAD) + ' |', '|' + '---|' * len(HEAD)] + ['| ' + ' | '.join(r) + ' |' for r in rows]
note = ('Cells: cumulative regret at 2.5M steps (mean last-100k accuracy in brackets). 10-seed cells: '
        'mean ± sample std (ddof=1); collapsed = last-100k accuracy < 20%; "higher regret than A" '
        'compares the same seed (same start row).')

checks = []
if missing:
    for rule, n in missing.items():
        folder = SINGLES[rule]
        names = sorted(p.name for p in folder.glob('nb1_*.npy'))[:5] if folder.exists() else []
        checks.append(f'- Single models, rule {rule}: {n}/15 files found in {folder.relative_to(ROOT)} '
                      f'(examples present: {names or "none"})')

text = '\n'.join(md) + '\n\n' + note + '\n'
if checks:
    text += '\nMissing files:\n' + '\n'.join(checks) + '\n'
print(text)
(U / 'update_rule_table.md').write_text(text, encoding='utf-8')


def tex(s):
    return (s.replace('%', r'\%').replace('±', r'$\pm$').replace('≤', r'$\le$')
             .replace('–', '--').replace('_', r'\_'))


t = [r'\begin{table*}[t]',
     r'\caption{Cumulative regret at 2.5M rounds by update rule (mean last-100k accuracy in brackets). '
     r'Ten-seed cells: mean $\pm$ sample std; collapsed: last-100k accuracy below 20\%; '
     r'``higher regret than A'' compares paired seeds.}',
     r'\label{tab:rules-regret}', r'\small', r'\resizebox{\textwidth}{!}{%',
     r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', ' & '.join(tex(h) for h in HEAD) + r' \\', r'\midrule']
t += [' & '.join(tex(c) for c in r) + r' \\' for r in rows]
t += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
(U / 'update_rule_table.tex').write_text('\n'.join(t) + '\n', encoding='utf-8')
print('Wrote results/update_rules/update_rule_table.md and .tex')
