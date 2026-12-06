"""LaTeX (booktabs) versions of the paper's Tables 5 and 6, computed from the saved results.

    python analysis/latex_tables.py

Writes results/latex/table5.tex and results/latex/table6.tex and prints both.
Mean ± sample standard deviation (ddof = 1) over seeds 0-9. Needs \\usepackage{booktabs}.
"""
import numpy as np
from metrics import RESULTS, REF, SEEDS, SWITCHES, recovery_steps

OUT = RESULTS / 'latex'

TABLE5 = [  # (file name, folder, LaTeX label, bold the label)
    ('boot_avg_p1',        'extension',  r'Ens-SE (squared error, $\gamma = 0$)', False),
    ('boot_avg',           'extension',  r'Ensemble, bootstrapped ($p = 0.8$)', False),
    ('ensce_g0.005_lr1',   'extension',  r'Ens-CE (main, cross-entropy, $\gamma = 0.005$)', True),
    ('nucb_nu0.01_lam1.0', 'extension',  r'Neural UCB', False),
    ('nb1g0_h100_lr1',     'extension',  r'Single NB1 ($\gamma = 0$)', False),
    ('nts_nu0.01_lam0.1',  'extension',  r'Neural TS', False),
    ('nb1ce_g0_lr0.1',     'extension',  r'Single NB1, cross-entropy (lr 0.1)', False),
    ('nb2',                'stationary', r'NB2', False),
]
TABLE6 = [
    ('ensce_g0.005_lr1',   r'Ens-CE (main)', True),
    ('ensce_g0.005_lr0.1', r'Ens-CE, lr 0.1', False),
    ('nb2',                r'NB2', False),
    ('nb1ce_g0_lr0.1',     r'Single NB1, cross-entropy (lr 0.1)', False),
    ('nb1g0_h100_lr1',     r'Single NB1 (squared error)', False),
    ('boot_avg_p1',        r'Ens-SE', False),
    ('boot_avg_p1_g0.005', r'Ens-SE + $\gamma = 0.005$', False),
    ('nb3',                r'NB3', False),
    ('nucb_nu0.01_lam1.0', r'Neural UCB ($\nu = 0.01$, $\lambda = 1$)', False),
]


def runs(folder, name):
    return np.stack([np.load(RESULTS / folder / f'{name}_seed{s}.npy').astype(np.float64) for s in SEEDS])


def bf(s, on):
    return rf'\textbf{{{s}}}' if on else s


def table5():
    data = {n: runs(f, n) for n, f, _, _ in TABLE5}
    regret = {n: (REF - r).sum(axis=1) for n, r in data.items()}
    acc = {n: 100 * r[:, -100_000:].mean(axis=1) for n, r in data.items()}
    nb2 = regret['nb2'].mean()
    best_reg = min(regret, key=lambda n: regret[n].mean())
    best_acc = max(acc, key=lambda n: acc[n].mean())
    rows = []
    for n, _, label, bold in TABLE5:
        reg = bf(f"{regret[n].mean():,.0f} $\\pm$ {regret[n].std(ddof=1):,.0f}", n == best_reg)
        a = bf(f"{acc[n].mean():.1f}\\% $\\pm$ {acc[n].std(ddof=1):.1f}", n == best_acc)
        delta = '--' if n == 'nb2' else f"$-${abs(regret[n].mean() / nb2 - 1) * 100:.1f}\\%" \
            if regret[n].mean() < nb2 else f"+{(regret[n].mean() / nb2 - 1) * 100:.1f}\\%"
        rows.append(f"{bf(label, bold)} & {reg} & {delta} & {a} \\\\")
    return '\n'.join([
        r'\begin{table}[t]', r'\centering',
        r'\caption{Stationary Cover Type, 2.5M rounds, seeds 0--9 (mean $\pm$ sample std). '
        r'$\Delta$ is the change in regret relative to NB2.}',
        r'\label{tab:stationary-extension}', r'\small',
        r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
        r'Method & Regret at 2.5M & $\Delta$ vs NB2 & Acc.\ last 100k \\', r'\midrule',
        *rows, r'\bottomrule', r'\end{tabular}', r'\end{table}'])


def table6():
    rows = []
    for n, label, bold in TABLE6:
        r = runs('drift', n)
        reg = (REF - r).sum(axis=1)
        acc = 100 * r[:, -100_000:].mean()
        after = 100 * np.mean([r[:, s:s + 100_000].mean() for s in SWITCHES])
        rec = [recovery_steps(x, s) for x in r for s in SWITCHES]
        ok = [t for t in rec if t is not None]
        med = f"{np.median(ok) / 1e3:.0f}k" if ok else '--'
        cells = [f"{reg.mean():,.0f} $\\pm$ {reg.std(ddof=1):,.0f}", f"{acc:.1f}\\%", f"{after:.1f}\\%",
                 med, f"{len(rec) - len(ok)}/{len(rec)}"]
        rows.append(' & '.join([bf(label, bold)] + [bf(c, bold) for c in cells]) + r' \\')
    return '\n'.join([
        r'\begin{table*}[t]', r'\centering',
        r'\caption{Cover Type with labels rotated every 500k rounds, 2.5M rounds, seeds 0--9 '
        r'(regret: mean $\pm$ sample std). Recovery: rounds until the 10k-round moving accuracy is back '
        r'to 90\% of its level before the rotation; median over recovered cases; '
        r'not recovered out of 4 rotations $\times$ 10 seeds.}',
        r'\label{tab:drift-extension}', r'\small',
        r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
        r'Method & Regret at 2.5M & Acc.\ last 100k & Acc.\ in 100k after rotations '
        r'& Median recovery & Not recovered \\', r'\midrule',
        *rows, r'\bottomrule', r'\end{tabular}', r'\end{table*}'])


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for name, tex in [('table5.tex', table5()), ('table6.tex', table6())]:
        (OUT / name).write_text(tex + '\n', encoding='utf-8')
        print(f'% ---- {name}\n{tex}\n')
    print(f'Wrote {OUT / "table5.tex"} and {OUT / "table6.tex"}')
