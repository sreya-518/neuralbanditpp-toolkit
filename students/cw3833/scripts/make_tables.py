"""Write paper/auto_results.tex and LaTeX tables from summary CSVs (no hand-entered numbers)."""
from pathlib import Path
import pandas as pd

P = Path('paper'); R = Path('results')
S = lambda suite: pd.read_csv(R / suite / 'summary.csv').set_index(['environment', 'method'])
PC = lambda suite: pd.read_csv(R / suite / 'paired_comparisons.csv')
macros = {}


def pick(df, env, metric, other):
    return df[(df.environment == env) & (df.metric == metric) & (df.comparison == f'leader - {other}')].iloc[0]


def mac(name, value):
    macros[name] = value


def pct(row, metric, digits=1):
    return f'{100 * row[metric + "_mean"]:.{digits}f}'


def pm(row, metric, scale=100, digits=1):
    return f'${scale * row[metric + "_mean"]:.{digits}f} \\pm {scale * row[metric + "_ci95"]:.{digits}f}$'


def fmt_p(p):
    return '$<$0.001' if p < 1e-3 else f'$=${p:.3f}'


# ---------- Synthetic main suite ----------
main = S('main'); pmain = PC('main')
for env, tag in [('stationary', 'Stat'), ('abrupt', 'Abr'), ('gradual', 'Grad')]:
    for other, otag in [('nb2', 'NB'), ('rw_mean', 'Mean'), ('rwua', 'Bonus'), ('linucb', 'Lin'), ('leader_nofade', 'NoFade')]:
        row = pick(pmain, env, 'regret', other)
        mac(f'Syn{tag}Vs{otag}', f'{-row.relative_change_pct:.1f}')
        mac(f'Syn{tag}Vs{otag}P', fmt_p(row.p_holm))
        mac(f'Syn{tag}Vs{otag}Wins', f'{row.wins}')
labels = {'random': 'Random', 'nb1': 'NeuralBandit1', 'nb2_ips': 'NB2, conditional IPS',
          'nb2': 'NB2, unweighted SGD', 'ua': 'Uniform UA ($\\beta{=}1$)',
          'rwua': 'Weighted mean + disagreement', 'rw_mean': 'Loss-weighted mean',
          'bootstrap_ts': 'Bootstrap TS', 'diag_neuralucb': 'Online diag. NeuralUCB',
          'leader_nofade': 'Leader, slow forgetting', 'leader': '\\textbf{\\ours{} (ours)}',
          'linucb': 'LinUCB', 'reset_linucb': 'Periodic-reset LinUCB'}
neural = ['random', 'nb1', 'nb2_ips', 'nb2', 'ua', 'bootstrap_ts', 'diag_neuralucb', 'rwua', 'rw_mean', 'leader_nofade', 'leader']
lines = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{2pt}',
         r'\caption{Synthetic cumulative pseudo-regret ($\downarrow$), mean $\pm$ 95\% CI over 20 held-out seeds, $T{=}12{,}000$. Bold: best neural committee. Linear rows are shown separately.}',
         r'\label{tab:main}', r'\begin{tabular}{lrrr}', r'\toprule', r'Policy & Stationary & Abrupt & Gradual \\', r'\midrule']
best = {env: min(neural[1:], key=lambda m: main.loc[(env, m), 'regret_mean']) for env in ['stationary', 'abrupt', 'gradual']}
for m in neural + ['linucb', 'reset_linucb']:
    if m == 'linucb': lines.append(r'\midrule')
    cells = []
    for env in ['stationary', 'abrupt', 'gradual']:
        row = main.loc[(env, m)]; v = f'{row.regret_mean:.0f} \\pm {row.regret_ci95:.0f}'
        cells.append(f'$\\mathbf{{{v}}}$' if best[env] == m else f'${v}$')
    lines.append(labels[m] + ' & ' + ' & '.join(cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(P / 'table_main.tex').write_text('\n'.join(lines) + '\n')

# ---------- Covertype million-round reproduction ----------
rep = S('reproduction'); prep = PC('reproduction')
lit = S('reproduction_literal_ips') if (R / 'reproduction_literal_ips/summary.csv').exists() else None
for env, tag in [('stationary', 'Stat'), ('abrupt', 'Abr')]:
    for m, mt in [('nb2', 'NB'), ('leader', 'Ours'), ('linucb', 'Lin')]:
        row = rep.loc[(env, m)]
        mac(f'Rep{mt}{tag}', pct(row, 'last100k_reward_rate', 2)); mac(f'Rep{mt}{tag}CI', f'{100 * row.last100k_reward_rate_ci95:.2f}')
        mac(f'Rep{mt}{tag}All', pct(row, 'reward_rate', 2)); mac(f'Rep{mt}{tag}Post', pct(row, 'post_change_reward_rate', 1))
    for other, ot in [('nb2', 'NB'), ('linucb', 'Lin')]:
        row = pick(prep, env, 'regret', other)
        mac(f'Rep{tag}RegretVs{ot}', f'{-row.relative_change_pct:.1f}'); mac(f'Rep{tag}RegretVs{ot}P', fmt_p(row.p_holm))
        mac(f'Rep{tag}RegretVs{ot}Wins', f'{row.wins}')
    row = pick(prep, env, 'post_change_regret', 'nb2')
    mac(f'Rep{tag}PostVsNBP', fmt_p(row.p_holm)); mac(f'Rep{tag}PostVsNBWins', f'{row.wins}')
mac('RepNSeeds', f"{int(rep.loc[('stationary', 'nb2'), 'n'])}")
if lit is not None:
    for m, mt in [('nb2_ips', 'Lit'), ('nb2_ips_marginal', 'Marg')]:
        for env, tag in [('stationary', 'Stat'), ('abrupt', 'Abr')]:
            if (env, m) in lit.index:
                mac(f'Rep{mt}{tag}', pct(lit.loc[(env, m)], 'last100k_reward_rate', 1))
lines = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{2pt}',
         r'\caption{Covertype, $T{=}10^6$, $\gamma{=}0.005$. Accuracy (\%) over the final 100k rounds (\emph{Last}) and over all rounds (\emph{All}); for the changing stream \emph{Post} is accuracy in the 50k rounds after the class rotation. Mean $\pm$ 95\% CI over seeds. Published rows are taken from the stationary experiment in the original paper.}',
         r'\label{tab:cover}', r'\begin{tabular}{lrrrrr}', r'\toprule',
         r' & \multicolumn{2}{c}{Stationary} & \multicolumn{3}{c}{Rotation at 500k} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-6}',
         r'Policy & Last & All & Last & All & Post \\', r'\midrule',
         r'Published NB2~\cite{allesiardo2014} & 76 & -- & -- & -- & -- \\',
         r'Published LinUCB~\cite{allesiardo2014} & 72 & -- & -- & -- & -- \\', r'\midrule']
rows = [('nb2_ips', 'NB2, conditional IPS', lit), ('nb2_ips_marginal', 'NB2, marginal IPS', lit),
        ('linucb', 'LinUCB', rep), ('nb2', 'NB2, unweighted SGD', rep), ('leader', r'\ours{} (ours)', rep)]
for m, lab, src in rows:
    if src is None or ('stationary', m) not in src.index: continue
    st, ab = src.loc[('stationary', m)], src.loc[('abrupt', m)]
    cells = [pm(st, 'last100k_reward_rate'), f'{100 * st.reward_rate_mean:.1f}', pm(ab, 'last100k_reward_rate'),
             f'{100 * ab.reward_rate_mean:.1f}', f'{100 * ab.post_change_reward_rate_mean:.1f}']
    n = int(st.n); lab = lab + (f'$^{{n={n}}}$' if n != int(rep.loc[('stationary', 'nb2'), 'n']) else '')
    lines.append(lab + ' & ' + ' & '.join(cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(P / 'table_cover.tex').write_text('\n'.join(lines) + '\n')

# ---------- Covertype component ablation (300k, rotation at 150k) ----------
if (R / 'cover_ablation/summary.csv').exists():
    ab = S('cover_ablation')
    order = [('nb2_cap', 'NB2, IPS cap 10'), ('nb2', 'NB2, unweighted SGD'), ('rwua', 'Weighted mean + disagreement'),
             ('rw_mean', 'Loss-weighted mean'), ('leader_nofade', 'Leader, slow forgetting'), ('leader', r'\ours{}')]
    lines = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{2pt}',
             r'\caption{Covertype component ablation, $T{=}300$k, rotation at 150k, 5 seeds. Accuracy (\%): all rounds, and the 15k rounds after the rotation (Post). Post-rotation intervals are wide with five seeds.}',
             r'\label{tab:ablation}', r'\begin{tabular}{lrrr}', r'\toprule', r'Policy & Stat.\ All & Rot.\ All & Rot.\ Post \\', r'\midrule']
    for m, lab in order:
        st, rt = ab.loc[('stationary', m)], ab.loc[('abrupt', m)]
        lines.append(f'{lab} & {pm(st, "reward_rate")} & {pm(rt, "reward_rate")} & {pm(rt, "post_change_reward_rate")}' + r' \\')
        mac('Abl' + m.replace('_', '').replace('2', 'two') + 'Post', pct(rt, 'post_change_reward_rate', 1))
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (P / 'table_ablation.tex').write_text('\n'.join(lines) + '\n')


# The nine-seed sensitivity analysis omits Covertype seed 0 used in development.
cover_seeds = pd.read_csv(R / 'reproduction' / 'per_seed_metrics.csv')
independent = cover_seeds.query("environment == 'abrupt' and seed != 0")
post = independent.pivot(index='seed', columns='method', values='post_change_reward_rate')
mac('CoverExcludedN', str(len(post)))
mac('CoverExcludedWins', str(int((post['leader'] > post['nb2']).sum())))
mac('CoverExcludedLeader', f"{100 * post['leader'].mean():.2f}")
mac('CoverExcludedNB', f"{100 * post['nb2'].mean():.2f}")
ablation_tests = PC('cover_ablation')
slow = pick(ablation_tests, 'abrupt', 'post_change_regret', 'leader_nofade')
mac('CoverSlowPHolm', f'{slow.p_holm:.4f}')

# Match the conditional IPS gradient update across the two synthetic selectors.
weighted = S('matched_ips')
weighted_tests = PC('matched_ips')
paired = weighted_tests.query("metric == 'regret' and comparison == 'leader_ips - nb2_ips'").set_index('environment')
rows = [r'\begin{table}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{2.4pt}',
        r'\caption{Matched conditional IPS on synthetic streams. Entries are mean cumulative pseudo-regret over 20 pairs. Gain is the percentage reduction from NB2. Wins count seeds favoring the leader. Holm correction covers the three environments.}',
        r'\label{tab:matched}', r'\begin{tabular}{lrrrrr}', r'\toprule',
        r'Stream & NB2+IPS & DL+IPS & Gain & Wins & $p_{\rm Holm}$ \\', r'\midrule']
for env, tag in [('stationary', 'Stat'), ('abrupt', 'Abr'), ('gradual', 'Grad')]:
    test = paired.loc[env]
    old = weighted.loc[(env, 'nb2_ips'), 'regret_mean']
    new = weighted.loc[(env, 'leader_ips'), 'regret_mean']
    gain = -test.relative_change_pct
    mac(f'Matched{tag}Gain', f'{gain:.2f}')
    rows.append(f'{env.title()} & {old:.0f} & {new:.0f} & {gain:.2f}\\% & {int(test.wins)}/20 & {test.p_holm:.4f}' + r' \\')
rows += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(P / 'table_matched.tex').write_text('\n'.join(rows) + '\n')

(P / 'auto_results.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(macros.items())))
print(len(macros), 'macros written')
