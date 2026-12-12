from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
NB = ROOT / 'checkpoints' / '323ed073f9a3a0f1'
BASE = ROOT / 'baseline_checkpoints' / '0acf678e0f053221'
OUT = ROOT / 'reproduction_figures'
OUT.mkdir(exist_ok=True)
T = 2_500_000
SEEDS = range(42, 52)
MODELS = ['Random', 'NB1', 'NB2', 'NB3', 'Banditron', 'CTS', 'LinUCB']
SETTINGS = ['Stationary', 'Drift']
plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

rows, curves = [], {}
steps = np.unique(np.r_[np.arange(0, T, 250), T-1])
with np.load(NB / 'neuralbandit_rewards.npz') as nb:
    for model in MODELS:
        for setting in SETTINGS:
            if model in MODELS[:4]:
                rewards = nb[f'{setting == "Drift"}_{model}']
            else:
                runs = []
                for seed in SEEDS:
                    with np.load(BASE / f'{model}_{setting}_seed{seed}.npz') as z:
                        runs.append(z['rewards'])
                rewards = np.stack(runs)
            if rewards.shape != (10, T) or not np.isin(rewards, [0, 1]).all():
                raise ValueError(f'Unexpected rewards: {model}, {setting}, {rewards.shape}')
            rows.append(dict(model=model, setting=setting, accuracy=rewards.mean(),
                            tail_accuracy=rewards[:, -100000:].mean(),
                            reward=rewards.sum(axis=1).mean(),
                            oracle_regret=T-rewards.sum(axis=1).mean()))
            curves[model, setting] = np.cumsum(10-rewards.sum(axis=0).astype(np.int64))[steps]/10

df = pd.DataFrame(rows)
df.to_csv(OUT / 'reproduction_summary.csv', index=False)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={'width_ratios': [1.25, 1]})
x = np.arange(len(MODELS)); w = .36
for i, setting in enumerate(SETTINGS):
    vals = df[df.setting == setting].set_index('model').loc[MODELS, 'accuracy']
    ax.bar(x+(i-.5)*w, vals, w, label=setting)
ax.set(xticks=x, xticklabels=MODELS, ylabel='Overall accuracy', ylim=(0, .85))
ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend(frameon=False)
ax.set_title('(a) Overall accuracy')

# Published values transcribed from the existing report, not inferred from rewards.
paper = {'Banditron': .57, 'CTS': .73, 'LinUCB': .72, 'NB2': .76, 'NB3': .73}
names = list(paper); x = np.arange(len(names))
ours = df[df.setting == 'Stationary'].set_index('model').loc[names, 'tail_accuracy']
ax = ax2
ax.bar(x-w/2, list(paper.values()), w, label='Original paper')
ax.bar(x+w/2, ours, w, label='Reproduction')
ax.set(xticks=x, xticklabels=names, ylabel='Last 100,000 rounds accuracy', ylim=(0, .9))
ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend(frameon=False)
ax.set_title('(b) Stationary: original vs. reproduction'); fig.tight_layout()
save(fig, 'reproduction_accuracy')

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, setting in zip(axes, SETTINGS):
    for model in MODELS:
        ax.plot((steps+1)/1e6, curves[model, setting]/1e6, label=model, lw=1.4)
    if setting == 'Drift':
        for t in range(500000, T, 500000):
            ax.axvline(t/1e6, color='gray', ls='--', lw=.8, alpha=.5)
    ax.set(title=setting, xlabel='Rounds (millions)')
axes[0].set_ylabel('Cumulative oracle regret (millions)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=7, frameon=False)
fig.tight_layout(rect=(0,.10,1,1))
save(fig, 'reproduction_regret')
print(df.to_string(index=False))
print(f'Figures saved to {OUT}')
