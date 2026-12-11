"""Compare the nonlinear-head committee with matched existing runs."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import t


def load(path):
    rewards=[];metadata=[]
    for seed in (13,14,15,16,17):
        with np.load(path/f'seed_{seed}.npz') as data:
            rewards.append(data['rewards'].copy());metadata.append(json.loads(str(data['metadata'])))
    return np.stack(rewards),metadata


def main():
    root=Path('results/nonlinear-evaluation');root.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str((root/'.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    rows=[]
    for i,condition in enumerate(('stationary','drift')):
        paths={'nonlinear-head':root/condition/'nonlinear2',
               'linear-head':Path('results/evaluation/cap-100')/condition/'shared2',
               'independent':Path('results/independent-evaluation/cap-100')/condition/'nb2'}
        data={name:load(path) for name,path in paths.items()}
        for seed_index in range(5):
            ref=data['nonlinear-head'][1][seed_index]
            for name in ('linear-head','independent'):
                meta=data[name][1][seed_index]
                for key in ('seed','start','rounds','data_sha256','gamma','model_gamma','drift_every','weight_cap'):
                    if meta[key]!=ref[key]:raise ValueError(f'Unmatched {key} for {name}: {meta[key]} vs {ref[key]}')
        for name,(matrix,_) in data.items():
            tail=matrix[:,-100000:].mean(axis=1);stream=matrix.mean(axis=1)
            rows.append({'condition':condition,'model':name,'seeds':len(matrix),
                         'final_accuracy':tail.mean(),'final_seed_sd':tail.std(ddof=1),
                         'stream_accuracy':stream.mean(),'stream_seed_sd':stream.std(ddof=1)})
            steps=np.arange(100000,matrix.shape[1]+1,10000)
            sums=np.cumsum(matrix,axis=1,dtype=np.int64)
            prev=np.zeros((len(matrix),len(steps)),dtype=np.int64);mask=steps>100000
            prev[:,mask]=sums[:,steps[mask]-100001]
            axes[i].plot(steps,((sums[:,steps-1]-prev)/100000).mean(axis=0),label=name)
        difference=(data['nonlinear-head'][0][:,-100000:].mean(axis=1)-
                    data['linear-head'][0][:,-100000:].mean(axis=1))
        margin=t.ppf(.975,len(difference)-1)*difference.std(ddof=1)/np.sqrt(len(difference))
        print(condition,'paired nonlinear minus linear final accuracy',difference.mean(),
              '95% t interval',difference.mean()-margin,difference.mean()+margin,
              'individual',difference.tolist())
        axes[i].set_title(condition);axes[i].set_xlabel('Online decisions');axes[i].grid(alpha=.2);axes[i].legend()
        if condition=='drift':
            for x in (500000,1000000,1500000):axes[i].axvline(x,color='gray',ls=':',alpha=.5)
    axes[0].set_ylabel('Trailing 100,000-decision accuracy')
    fig.tight_layout();fig.savefig(root/'accuracy.png',dpi=180);plt.close(fig)
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for row in rows:print(row)


if __name__=='__main__':main()
