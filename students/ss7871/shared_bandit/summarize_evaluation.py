"""Summarize cap sensitivity on seeds excluded from tuning."""
import csv
import json
import os
from pathlib import Path
import numpy as np


def main():
    root=Path('results/evaluation');rows=[]
    os.environ.setdefault('MPLCONFIGDIR',str((root/'.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for idx,condition in enumerate(('stationary','drift')):
        per_setting={}
        for cap in (0,100):
            paths=[root/f'cap-{cap}'/condition/'shared2'/f'seed_{s}.npz' for s in range(13,18)]
            rewards=[];metas=[]
            for path in paths:
                with np.load(path) as data:
                    rewards.append(data['rewards'].copy())
                    metas.append(json.loads(str(data['metadata'])))
            a=np.stack(rewards);tail=a[:,-100000:].mean(axis=1);stream=a.mean(axis=1)
            per_setting[cap]=(tail,stream,metas)
            rows.append({'condition':condition,'cap':cap,'seeds':len(paths),
                'final_accuracy':tail.mean(),'final_seed_sd':tail.std(ddof=1),
                'stream_accuracy':stream.mean(),'stream_seed_sd':stream.std(ddof=1)})
            steps=np.arange(100000,a.shape[1]+1,10000)
            cs=np.cumsum(a,axis=1,dtype=np.int64)
            previous=np.zeros((len(paths),len(steps)),dtype=np.int64)
            mask=steps>100000
            previous[:,mask]=cs[:,steps[mask]-100001]
            means=((cs[:,steps-1]-previous)/100000).mean(axis=0)
            axes[idx].plot(steps,means,label='cap 100' if cap else 'uncapped')
        for ma,mb in zip(per_setting[0][2],per_setting[100][2]):
            for key in ('seed','start','data_sha256','rounds','drift_every','gamma','model_gamma'):
                if ma[key]!=mb[key]:raise ValueError(f'Unmatched {key}')
        delta=per_setting[100][0]-per_setting[0][0]
        print(condition,'paired final difference:',delta.mean(),'seed SD:',delta.std(ddof=1))
        axes[idx].set_title(condition);axes[idx].set_xlabel('Online decisions');axes[idx].grid(alpha=.2)
        axes[idx].legend()
        if condition=='drift':
            for t in (500000,1000000,1500000):axes[idx].axvline(t,color='gray',ls=':',alpha=.5)
    axes[0].set_ylabel('Trailing 100,000-decision accuracy')
    fig.tight_layout();fig.savefig(root/'accuracy.png',dpi=180);plt.close(fig)
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for row in rows:print(row)


if __name__=='__main__':main()
