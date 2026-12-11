"""Compare saved shared and reproduction runs with matched seeds."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np


def read_runs(root,condition,method):
    result={}
    for path in (root/condition/method).glob('seed_*.npz'):
        with np.load(path) as data:
            meta=json.loads(str(data['metadata']))
            result[meta['seed']]=(data['rewards'].copy(),meta)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--shared',default='results/main')
    p.add_argument('--baseline',default='../reproduce/results/paper')
    p.add_argument('--output',default='results/comparison')
    p.add_argument('--window',type=int,default=100000)
    p.add_argument('--stride',type=int,default=10000)
    a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str((out/'.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    rows=[]
    for panel,condition in enumerate(('stationary','drift')):
        for method,baseline_method in [('shared1','nb1'),('shared2','nb2')]:
            shared=read_runs(Path(a.shared),condition,method)
            original=read_runs(Path(a.baseline),condition,baseline_method)
            if not shared or set(shared)!=set(original):
                raise ValueError(f'Seed mismatch for {condition}/{method}')
            seeds=sorted(shared)
            for seed in seeds:
                s,sm=shared[seed];b,bm=original[seed]
                for key in ('data_sha256','rounds','gamma','model_gamma','drift_every','start'):
                    if sm[key]!=bm[key]:raise ValueError(f'{key} mismatch on seed {seed}')
                if len(s)!=len(b):raise ValueError('horizon mismatch')
            for name,data in [(method,shared),(baseline_method,original)]:
                matrix=np.stack([data[seed][0] for seed in seeds]).astype(np.float64)
                t=matrix.shape[1];tail=matrix[:,-min(a.window,t):].mean(axis=1)
                steps=np.unique(np.r_[np.arange(a.stride,t+1,a.stride),t]).astype(int)
                sums=np.cumsum(matrix,axis=1);lower=np.maximum(0,steps-a.window)
                prev=np.zeros((len(seeds),len(steps)));valid=lower>0
                prev[:,valid]=sums[:,lower[valid]-1]
                rolling=(sums[:,steps-1]-prev)/(steps-lower)[None,:]
                axes[panel].plot(steps,rolling.mean(axis=0),label=name)
                rows.append(dict(condition=condition,algorithm=name,seeds=len(seeds),
                    rounds=t,final_window_accuracy=tail.mean(),
                    final_window_seed_sd=tail.std(ddof=1) if len(seeds)>1 else '',
                    stream_accuracy=matrix.mean()))
            differences=np.array([shared[s][0][-a.window:].mean()-original[s][0][-a.window:].mean() for s in seeds])
            print(condition,method,'paired accuracy difference:',round(differences.mean(),5),
                  'seed sd:',round(differences.std(ddof=1),5) if len(seeds)>1 else 'n/a')
        axes[panel].set_title(condition);axes[panel].set_xlabel('Online decisions')
        axes[panel].grid(alpha=.2);axes[panel].legend()
        if condition=='drift':
            for t in range(500000,2000000,500000):axes[panel].axvline(t,linestyle=':',color='gray',alpha=.5)
    axes[0].set_ylabel('Trailing 100,000-decision accuracy')
    fig.tight_layout();fig.savefig(out/'accuracy.png',dpi=180);plt.close(fig)
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
