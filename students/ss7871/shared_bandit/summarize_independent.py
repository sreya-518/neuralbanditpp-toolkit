"""Compare independent and shared committees on matched streams."""
import csv
import json
import os
from pathlib import Path
import numpy as np


def load(root,condition,method,cap):
    samples=[];metas=[]
    for seed in range(13,18):
        path=root/f'cap-{cap}'/condition/method/f'seed_{seed}.npz'
        with np.load(path) as data:
            samples.append(data['rewards'].copy());metas.append(json.loads(str(data['metadata'])))
    return np.stack(samples),metas


def main():
    base=Path('results/independent-evaluation');shared=Path('results/evaluation')
    rows=[]
    for condition in ('stationary','drift'):
        reference=None
        for method in ('nb1','nb2','nb3','shared2'):
            root=shared if method=='shared2' else base
            for cap in (0,100):
                samples,metas=load(root,condition,method,cap)
                for seed,meta in zip(range(13,18),metas):
                    key=tuple(meta[k] for k in ('seed','start','data_sha256','rounds','gamma','model_gamma','drift_every'))
                    if reference is None:reference={}
                    if seed in reference and key!=reference[seed]:raise ValueError(f'Unmatched stream/settings: {method}/{seed}')
                    reference[seed]=key
                tail=samples[:,-100000:].mean(axis=1);stream=samples.mean(axis=1)
                rows.append({'condition':condition,'algorithm':method,'weight_cap':cap,'seeds':5,
                    'final_accuracy':tail.mean(),'final_seed_sd':tail.std(ddof=1),
                    'stream_accuracy':stream.mean(),'stream_seed_sd':stream.std(ddof=1)})
    with (base/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for row in rows:print(row)


if __name__=='__main__':main()
