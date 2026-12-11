"""Summarize a fixed gamma/cap grid; select by mean full-stream accuracy."""
import argparse
import csv
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='results/tune')
    args=parser.parse_args()
    root=Path(args.root);rows=[]
    for gamma in ('0.005','0.01','0.05'):
        for cap in ('0','100'):
            directory=root/f'gamma-{gamma}-cap-{cap}'
            values={}
            for condition in ('stationary','drift'):
                paths=[directory/condition/'shared2'/f'seed_{s}.npz' for s in (10,11,12)]
                if not all(path.exists() for path in paths):raise ValueError(f'Missing run in {directory}/{condition}')
                runs=[np.load(path)['rewards'] for path in paths]
                values[f'{condition}_stream']=float(np.mean([a.mean() for a in runs]))
                values[f'{condition}_final']=float(np.mean([a[-100000:].mean() for a in runs]))
            score=(values['stationary_stream']+values['drift_stream'])/2
            rows.append({'gamma':gamma,'weight_cap':cap,**values,'selection_score':score})
    rows.sort(key=lambda row:row['selection_score'],reverse=True)
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for row in rows:print(row)


if __name__=='__main__':main()
