"""Summarize paired held-out scores from one fixed split."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import t


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='results/holdout')
    p.add_argument('--output',default='reported_results/holdout')
    a=p.parse_args();root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rows=[];seed_rows=[];diff_rows=[]
    for condition in ('stationary','drift'):
        methods={}
        for method in ('nb2','shared2'):
            scores=[];streams=[];finals=[];metas=[]
            for seed in (13,14,15,16,17):
                path=root/condition/method/f'seed_{seed}.npz'
                with np.load(path) as d:
                    meta=json.loads(str(d['metadata']));metas.append(meta)
                    score=float(d['test_expected_correct'].mean())
                    stream=float(d['rewards'].mean());final=float(d['rewards'][-100000:].mean())
                    scores.append(score);streams.append(stream);finals.append(final)
                    seed_rows.append({'condition':condition,'model':method,'seed':seed,
                        'test_expected_accuracy':score,'training_stream_accuracy':stream,'training_final_100k':final})
            methods[method]=(np.array(scores),metas)
            rows.append({'condition':condition,'model':method,'runs':len(scores),
                'test_expected_accuracy':np.mean(scores),'test_seed_sd':np.std(scores,ddof=1),
                'training_stream_accuracy':np.mean(streams),'training_final_100k':np.mean(finals)})
        for left,right in zip(methods['nb2'][1],methods['shared2'][1]):
            for key in ('seed','data_sha256','rounds','start','drift_every','gamma','model_gamma','weight_cap','test_label_shift'):
                if left[key]!=right[key]:raise ValueError(f'Unmatched {condition} {key}')
        diffs=methods['shared2'][0]-methods['nb2'][0]
        delta=float(diffs.mean());margin=float(t.ppf(.975,len(diffs)-1)*diffs.std(ddof=1)/np.sqrt(len(diffs)))
        diff_rows.append({'condition':condition,'paired_test_difference_shared_minus_independent':delta,
                          'paired_seed_sd':float(diffs.std(ddof=1)),
                          't_95_low':delta-margin,'t_95_high':delta+margin})
    for filename,content in [('summary.csv',rows),('per_seed.csv',seed_rows),('paired_differences.csv',diff_rows)]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(content[0]));writer.writeheader();writer.writerows(content)
    details={'split':'one class-stratified split, seed 2026; 20% of locations held out',
             'fit':'quintile bins fit only on training locations',
             'runs':'seeds 13-17, 2,000,000 training decisions, same split and seed-matched training streams',
             'test':'frozen expected accuracy; exact averaging over EXP3 and action exploration',
             'changing_labels':'freeze after round 2,000,000; test with last training label shift (3); no test updates',
             'limits':'Earlier exploration and model tuning used the complete dataset, including locations later assigned to test; seeds do not vary the split. Five-seed t intervals are descriptive and not independent-test-split uncertainty.',
             'split_sha256':methods['nb2'][1][0]['data_sha256']}
    (out/'protocol.json').write_text(json.dumps(details,indent=2))
    for row in rows:print(row)
    for row in diff_rows:print(row)


if __name__=='__main__':main()
