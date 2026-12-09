"""Data loading belongs to the evaluator, never to the policy."""
import gzip
import json
from pathlib import Path
import numpy as np


def load_router_data(directory):
    directory=Path(directory)
    config=json.loads((directory/'router_config.json').read_text())
    with (directory/'router_contexts.jsonl').open() as context_file:
        contexts=[json.loads(line) for line in context_file]
    if any(r['split'] not in ('train','validation') for r in contexts):
        raise ValueError('Stage 2 must contain only train/validation contexts')
    if len({r['sample_id'] for r in contexts}) != len(contexts):
        raise ValueError('duplicate question ID')
    if len({r['question_sha256'] for r in contexts}) != len(contexts):
        raise ValueError('duplicate question text')
    feedback={}
    with gzip.open(directory/'router_feedback.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if r['split'] not in ('train','validation'):
                raise ValueError('test feedback is not allowed in Stage 2')
            # Validate before int8 assignment: fractional labels or large
            # integers must not silently truncate/wrap into valid outcomes.
            label,cost=r['numeric_match'],r['historical_cost_usd']
            if not isinstance(label,(int,float)) or label not in (0,1):
                raise ValueError('numeric_match must be a binary number')
            if not isinstance(cost,(int,float)):
                raise ValueError('historical cost must be a finite nonnegative number')
            try:
                cost=float(cost)
            except (OverflowError,ValueError) as exc:
                raise ValueError('historical cost must be a finite nonnegative number') from exc
            if not np.isfinite(cost) or cost<0:
                raise ValueError('historical cost must be a finite nonnegative number')
            key=(r['sample_id'],r['model'])
            if key in feedback: raise ValueError('duplicate feedback key')
            feedback[key]=r
    output={}
    for split in ('train','validation'):
        rows=sorted([r for r in contexts if r['split']==split],key=lambda r:r['sample_id'])
        matches=np.empty((len(rows),len(config['models'])),dtype=np.int8)
        costs=np.empty_like(matches,dtype=np.float64)
        for i,q in enumerate(rows):
            for a,m in enumerate(config['models']):
                r=feedback[(q['sample_id'],m)]
                if r['split'] != split: raise ValueError('feedback split mismatch')
                matches[i,a]=r['numeric_match']; costs[i,a]=r['historical_cost_usd']
        output[split]={'rows':rows,'ids':[q['sample_id'] for q in rows],
                       'questions':[q['question'] for q in rows],'matches':matches,'costs':costs}
    if len(feedback) != len(contexts)*len(config['models']):
        raise ValueError('extra or missing feedback rows')
    return config,output
