"""Run the nonlinear-head committee on matched Covertype streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from nonlinear_model import nonlinear_run,parameter_count


def run(job):
    args,condition,seed=job
    with np.load(args['data']) as data:x=data['x'];y=data['y']
    rng=np.random.default_rng(seed);order=rng.permutation(len(y)).astype(np.int64)
    start=int(rng.integers(len(y)))
    sizes=np.array([h for h in (1,5,25,50,100) for r in (.01,.1,1.)],dtype=np.int64)
    rates=np.array([r for h in (1,5,25,50,100) for r in (.01,.1,1.)])
    drift=args['drift_every'] if condition=='drift' else 0
    dest=Path(args['output'])/condition/'nonlinear2'/f'seed_{seed}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    metadata={**args,'algorithm':'nonlinear2','condition':condition,'seed':seed,'start':start,
              'parameters':parameter_count(sizes,x.shape[1],head_width=args['head_width']),
              'numpy':np.__version__}
    if dest.exists():
        with np.load(dest) as old:
            if json.loads(str(old['metadata']))==metadata:return f'Skipped {dest}'
        raise ValueError(f'Output belongs to different settings: {dest}')
    begin=time.perf_counter()
    rewards,logw,selections=nonlinear_run(x,y,order,start,args['rounds'],sizes,rates,seed,
        args['gamma'],args['model_gamma'],drift,args['weight_cap'],args['head_width'])
    seconds=time.perf_counter()-begin;tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,rewards=rewards,logw=logw,selections=selections,
                        metadata=json.dumps(metadata,sort_keys=True),seconds=seconds)
    tmp.replace(dest)
    return f'{condition}/seed={seed}: last-100k={rewards[-100000:].mean():.4f}; {seconds:.1f}s'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='../reproduce/data/covertype.npz')
    p.add_argument('--output',default='results/nonlinear-evaluation')
    p.add_argument('--rounds',type=int,default=2000000)
    p.add_argument('--seeds',type=int,nargs='+',default=[13,14,15,16,17])
    p.add_argument('--conditions',nargs='+',choices=['stationary','drift'],default=['stationary','drift'])
    p.add_argument('--drift-every',type=int,default=500000)
    p.add_argument('--gamma',type=float,default=.005)
    p.add_argument('--model-gamma',type=float,default=.1)
    p.add_argument('--weight-cap',type=float,default=100.)
    p.add_argument('--head-width',type=int,default=8)
    p.add_argument('--workers',type=int,default=1)
    args=vars(p.parse_args())
    if min(args['rounds'],args['drift_every'],args['workers'],args['head_width'])<=0:
        p.error('rounds, drift interval, workers, and head width must be positive')
    if not 0<args['gamma']<=.5 or not 0<args['model_gamma']<=.5 or args['weight_cap']<0:
        p.error('exploration must be in (0,.5] and cap nonnegative')
    args['data_sha256']=hashlib.sha256(Path(args['data']).read_bytes()).hexdigest()
    jobs=[(args,c,s) for c in args['conditions'] for s in args['seeds']]
    print(f'{len(jobs)} runs, {args["rounds"]:,} decisions each',flush=True)
    if args['workers']==1:
        for job in jobs:print(run(job),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args['workers']) as pool:
            for future in as_completed([pool.submit(run,j) for j in jobs]):print(future.result(),flush=True)


if __name__=='__main__':main()
