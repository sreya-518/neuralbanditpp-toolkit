"""Run fixed and EXP3-committee shared representations on Covertype."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from model import shared_run, parameter_count


def run(job):
    args, method, condition, seed = job
    data=np.load(args['data']); x=data['x']; y=data['y']
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(y)).astype(np.int64)
    start=int(rng.integers(len(y)))
    drift=args['drift_every'] if condition=='drift' else 0
    pairs=[(25,.1)] if method=='shared1' else [(h,r) for h in (1,5,25,50,100) for r in (.01,.1,1.)]
    sizes=np.array([a for a,b in pairs],dtype=np.int64)
    rates=np.array([b for a,b in pairs],dtype=np.float64)
    out=Path(args['output'])/condition/method
    out.mkdir(parents=True,exist_ok=True)
    dest=out/f'seed_{seed}.npz'
    metadata={**args,'algorithm':method,'condition':condition,'seed':seed,'start':start,
              'parameters':parameter_count(sizes,x.shape[1]),'numpy':np.__version__}
    if dest.exists():
        with np.load(dest) as previous:
            if json.loads(str(previous['metadata']))==metadata:
                return f'Skipped {dest}'
        raise ValueError(f'Output exists with different settings: {dest}')
    begin=time.perf_counter()
    rewards,logw,selections=shared_run(x,y,order,start,args['rounds'],sizes,rates,
        1 if method=='shared1' else 2,seed,args['gamma'],args['model_gamma'],drift,
        args['weight_cap'])
    seconds=time.perf_counter()-begin
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,rewards=rewards,logw=logw,selections=selections,
                        metadata=json.dumps(metadata,sort_keys=True),seconds=seconds)
    tmp.replace(dest)
    return f'{condition}/{method}/seed={seed}: last-100k={rewards[-100000:].mean():.4f}; {seconds:.1f}s'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='../reproduce/data/covertype.npz')
    p.add_argument('--output',default='results/main')
    p.add_argument('--rounds',type=int,default=2000000)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(10)))
    p.add_argument('--methods',nargs='+',choices=['shared1','shared2'],default=['shared1','shared2'])
    p.add_argument('--conditions',nargs='+',choices=['stationary','drift'],default=['stationary','drift'])
    p.add_argument('--drift-every',type=int,default=500000)
    p.add_argument('--gamma',type=float,default=.005)
    p.add_argument('--model-gamma',type=float,default=.1)
    p.add_argument('--weight-cap',type=float,default=0.0,
                   help='Cap inverse action probability; 0 disables clipping.')
    p.add_argument('--workers',type=int,default=1)
    args=vars(p.parse_args())
    if args['rounds']<=0 or args['drift_every']<=0 or args['workers']<=0:
        p.error('rounds, drift interval and workers must be positive')
    if not 0 < args['gamma'] <= .5 or not 0 < args['model_gamma'] <= .5 or args['weight_cap'] < 0:
        p.error('exploration must be in (0, .5] and weight cap must be nonnegative')
    args['data_sha256']=hashlib.sha256(Path(args['data']).read_bytes()).hexdigest()
    jobs=[(args,m,c,s) for c in args['conditions'] for m in args['methods'] for s in args['seeds']]
    print(f'{len(jobs)} runs, {args["rounds"]:,} rounds each',flush=True)
    if args['workers']==1:
        for job in jobs: print(run(job),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args['workers']) as pool:
            for future in as_completed([pool.submit(run,j) for j in jobs]):
                print(future.result(),flush=True)


if __name__=='__main__': main()
