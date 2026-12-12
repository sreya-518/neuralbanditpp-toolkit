import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from .core import run_neural, run_linear
from .environments import synthetic, covertype, prepare_covertype


def run_one(job):
    cfg, env, seed, method, override = job
    name = override.get('name', method)
    output = Path(cfg['output']) / f'{env}__{name}__s{seed}.npz'
    fingerprint=hashlib.sha256(json.dumps([cfg,env,seed,method,override],sort_keys=True).encode()).hexdigest()
    if output.exists():
        with np.load(output,allow_pickle=False) as old:
            if str(old['fingerprint']) == fingerprint:
                return str(output), 'cached'
        raise ValueError(f'Configuration changed for {output}; choose a new output directory.')
    horizon=cfg['horizon']
    if cfg['dataset']=='synthetic':
        X, rewards, means=synthetic(seed,horizon,env)
    else:
        X,rewards,means=covertype(seed,horizon,env,cfg.get('data_dir','data'),cfg.get('drift_interval',500000))
    kw = dict(cfg.get('params', {}));kw.update(override)
    started=time.perf_counter()
    if method in ('linucb','reset_linucb'):
        result=run_linear(X,rewards,means,kw.get('alpha',1.0),1.0,
                          kw.get('reset_period',2000) if method=='reset_linucb' else 0,seed)
    elif method=='random':
        rng=np.random.default_rng(seed+9123)
        actions=rng.integers(rewards.shape[1],size=horizon)
        result=(actions,rewards[np.arange(horizon),actions],means.max(1)-means[np.arange(horizon),actions],np.zeros((horizon,4)))
    else:
        grid=cfg.get('committee', {'widths':[1,5,25,50,100], 'rates':[.01,.1,1.]})
        specs=list(itertools.product(grid['widths'],grid['rates']))
        if method in ('nb1','diag_neuralucb'):
            specs=[(kw.get('width',25),kw.get('rate',.1))]
        if 'members' in kw:
            # Nested heterogeneous subsets, evenly spread across the grid.
            ii=np.linspace(0,len(specs)-1,int(kw['members'])).round().astype(int)
            specs=[specs[i] for i in ii]
        if method=='identical':
            specs=[(25,.1)]*len(specs)
        widths=np.array([s[0] for s in specs],np.int64)
        rates=np.array([s[1] for s in specs])
        rng=np.random.default_rng(seed+314159)
        m,k,d=len(specs),rewards.shape[1],X.shape[1]
        w=rng.uniform(-.5,.5,(m,k,max(widths),d))
        v=rng.uniform(-.5,.5,(m,k,max(widths)))
        if method=='identical':
            w[:]=w[0];v[:]=v[0]
        mode={'nb2':0,'nb1':0,'ua':1,'mean':1,'identical':1,'bootstrap_ts':2,'diag_neuralucb':3,'rwua':4,'leader':5}[method]
        beta=0.0 if method=='mean' else kw.get('beta',1.0)
        if method=='diag_neuralucb':beta=kw.get('alpha',1.0)
        result=run_neural(X,rewards,means,w,v,widths,rates,mode,
                          kw.get('epsilon',.05),beta,kw.get('gamma_model',.1),seed+271828,
                          kw.get('bootstrap_q',.8 if method=='bootstrap_ts' else 1.),kw.get('ips',method!='diag_neuralucb'),
                          kw.get('loss_rate',.01),kw.get('temperature',.1),kw.get('weight_floor',.1),kw.get('ips_cap',1e30),
                          kw.get('prop_mode',0))
    seconds=time.perf_counter()-started
    output.parent.mkdir(exist_ok=True,parents=True)
    actions,observed,regret,diag=result
    np.savez_compressed(output,actions=actions,rewards=observed,regrets=regret,diagnostics=diag,
        oracle=means.max(1),elapsed_seconds=seconds,seed=seed,method=name,env=env,
        config=json.dumps(cfg,sort_keys=True),override=json.dumps(override,sort_keys=True),fingerprint=fingerprint)
    return str(output),f'regret={regret.sum():.2f}, reward={observed.sum():.0f}, seconds={seconds:.2f}'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
    if cfg['dataset']=='covertype':prepare_covertype(cfg.get('data_dir','data'))
    jobs=[]
    for env,seed,entry in itertools.product(cfg['environments'],cfg['seeds'],cfg['methods']):
        if isinstance(entry,str):method,override=entry,{}
        else:method,override=entry['method'],{k:v for k,v in entry.items() if k!='method'}
        jobs.append((cfg,env,seed,method,override))
    # JIT-compile with a tiny job before workers start; timings for real runs
    # then exclude compilation. Warm both neural and linear code paths.
    import tempfile
    warm=dict(cfg,dataset='synthetic',horizon=5,environments=['stationary'])
    with tempfile.TemporaryDirectory() as temp:
        warm['output']=temp
        run_one((warm,'stationary',999,'ua',{}));run_one((warm,'stationary',999,'linucb',{}))
    root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=True)
    (root/'config.json').write_text(json.dumps(cfg,indent=2))
    (root/'runtime.json').write_text(json.dumps({'python':platform.python_version(),
        'platform':platform.platform(),'numpy':np.__version__,'workers':args.workers,
        'cpu_count':os.cpu_count(),'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_one,job) for job in jobs]
        for i,f in enumerate(as_completed(futures),1):
            print(f'[{i}/{len(jobs)}]',*f.result(),flush=True)


if __name__=='__main__':main()
