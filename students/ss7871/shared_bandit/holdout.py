"""Train committees on a fixed split and evaluate frozen expected policy accuracy."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from numba import njit
from model import shared_train,predict,probabilities
from independent_cap import neural_train,predict_one


@njit(cache=True)
def frozen_shared(x,y,sizes,logw,trunks,heads,gamma,model_gamma,label_shift):
    """Exact expected accuracy of frozen randomized policy; never changes weights.

    Both EXP3 configuration selection and uniform action exploration are
    integrated analytically to avoid extra evaluation sampling noise.
    """
    model_probs=probabilities(logw,model_gamma)
    correct=np.zeros(len(y))
    k=7;m=len(sizes)
    for i in range(len(y)):
        row=x[i];target=(int(y[i])+label_shift)%k
        # Sum the probability of a correct action over all configurations,
        # including the uniform exploration probability.
        expected=gamma/k
        for j in range(m):
            _,scores=predict(row,trunks[j],heads[j],sizes[j])
            if np.argmax(scores)==target:
                expected+=(1.-gamma)*model_probs[j]
        correct[i]=expected
    return correct


@njit(cache=True)
def frozen_independent(x,y,sizes,logw,trunks,heads,gamma,model_gamma,label_shift):
    model_probs=probabilities(logw,model_gamma)
    correct=np.zeros(len(y));k=7;m=len(sizes)
    scores=np.zeros((m,k));hidden=np.zeros((m,k,heads.shape[2]))
    for i in range(len(y)):
        row=x[i];target=(int(y[i])+label_shift)%k
        expected=gamma/k;active=np.flatnonzero(row)
        for j in range(m):
            for a in range(k):predict_one(row,active,trunks,heads,sizes,j,a,scores,hidden)
            if np.argmax(scores[j])==target:expected+=(1.-gamma)*model_probs[j]
        correct[i]=expected
    return correct


def run(job):
    args,condition,method,seed=job
    with np.load(args['data']) as d:
        x_train=d['x_train'];y_train=d['y_train'];x_test=d['x_test'];y_test=d['y_test']
    # Seeds change the training order and model randomness, not the fixed split.
    rng=np.random.default_rng(seed);order=rng.permutation(len(y_train)).astype(np.int64)
    start=int(rng.integers(len(y_train)))
    sizes=np.array([h for h in (1,5,25,50,100) for r in (.01,.1,1.)],dtype=np.int64)
    rates=np.array([r for h in (1,5,25,50,100) for r in (.01,.1,1.)],dtype=np.float64)
    drift=args['drift_every'] if condition=='drift' else 0
    # In the changing condition, test against the final training label mapping.
    label_shift=((args['rounds']-1)//drift)%7 if drift else 0
    dest=Path(args['output'])/condition/method/f'seed_{seed}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    metadata={**args,'condition':condition,'method':method,'seed':seed,'start':start,
              'test_label_shift':label_shift,'test_policy':'exact expectation over frozen EXP3 and epsilon-greedy probabilities',
              'test_updates':False,'numpy':np.__version__}
    if dest.exists():
        with np.load(dest) as old:
            if json.loads(str(old['metadata']))==metadata:return f'Skipped {dest}'
        raise ValueError(f'Existing result uses different settings: {dest}')
    begin=time.perf_counter()
    if method=='shared2':
        rewards,logw,selections,trunks,heads=shared_train(x_train,y_train,order,start,args['rounds'],
            sizes,rates,2,seed,args['gamma'],args['model_gamma'],drift,args['weight_cap'])
        selector=logw;evaluate=frozen_shared
    else:
        rewards,logw,selections,trunks,heads=neural_train(x_train,y_train,order,start,args['rounds'],
            sizes,rates,2,seed,args['gamma'],args['model_gamma'],drift,args['weight_cap'])
        selector=logw[0];evaluate=frozen_independent
    train_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    # Evaluation uses the final weights and does not update on test examples.
    correct=evaluate(x_test,y_test,sizes,selector,trunks,heads,args['gamma'],args['model_gamma'],label_shift)
    test_seconds=time.perf_counter()-begin
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,rewards=rewards,logw=logw,selections=selections,trunks=trunks,heads=heads,
        test_expected_correct=correct,sizes=sizes,rates=rates,metadata=json.dumps(metadata,sort_keys=True),
        train_seconds=train_seconds,test_seconds=test_seconds)
    tmp.replace(dest)
    return f'{condition}/{method}/seed={seed}: frozen expected test accuracy={correct.mean():.4f}; train={train_seconds:.1f}s test={test_seconds:.1f}s'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/holdout.npz')
    p.add_argument('--output',default='results/holdout')
    p.add_argument('--rounds',type=int,default=2000000)
    p.add_argument('--seeds',type=int,nargs='+',default=[13,14,15,16,17])
    p.add_argument('--conditions',nargs='+',choices=['stationary','drift'],default=['stationary','drift'])
    p.add_argument('--methods',nargs='+',choices=['shared2','nb2'],default=['shared2','nb2'])
    p.add_argument('--drift-every',type=int,default=500000)
    p.add_argument('--gamma',type=float,default=.005)
    p.add_argument('--model-gamma',type=float,default=.1)
    p.add_argument('--weight-cap',type=float,default=100.)
    p.add_argument('--workers',type=int,default=1)
    args=vars(p.parse_args())
    if min(args['rounds'],args['drift_every'],args['workers'])<=0:p.error('rounds, drift interval and workers must be positive')
    if not 0<args['gamma']<=.5 or not 0<args['model_gamma']<=.5 or args['weight_cap']<0:p.error('invalid exploration or cap')
    args['data_sha256']=hashlib.sha256(Path(args['data']).read_bytes()).hexdigest()
    jobs=[(args,c,m,s) for c in args['conditions'] for m in args['methods'] for s in args['seeds']]
    print(f'{len(jobs)} runs, {args["rounds"]:,} training decisions per run',flush=True)
    if args['workers']==1:
        for job in jobs:print(run(job),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args['workers']) as pool:
            for f in as_completed([pool.submit(run,j) for j in jobs]):print(f.result(),flush=True)


if __name__=='__main__':main()
