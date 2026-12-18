import os
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
CHECKPOINT_DIR=Path.home()/"neuralbandit"/"unused"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import KBinsDiscretizer
import scipy.special

def expit(x):
    return scipy.special.expit(x)
from tqdm.auto import tqdm



# FAST = True
# T = 100000
# SEEDS = [42, 43, 44, 45, 46]
# DRIFT = 50000

FAST = False
T = int(os.environ.get("ROUNDS", "2500000"))
# SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
SEEDS = list(range(42, 42+int(os.environ.get("SEED_COUNT", "10"))))
DRIFT = min(500000, max(1,T//5))


#FAST = True
#T = 10000 if FAST else 3000000
#SEEDS = [42] if FAST else list(range(10))
#DRIFT = 5000 if FAST else 500000
GAMMA, GAMMA_MODEL = .005, .1
GRID = [(h, lr) for h in ([5,25] if FAST else [1,5,25,50,100]) for lr in [.01,.1,1.]]

K=7
def load_data():
    raw = fetch_covtype()
    X0 = raw.data
    # Explicit binning preserves five columns even when quantile edges coincide.
    parts = []
    for j in range(10):
        edges = np.quantile(X0[:,j], [.2,.4,.6,.8])
        parts.append(np.eye(5,dtype=np.float32)[np.searchsorted(edges,X0[:,j],side='right')])
    X = np.concatenate(parts + [X0[:,10:].astype(np.float32)],axis=1)
    y = raw.target.astype(int)-1
    order = np.random.default_rng(2026).permutation(len(y))
    X,y = X[order],y[order]
    K = 7
    print(X.shape, np.bincount(y))
    del raw, X0, parts
    
    return X,y

class Model:
    def __init__(self,d,h,lr,rng):
        self.lr=lr
        self.W=rng.uniform(-.5,.5,(K,h,d))
        self.v=rng.uniform(-.5,.5,(K,h))
    def scores(self,x):
        return expit(np.sum(expit(self.W @ x)*self.v,axis=1))
    def update(self,x,a,r,p):
        h=expit(self.W[a] @ x)
        s=expit(self.v[a] @ h)
        delta=(r-s)*s*(1-s)
        dh=delta*self.v[a]*h*(1-h)
        self.v[a] += self.lr/p*delta*h
        self.W[a] += self.lr/p*np.outer(dh,x)

def probs(logw):
    w=np.exp(logw-logw.max())
    return (1-GAMMA_MODEL)*w/w.sum()+GAMMA_MODEL/len(w)

def update_exp3(w,m,r,p):
    w[m]+=GAMMA_MODEL*r/(len(w)*p)
    w-=w.max()

class Agent:
    def __init__(self,kind,d,seed):
        self.kind=kind
        self.rng=np.random.default_rng(seed)
        grid=[(25,.1)] if kind=='NB1' else GRID
        self.models=[Model(d,h,lr,self.rng) for h,lr in grid] if kind!='Random' else []
        self.logw=np.zeros((K if kind=='NB3' else 1,len(grid)))
    def act(self,x):
        if self.kind=='Random': return self.rng.integers(K),1/K,None
        if self.kind=='NB3':
            q=[probs(w) for w in self.logw]
            m=[self.rng.choice(len(self.models),p=p) for p in q]
            s=np.array([self.models[j].scores(x) for j in set(m)])
            lookup=dict(zip(set(m),s))
            scores=np.array([lookup[j][a] for a,j in enumerate(m)])
        else:
            q=[probs(self.logw[0])]
            m=[self.rng.choice(len(self.models),p=q[0])]
            scores=self.models[m[0]].scores(x)
        p=np.full(K,GAMMA/K); p[np.argmax(scores)]+=1-GAMMA
        a=self.rng.choice(K,p=p)
        return a,p[a],(m,q)
    def learn(self,x,a,r,p,info):
        for model in self.models: model.update(x,a,r,p)
        if self.kind in ('NB2','NB3'):
            m,q=info; j=a if self.kind=='NB3' else 0
            update_exp3(self.logw[j],m[j],r,q[j][m[j]])

def run(kind,X,y,seed,drifting,T,drift):
    agent=Agent(kind,X.shape[1],seed)
    start=np.random.default_rng(seed).integers(len(y))
    rewards=np.empty(T,dtype=np.int8)
    for t in range(T):
        i=(start+t)%len(y)
        x=X[i]
        a,p,info=agent.act(x)
        target=(y[i]+(t//drift if drifting else 0))%K
        r=int(a==target)
        agent.learn(x,a,r,p,info)
        rewards[t]=r
    return rewards

# Standard baseline variants; paper-specific tuning not established.
NAMES=['LinUCB','CTS','Banditron']; OUTPUT='baseline_checkpoints'
ALPHA=float(os.environ.get('ALPHA','1')); CTS_V=float(os.environ.get('CTS_V','1')); BANDIT_GAMMA=float(os.environ.get('BANDIT_GAMMA','.1'))
def experiment(name,X,y,seed,drifting,T,drift):
    rng=np.random.default_rng(seed); start=np.random.default_rng(seed).integers(len(y)); d=X.shape[1]
    P=np.repeat(np.eye(d)[None],K,axis=0); theta=np.zeros((K,d)); rewards=np.empty(T,np.int8)
    for t in range(T):
        i=(start+t)%len(y); x=X[i].astype(float); target=(y[i]+(t//drift if drifting else 0))%K
        if name=='Banditron':
            pred=int(np.argmax(theta@x)); q=np.full(K,BANDIT_GAMMA/K); q[pred]+=1-BANDIT_GAMMA; a=rng.choice(K,p=q)
            r=int(a==target); theta[pred]-=x; theta[a]+=r/q[a]*x
        else:
            u=P@x; var=np.maximum(np.sum(u*x,axis=1),0); mu=theta@x
            # Independent per-arm Gaussian posterior scores, equivalent to sampling weights for this context.
            scores=mu+ALPHA*np.sqrt(var) if name=='LinUCB' else mu+CTS_V*np.sqrt(var)*rng.standard_normal(K)
            a=int(np.argmax(scores)); r=int(a==target); gain=u[a]/(1+var[a]); theta[a]+=gain*(r-mu[a]); P[a]-=np.outer(gain,u[a])
        rewards[t]=r
    return rewards,np.empty(0)

import hashlib, json, time
from joblib import Parallel, delayed, parallel_config, cpu_count

def task(name, drifting, seed, X, y, out):
    path=out/f"{name}_{'Drift' if drifting else 'Stationary'}_seed{seed}.npz"
    if not path.exists():
        start=time.monotonic()
        r, diagnostics=experiment(name,X,y,seed,drifting,T,DRIFT)
        tmp=path.with_suffix(f'.{os.getpid()}.tmp')
        with open(tmp,'wb') as f: np.savez_compressed(f,rewards=r,diagnostics=diagnostics,seconds=time.monotonic()-start)
        os.replace(tmp,path)
    return str(path)

def main():
    X,y=load_data()
    config=dict(T=T,drift=DRIFT,seeds=SEEDS,models=NAMES,alpha=ALPHA,cts_v=CTS_V,bandit_gamma=BANDIT_GAMMA,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # out=Path.home()/'neuralbandit'/OUTPUT/hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    out=Path(__file__).resolve().parent / OUTPUT / hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    tasks=[(n,d,s) for n in NAMES for d in [False,True] for s in SEEDS]
    workers=min(int(os.environ.get('WORKERS','16')),cpu_count(),len(tasks))
    print('Output:',out,'Workers:',workers,flush=True)
    start=time.monotonic()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        paths=Parallel(n_jobs=workers,verbose=10)(delayed(task)(n,d,s,X,y,out) for n,d,s in tasks)
    rows=[]; diag=[]; curves={}
    for (n,d,s),path in zip(tasks,paths):
        with np.load(path) as z:
            r=z['rewards']; assert r.shape==(T,) and np.isin(r,[0,1]).all()
            rows.append(dict(model=n,setting='Drift' if d else 'Stationary',seed=s,accuracy=r.mean(),tail_accuracy=r[-min(100000,T):].mean(),reward=r.sum(),oracle_regret=T-r.sum(),seconds=float(z['seconds'])))
            if z['diagnostics'].size: diag.append(pd.DataFrame(z['diagnostics']).assign(model=n,setting='Drift' if d else 'Stationary',seed=s))
            key=(n,d); curves[key]=curves.get(key,0)+np.cumsum(1-r,dtype=np.int64)
    df=pd.DataFrame(rows); df.to_csv(out/'per_seed.csv',index=False)
    summary=df.groupby(['model','setting']).agg(accuracy=('accuracy','mean'),accuracy_sd=('accuracy','std'),tail_accuracy=('tail_accuracy','mean'),tail_sd=('tail_accuracy','std'),reward=('reward','mean'),oracle_regret=('oracle_regret','mean'))
    summary.to_csv(out/'summary.csv'); print(summary,flush=True)
    if diag: pd.concat(diag,ignore_index=True).to_csv(out/'diagnostics.csv',index=False)
    for d in [False,True]:
        plt.figure(figsize=(9,4)); steps=np.unique(np.r_[np.arange(0,T,max(1,T//10000)),T-1])
        for n in NAMES: plt.plot(steps+1,curves[n,d][steps]/len(SEEDS),label=n)
        if d:
            for j in range(DRIFT,T,DRIFT): plt.axvline(j,ls='--',alpha=.4)
        plt.legend(); plt.xlabel('Round'); plt.ylabel('Cumulative oracle regret'); plt.tight_layout(); plt.savefig(out/('drift.png' if d else 'stationary.png')); plt.close()
    print('Wall seconds:',time.monotonic()-start,flush=True)
if __name__=='__main__': main()
