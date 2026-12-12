import os
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
# CHECKPOINT_DIR=Path.home()/"neuralbandit"/"checkpoints"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True,exist_ok=True)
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
# Tiny synthetic smoke test (no network required once definitions are loaded).
xs=np.random.default_rng(0).random((20,94)); ys=np.arange(20)%K
for name in ['Random','NB1','NB2','NB3']:
    r=run(name,xs,ys,42,True,20,10)
    assert r.shape==(20,) and np.isin(r,[0,1]).all()
print('Smoke test passed')

import hashlib
import json

# Identify the experiment configuration
config = {
    "T": T,
    "DRIFT": DRIFT,
    "GRID": GRID,
    "GAMMA": GAMMA,
    "GAMMA_MODEL": GAMMA_MODEL,
    "FAST": FAST,
    "version": "V1"
}

config_id = hashlib.sha256(
    json.dumps(config, sort_keys=True).encode()
).hexdigest()[:16]

save_dir = CHECKPOINT_DIR / config_id
save_dir.mkdir(parents=True, exist_ok=True)

from joblib import Parallel, delayed, parallel_config, cpu_count
from threadpoolctl import threadpool_limits
N_JOBS = min(int(os.environ.get("WORKERS", "16")), cpu_count())

def run_saved(name, drifting, seed, X, y):
    setting = "Drift" if drifting else "Stationary"
    path = save_dir / f"{name}_{setting}_seed{seed}.npy"
    if path.exists():
        rewards = np.load(path, allow_pickle=False)
        if rewards.shape != (T,) or rewards.dtype != np.int8 or not np.isin(rewards, [0,1]).all():
            raise ValueError(f"Invalid checkpoint: {path}")
    else:
        with threadpool_limits(limits=1):
            rewards = run(name, X, y, seed, drifting, T, DRIFT)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(temp, "wb") as f:
            np.save(f, rewards)
        os.replace(temp, path)
    return str(path)

results = {}
tasks = [(name,d,s) for name in ['NB3','NB2','NB1','Random'] for d in [False,True] for s in SEEDS]
with parallel_config(backend="loky", inner_max_num_threads=1):
    paths = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_saved)(name,d,s,X,y) for name,d,s in tasks)
for (name,d,seed),path in zip(tasks,paths):
    results.setdefault((d,name),[]).append(np.load(path))
results = {k:np.stack(v) for k,v in results.items()}
rows=[]
for (drifting,name),r in results.items():
    # tail=min(100000, max(1,T//5)) if FAST else min(100000,T)
    tail = min(100000, T)
    rows.append(dict(setting='Drift' if drifting else 'Stationary',model=name,accuracy=r.mean(),tail_accuracy=r[:,-tail:].mean(),reward=r.sum(axis=1).mean(),oracle_regret=(1-r).sum(axis=1).mean()))
summary=pd.DataFrame(rows)
print(summary.to_string(index=False), flush=True)
for drifting in [False,True]:
    plt.figure(figsize=(9,4))
    for (d,name),r in results.items():
        if d==drifting:
            steps = np.unique(np.r_[np.arange(0,T,max(1,T//10000)), T-1])
            curve = np.cumsum(len(r)-r.sum(axis=0),dtype=np.int64)/len(r)
            plt.plot(steps+1,curve[steps],label=name)
    if drifting:
        for t in range(DRIFT,T,DRIFT): plt.axvline(t,ls='--',alpha=.4)
    plt.title('Drifting' if drifting else 'Stationary'); plt.xlabel('Round'); plt.ylabel('Cumulative oracle regret'); plt.legend(); plt.savefig(save_dir / ("drift.png" if drifting else "stationary.png"), dpi=150); plt.close()



# files.download('neuralbandit_summary.csv')
# files.download('neuralbandit_rewards.npz')

summary.to_csv(
    save_dir / 'neuralbandit_summary.csv',
    index=False
)

np.savez_compressed(
    save_dir / 'neuralbandit_rewards.npz',
    **{f'{d}_{m}': r for (d, m), r in results.items()}
)