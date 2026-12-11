"""Shared encoder with one small nonlinear reward head per action.

An EXP3 selector chooses among the same 15 configurations as shared2.
Each action head is an 8-unit sigmoid MLP with a sigmoid output and no biases.
"""
import numpy as np
from numba import njit
from model import sigmoid, probabilities, draw


@njit(cache=True)
def features(row, trunk, width):
    z=np.zeros(trunk.shape[0]);active=np.flatnonzero(row)
    for h in range(width):
        v=0.
        for f in active:v+=trunk[h,f]*row[f]
        z[h]=sigmoid(v)
    return z


@njit(cache=True)
def head_forward(z, weights, output_weights, width):
    v=np.empty(output_weights.shape[0]);out=0.
    for n in range(len(v)):
        total=0.
        for h in range(width):total+=weights[n,h]*z[h]
        v[n]=sigmoid(total)
        out+=output_weights[n]*v[n]
    return v,sigmoid(out)


@njit(cache=True)
def update(row, action, reward, propensity, trunk, head_in, head_out, width, rate, cap):
    z=features(row,trunk,width)
    v,q=head_forward(z,head_in[action],head_out[action],width)
    delta=(reward-q)*q*(1-q)
    head_delta=np.empty(len(v))
    for n in range(len(v)):
        head_delta[n]=delta*head_out[action,n]*v[n]*(1-v[n])
    # Calculate all gradients before changing head weights.
    dz=np.zeros(trunk.shape[0])
    for h in range(width):
        for n in range(len(v)):dz[h]+=head_delta[n]*head_in[action,n,h]
        dz[h]*=z[h]*(1-z[h])
    # Use the same optional inverse-probability cap as the linear-head model.
    multiplier=1./propensity
    if cap>0.:multiplier=min(multiplier,cap)
    step=rate*multiplier
    active=np.flatnonzero(row)
    for h in range(width):
        for f in active:trunk[h,f]+=step*dz[h]*row[f]
    for n in range(len(v)):
        for h in range(width):head_in[action,n,h]+=step*head_delta[n]*z[h]
        head_out[action,n]+=step*delta*v[n]


@njit(cache=True)
def nonlinear_run(x,y,order,start,rounds,sizes,rates,seed,gamma=.005,
                  model_gamma=.1,drift_every=0,cap=100.,head_width=8):
    np.random.seed(seed)
    m=len(sizes);k=7;maximum=np.max(sizes)
    trunks=np.random.uniform(-.5,.5,(m,maximum,x.shape[1]))
    head_in=np.random.uniform(-.5,.5,(m,k,head_width,maximum))
    head_out=np.random.uniform(-.5,.5,(m,k,head_width))
    logw=np.zeros(m);selections=np.zeros(m,dtype=np.int64)
    rewards=np.zeros(rounds,dtype=np.uint8)
    for t in range(rounds):
        idx=order[(start+t)%len(order)];row=x[idx]
        pm=probabilities(logw,model_gamma);chosen=draw(pm);selections[chosen]+=1
        # Share the encoder output, then score each action with its own MLP head.
        z=features(row,trunks[chosen],sizes[chosen]);scores=np.empty(k)
        for action in range(k):
            _,scores[action]=head_forward(z,head_in[chosen,action],head_out[chosen,action],sizes[chosen])
        p=np.full(k,gamma/k);p[np.argmax(scores)]+=1.-gamma
        action=draw(p)
        label=(int(y[idx])+(t//drift_every if drift_every else 0))%k
        reward=1. if action==label else 0.
        rewards[t]=int(reward)
        # Feed the selected action's reward to each configuration.
        for j in range(m):
            update(row,action,reward,p[action],trunks[j],head_in[j],head_out[j],sizes[j],rates[j],cap)
        logw[chosen]+=model_gamma*reward/(m*pm[chosen]);logw-=np.max(logw)
    return rewards,logw,selections


def parameter_count(sizes,dimension,actions=7,head_width=8):
    return int(sum(dimension*int(width)+actions*head_width*(int(width)+1) for width in sizes))
