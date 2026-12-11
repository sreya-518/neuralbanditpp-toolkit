"""Dispatch table-driven runs through the standard simulator or the memory kernels."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from .discounted import ridge_stream
from .runner import paper_committee, run_one
from .snapback import simulate
from .streams import make_stream, materialize, summarize


def run_table(ds, spec, stream=None):
    t0 = perf_counter()
    T,seed = spec.horizon,spec.seed
    stream = stream or make_stream(spec.env,seed,T,arms=ds.n_arms)
    start = int(np.random.default_rng(10_000+seed).integers(ds.n))
    targets,affected = materialize(stream,ds.labels,start,T)
    p = spec.params
    extras = {}
    if spec.kind == 'memory':
        hidden, lrs = paper_committee()
        loss = [0]*len(hidden)
        if not p.get('squared_only'):
            hidden, lrs, loss = hidden*2, lrs*2, loss+[1]*len(hidden)
        # Optional mixed smaller architecture is used for kernel equivalence tests.
        hidden = np.array(p.get('hidden',hidden),dtype=np.int64)
        lrs = np.array(p.get('lrs',lrs),dtype=np.float64)
        loss = np.array(p.get('loss',loss),dtype=np.int64)
        if len(hidden)!=len(lrs) or len(hidden)!=len(loss):
            raise ValueError('one learning rate and loss are required for each member')
        slots,period = p.get('J',8),p.get('P',5000)
        trace = seed in (0,10)
        kernel = simulate
        options = ()
        if p.get('second'):
            from .snapback_second import simulate as kernel
            enabled = p.get('second_changes',True)
            options = (p.get('audit',False), enabled and p.get('vote_while_leading',False),
                       enabled and p.get('share_live_only',False), enabled and p.get('recall_distance',False))
        out = kernel(*ds.csr(),targets,start,ds.n_arms,ds.n_features,
                       stream.starts,stream.regimes,stream.max_segments,
                       hidden,lrs,loss,20_000+seed,30_000+seed,p.get('oracle',False),
                       p.get('restart',False),p.get('greedy',False),slots,period,
                       p.get('R',30),p.get('eps',.02),p.get('B',512),p.get('tau',0.),
                       p.get('recall',True),p.get('skip',True),p.get('min_reward',2/3),
                       p.get('distance_log',False),trace,*options)
        if p.get('audit'):
            extras['audit_totals'] = out[10]
        reward, explore = out[:2]
        names = ('writes','snapshots','stored_params','recognition','recalls','recall_events')
        extras.update(zip(names,out[2:8]))
        extras['trace'] = out[8] if trace else np.full((stream.max_segments,50,len(hidden)+slots),np.nan)
        if p.get('distance_log'):
            distances = np.full((T//period*slots,5),np.nan)
            distances[:len(out[9])] = out[9]
            extras['distance_pairs'] = distances
    elif spec.kind == 'discounted':
        reward,explore = ridge_stream(*ds.csr(),targets,start,ds.n_arms,ds.n_features,
                                     30_000+seed,p['rho'],p.get('width',.1),
                                     p.get('feature_count',0),20_000+seed)
    else:
        reward = np.zeros(T,dtype=np.uint8)
        res = run_one(ds,replace(spec,env='rotation',drift_period=0),table=(targets,reward))
        res.update(summarize(stream,reward,affected))
        return res
    ix = slice(spec.log_every-1,None,spec.log_every)
    hits = reward.cumsum()[ix]
    times = np.arange(1,len(hits)+1)*spec.log_every
    return dict(cum_reward=hits,cum_regret=times-hits,cum_explore=explore.cumsum()[ix],
                seconds=np.array(perf_counter()-t0),start=np.array(start),
                **extras, **summarize(stream,reward,affected))
