from dataclasses import replace

import numpy as np
import pytest

from ncb.runner import RunSpec, run_one
from ncb.snapback import snapshot_distances
from ncb.snapback_second_rules import source_far, voting_scores
from ncb.stage2_experiments import gate_params
from ncb.stage2_second_experiments import params
from test_stage2 import dataset


@pytest.mark.parametrize('index',[1,2,3])
@pytest.mark.parametrize('seed',[0,1,2])
def test_each_variant_without_slots_is_tc(index,seed):
    ds=dataset()
    small=dict(hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    p=dict(params(index),**small,J=0)
    tc=dict(**small,select='ewa',explore='igw',gamma=1e4,eta=.5,alpha=.001,ipw='none')
    spec=RunSpec('new','memory',p,env='C0',horizon=600,log_every=1,seed=seed)
    actual=run_one(ds,spec)
    expected=run_one(ds,replace(spec,kind='committee',params=tc))
    for name in ('cum_reward','cum_regret','cum_explore'):
        np.testing.assert_array_equal(actual[name],expected[name])


@pytest.mark.parametrize('index',[1,2,3])
@pytest.mark.parametrize('seed',[0,1,2])
def test_disabling_each_variant_reproduces_config_five_with_writes(index,seed):
    small=dict(hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    cfg=RunSpec('5','memory',dict(gate_params(5),**small),env='C0',
                horizon=25_000,log_every=1,seed=seed)
    ds=dataset()
    base=run_one(ds,cfg)
    tested=run_one(ds,replace(cfg,params=dict(params(index),**small,second_changes=False)))
    assert base['writes'][0] >= 1
    for k in base:
        if k!='seconds':
            np.testing.assert_array_equal(tested[k],base[k])


def test_vote_suppression_renormalizes_live_scores_and_ties_vote():
    out=np.array([[1.,0.],[0.,1.],[0.,1.]])
    scores=np.zeros(2)
    for w,expected in [([.45,.20,.35],[.45/.65,.20/.65]),([.4,.2,.4],[.4,.6]),
                       ([.1,.3,.6],[.1,.9])]:
        voting_scores(out,np.array(w),2,3,True,scores)
        np.testing.assert_allclose(scores,expected)
    voting_scores(out,np.array([.45,.20,.35]),2,3,False,scores)
    np.testing.assert_allclose(scores,[.45,.55])


def test_v3_rejects_near_sources_and_v1_still_recalls():
    ds=dataset()
    p=dict(params(1),P=10,R=1,B=8,tau=1.,skip=False,min_reward=0.,J=2,
           hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    spec=RunSpec('bank','memory',p,env='C0',horizon=5000,log_every=10,seed=0)
    old=run_one(ds,spec)
    new=run_one(ds,replace(spec,params=dict(p,recall_distance=True)))
    assert old['recalls'][0]>0
    assert new['recalls'][0]==0


@pytest.mark.parametrize('use_history',[True,False])
def test_v3_cached_bounds_match_exact_write_distance(use_history):
    from ncb.snapback import predict
    rng=np.random.default_rng(2)
    ds=dataset()
    arms,d=ds.n_arms,ds.n_features
    B=11
    start=2
    offsets=np.array([0,1,4])
    w1=rng.normal(size=(arms,d,4)); w2=rng.normal(size=(arms,4))
    bank1=rng.normal(size=(1,arms,d,3)); bank2=rng.normal(size=(1,arms,3))
    src=np.array([1]); scratch=np.empty(3)
    history=np.empty((B if use_history else 0,1,arms))
    no_history=np.empty((0,0,0))
    written=np.full(1,-1); restored=np.full(2,-1); trained=np.full(arms,-1)
    times=np.full((1,arms),-1); means=np.zeros((1,arms)); distances=np.empty(1)
    for t in range(80):
        i=(start+t)%ds.n
        if use_history:
            for k in range(arms):
                history[t%B,0,k]=predict(bank1[0],bank2[0],0,3,ds.indices,ds.values,
                                           ds.indptr[i],ds.indptr[i+1],k,scratch)
        k=rng.integers(arms)
        trained[k]=t
        w2[k]+=rng.normal(size=4)*.01
        snapshot_distances(t,B,start,*ds.csr(),1,1,offsets,w1,w2,bank1,bank2,src,scratch,
                           distances,no_history)
        args=(t,B,start,*ds.csr(),0,offsets,w1,w2,bank1,bank2,src,scratch,history)
        for tau in [.1,.3,.4,distances[0]+1e-8,distances[0],distances[0]-1e-8]:
            far=source_far(*args,tau,written,restored,trained,times,means)
            assert far==(distances[0]>tau)
        if t==37:
            written[0]=t
            bank2[0]=rng.normal(size=(arms,3))


@pytest.mark.parametrize('index,extra',[(2,'share_live_only'),(3,'recall_distance')])
def test_optional_change_disabled_gives_v1_with_memory(index,extra):
    small=dict(P=10,J=2,R=1,B=8,tau=.02,skip=False,min_reward=0.,
               hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    ds=dataset()
    spec=RunSpec('bank','memory',dict(params(1),**small),env='C0',horizon=1000,log_every=5,seed=1)
    ref=run_one(ds,spec)
    new=run_one(ds,replace(spec,params=dict(params(index),**small,**{extra:False})))
    for name in ref:
        if name!='seconds':
            np.testing.assert_array_equal(new[name],ref[name])


def test_v2_snapshot_floor_decays_when_predictors_are_identical():
    small=dict(P=100,J=1,R=500,B=8,tau=1.,skip=False,
               hidden=[1],lrs=[0.],loss=[0])
    ds=dataset()
    spec=RunSpec('bank','memory',dict(params(1),**small),env='C0',horizon=201,log_every=1,seed=0)
    first=run_one(ds,spec)
    second=run_one(ds,replace(spec,params=dict(params(2),**small)))
    floor=.001/2
    for r in (first,second):
        assert r['trace'][0,0,1]==pytest.approx(floor)
    assert first['trace'][0,1,1]==pytest.approx(.5*(1-.999**100)+floor*.999**100)
    assert second['trace'][0,1,1]==pytest.approx(floor*.999**100)
