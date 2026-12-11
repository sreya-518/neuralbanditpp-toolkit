import numpy as np
import pytest

from ncb.data import BanditDataset, dense_to_csr
from ncb.discounted import append_row, ridge_stream
from ncb.runner import RunSpec, run_one
from ncb.snapback import predict, restore_member, save_member, snapshot_distances, write_slot
from ncb.stage2 import run_table
from ncb.streams import make_stream, materialize, summarize


def dataset():
    rng=np.random.default_rng(10)
    x=rng.integers(0,2,(31,5)).astype(float)
    return BanditDataset('fixture',*dense_to_csr(x),rng.integers(0,7,31),5,7)


@pytest.mark.parametrize('seed',[0,1,2])
@pytest.mark.parametrize('kind,params',[
    ('committee',dict(hidden=[1,3],lrs=[.01,.1],ipw='none')),
    ('committee',dict(hidden=[1],lrs=[.3],replay_steps=1,replay_window=10)),
    ('linear',dict(width=.1)),('banditron',dict(gamma=.005))])
def test_rotation_table(seed,kind,params):
    ds=dataset()
    conventional=RunSpec('test',kind,params,drift_period=19,horizon=95,log_every=5,seed=seed)
    old=run_one(ds,conventional)
    table=make_stream('C1',seed,95,period=19)
    new=run_table(ds,conventional,table)
    for key in old:
        if key!='seconds':
            np.testing.assert_array_equal(new[key],old[key])
    assert new['seg_reward'].sum()==old['cum_reward'][-1]


@pytest.mark.parametrize('reference',[dict(),dict(oracle=True),dict(restart=True)])
@pytest.mark.parametrize('seed',[0,1,2])
def test_tc_identity(reference,seed):
    ds=dataset()
    small=dict(hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    tc=dict(**small,select='ewa',gamma=1e4,explore='igw',eta=.5,alpha=.001,ipw='none')
    new=run_one(ds,RunSpec('memory','memory',dict(**small,J=0,**reference),env='C0',
                           horizon=200,log_every=10,seed=seed))
    orig=run_one(ds,RunSpec('TC','committee',tc,horizon=200,log_every=10,seed=seed))
    for key in ('cum_reward','cum_regret','cum_explore'):
        np.testing.assert_array_equal(orig[key],new[key])
    if seed==0:
        np.testing.assert_array_equal(orig['weight_log'][9,0],new['trace'][0,0])


def test_discount_one_and_discounted_solve():
    rng=np.random.default_rng(0)
    for rho in [1.,.999]:
        d=4
        R=np.eye(d); z=np.zeros(d); theta=np.zeros(d); A=np.eye(d); b=np.zeros(d)
        for _ in range(40):
            x=rng.random(d); y=rng.integers(2)
            A=rho*A+np.outer(x,x); b=rho*b+x*y
            append_row(R,z,theta,x.copy(),float(y),rho**.5)
            np.testing.assert_allclose(theta,np.linalg.solve(A,b),rtol=1e-11,atol=1e-12)


def test_discount_one_matches_linucb():
    ds=dataset()
    for seed in [0,1,2]:
        q=dict(env='C1',horizon=95,log_every=5,seed=seed)
        table=make_stream('C1',seed,95,period=19)
        a=run_table(ds,RunSpec('ucb','linear',dict(width=.1),**q),table)
        b=run_table(ds,RunSpec('discount','discounted',dict(rho=1.,width=.1),**q),table)
        np.testing.assert_array_equal(a['cum_reward'],b['cum_reward'])


@pytest.mark.parametrize('seed', [0,1,2])
def test_random_features_match_undiscounted_ridge(seed):
    ds = dataset()
    dim, rounds = 6, 180
    projection = np.random.RandomState(20_000+seed).uniform(-.5,.5,(ds.n_features,dim))
    features = 1/(1+np.exp(-(ds.dense() @ projection)))
    rng = np.random.RandomState(30_000+seed)
    start = 3
    targets = ds.labels[(start+np.arange(rounds)) % ds.n]
    reward,_ = ridge_stream(*ds.csr(),targets,start,ds.n_arms,ds.n_features,
                            30_000+seed,1.,.1,dim,20_000+seed)
    gram = np.repeat(np.eye(dim)[None],ds.n_arms,axis=0)
    response = np.zeros((ds.n_arms,dim))
    expected = []
    for t,target in enumerate(targets):
        x = features[(start+t) % ds.n]
        scores = [x @ np.linalg.solve(gram[k],response[k]) for k in range(ds.n_arms)]
        probs = np.full(ds.n_arms,.005/ds.n_arms)
        probs[np.argmax(scores)] += .995
        arm = np.searchsorted(np.cumsum(probs),rng.uniform(),side='right')
        hit = int(arm == target)
        gram[arm] += np.outer(x,x)
        response[arm] += hit*x
        expected.append(hit)
    np.testing.assert_array_equal(reward,expected)


@pytest.mark.parametrize('seed', [0,1,2])
def test_cached_frozen_votes_preserve_write_distances(seed):
    ds = dataset()
    rng = np.random.default_rng(seed)
    offsets = np.array([0,1,4])
    w1 = rng.normal(size=(ds.n_arms,ds.n_features,4))
    w2 = rng.normal(size=(ds.n_arms,4))
    bank1 = rng.normal(size=(2,ds.n_arms,ds.n_features,3))
    bank2 = rng.normal(size=(2,ds.n_arms,3))
    sources = np.array([1,0])
    start, t, B = 17,28,5
    cached = np.empty((B,2,ds.n_arms))
    scratch = np.empty(3)
    for u in range(t-B+1,t+1):
        i = (start+u) % ds.n
        for slot,m in enumerate(sources):
            for k in range(ds.n_arms):
                cached[u%B,slot,k] = predict(bank1[slot],bank2[slot],0,offsets[m+1]-offsets[m],
                    ds.indices,ds.values,ds.indptr[i],ds.indptr[i+1],k,scratch)
    actual, reference = np.empty(2), np.empty(2)
    args = (t,B,start,*ds.csr(),1,2,offsets,w1,w2,bank1,bank2,sources,scratch)
    snapshot_distances(*args,actual,cached)
    snapshot_distances(*args,reference,np.empty((0,2,ds.n_arms)))
    np.testing.assert_array_equal(actual,reference)


def test_saved_predictions_and_recall():
    rng=np.random.default_rng(2)
    w1=rng.random((2,4,3)); w2=rng.random((2,3)); off=np.array([0,1,3])
    banks1=np.empty((1,2,4,2)); banks2=np.empty((1,2,2)); src=np.zeros(1,dtype=int)
    ids=np.array([0,2]); vals=np.ones(2); scratch=np.zeros(2)
    save_member(0,1,off,w1,w2,banks1,banks2,src)
    before=predict(w1,w2,1,2,ids,vals,0,2,1,scratch)
    w1[:,:,1:]+=3.; w2[:,1:]-=2.
    assert before==predict(banks1[0],banks2[0],0,2,ids,vals,0,2,1,scratch)
    weights=np.array([.2,.1,.7]); logs=np.log(weights)
    restore_member(0,off,w1,w2,banks1,banks2,src,weights,logs)
    np.testing.assert_array_equal(w1[:,:,1:],banks1[0])
    np.testing.assert_array_equal(w2[:,1:],banks2[0])
    np.testing.assert_allclose(weights,[.2,.4,.4])
    np.testing.assert_array_equal(logs,np.log(weights))


def test_write_skip_replace_evict():
    d=np.array([.2,.8]); current=np.array([.1,.3]); stored=np.array([.1,.4])
    assert write_slot(0,2,d,.5,.2,current,stored)==(0,False)
    assert write_slot(2,2,d,.5,.05,current,stored)==(0,True)
    assert write_slot(2,2,d,.5,.11,current,stored)==(-1,True)
    assert write_slot(2,2,d,.05,.2,current,stored)==(1,False)
    assert write_slot(2,2,d,.05,.5,current,stored)==(-1,False)


def test_c4_permutations_and_exact_boundaries():
    s=make_stream('C4',1,51,span=(5,5))
    labels=np.arange(7)
    target,share=materialize(s,labels,0,51)
    for i,perm in enumerate(s.permutations):
        assert sorted(perm)==list(range(7))
        if i>=3:
            assert (s.permutations[i-3]!=perm).sum()==2
            assert s.permutations[i-3,1]==perm[1]
    logged=summarize(s,target==0,share)
    assert logged['seg_reward'].sum()==(target==0).sum()
    np.testing.assert_array_equal(logged['seg_visit'][:7],[1,1,1,2,2,2,3])


@pytest.mark.parametrize('seed',[0,1,2])
def test_snapshot_bank_on_recurrent_table(seed):
    ds=dataset()
    s=make_stream('C3',seed,120,span=(20,20))
    p=dict(P=10,J=2,B=5,R=2,tau=0.,skip=False,min_reward=0.,distance_log=True,
           hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    result=run_table(ds,RunSpec('bank','memory',p,env='C3',horizon=120,log_every=5,seed=seed),s)
    assert result['writes'].sum()>=2
    assert result['snapshots'].max()==2
    assert result['seg_reward'].sum()==result['cum_reward'][-1]
    distances=result['distance_pairs']
    valid=distances[np.isfinite(distances[:,4])]
    assert len(valid)>0 and ((valid[:,4]>=0)&(valid[:,4]<=1)).all()
    assert np.isin(valid[:,2:4],[0,3]).all()


@pytest.mark.parametrize('seed',[0,1,2])
def test_oracle_recurrent_and_restart(seed):
    ds=dataset()
    s=make_stream('C3',seed,250,span=(50,50))
    p=dict(J=0,hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    for mode in ['oracle','restart']:
        result=run_table(ds,RunSpec(mode,'memory',dict(p,**{mode:True}),horizon=250,log_every=5,seed=seed),s)
        assert result['seg_reward'].sum()==result['cum_reward'][-1]
        assert (result['snapshots']==0).all()
        if mode=='oracle':
            assert result['stored_params'][-1]>result['stored_params'][0]


def test_gate_keeps_heldout_out_of_development_and_requires_commit(monkeypatch):
    from ncb import stage2_experiments as exp

    for method in [exp.cal,exp.tune,exp.references,lambda seeds: exp.gate(1,seeds)]:
        with pytest.raises(ValueError,match='requires seeds'):
            method(seeds=[10])
    monkeypatch.setattr(exp,'preregistration_committed',lambda: False)
    with pytest.raises(ValueError,match='commit'):
        exp.confirm()


def test_stage2_blinding_padded_segments_and_threshold(tmp_path,monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import report_stage2 as report
    from stage2_control import estimate_tau, revisited, total

    for stream in ('C2','C4'):
        folder=tmp_path/'checkpoints'/'stage2_baselines'/stream/'TC'
        folder.mkdir(parents=True)
        (folder/'10.npz').write_bytes(b'Opening this blinded checkpoint would fail.')
    monkeypatch.setattr(report,'RESULT',tmp_path)
    assert not report.read_runs(False)
    row=dict(seg_start=np.array([0,10,-1]),seg_end=np.array([10,20,-1]),
             seg_reward=np.array([9.,9.,np.nan]),seg_visit=np.array([1,2,-1]))
    assert total(row)==pytest.approx(.6)
    assert revisited(row)==pytest.approx(.3)
    same=np.array([.1,.3,.4,.6])
    different=np.array([.2,.5,.7])
    result=estimate_tau(same,different)
    possible=np.linspace(0,1,101)
    best=min(int((same>=v).sum()+(different<v).sum()) for v in possible)
    assert result['overlap'] and result['mistakes']==best
