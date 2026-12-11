from dataclasses import replace

import numpy as np
import pytest

from ncb.runner import RunSpec, run_one
from ncb.snapback_audit import AUDIT_FIELDS, live_share, shadow_write
from test_stage2 import dataset


def test_shadow_share_and_new_slot():
    weights = np.array([.2,.3,.5,0.])
    logs = np.log([.2,.3,.5,1.])
    live_share(logs,weights,2,3)
    np.testing.assert_allclose(weights[:3],[.2003,.3002,.4995])
    shadow_write(weights,logs,3,3,4)
    np.testing.assert_allclose(weights.sum(),1)
    assert weights[3] == pytest.approx(.001/4)
    shadow_write(weights,logs,2,4,4)
    np.testing.assert_allclose(weights,np.exp(logs))
    assert weights[2] == pytest.approx(.001/4)
    logs[3] = -10000.
    live_share(logs,weights,2,4)
    assert np.isfinite(logs).all() and weights[3] == 0.


@pytest.mark.parametrize('seed',[0,1,2])
def test_coupled_audit_leaves_every_original_output_intact(seed):
    p=dict(P=10,J=2,B=5,R=1,tau=.02,skip=False,min_reward=0.,distance_log=True,
           hidden=[1,3],lrs=[.1,.5],loss=[0,1])
    old=RunSpec('base','memory',p,env='C0',horizon=450,log_every=5,seed=seed)
    ds=dataset()
    first=run_one(ds,old)
    second=run_one(ds,replace(old,params=dict(p,second=True,audit=True)))
    for name,value in first.items():
        if name != 'seconds':
            np.testing.assert_array_equal(second[name],value)
    audit=dict(zip(AUDIT_FIELDS,second['audit_totals']))
    assert audit['actual_hits'] == second['cum_reward'][-1]
    assert audit['recalls'] == sum(second['recalls'])
    assert audit['rounds_with_bank'] == old.horizon-p['P']
    assert 0 < audit['actual_snapshot_mass_sum'] <= old.horizon
