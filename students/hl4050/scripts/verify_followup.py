"""Independent threshold and cohort checks for the follow-up numerical appendix."""
import csv
from pathlib import Path
import json
import subprocess
import numpy as np

repo = Path(__file__).resolve().parents[1]
materials=repo/'paper_materials'
numbers=json.loads((materials/'key_numbers.json').read_text())
original=json.loads(subprocess.check_output(['git','show','final-results:paper_materials/key_numbers.json'], cwd=repo))
assert set(numbers)==set(original)|{'datasets','stage2_second'}
assert all(numbers[k]==v for k,v in original.items())
data=numbers['datasets']
for h in data['hypotheses']:
    comparisons=[r for r in data['paired'] if (r['dataset'],r['stream'])==(h['dataset'],h['stream']) and r['method']!='F7 per arm']
    assert len(comparisons)==9
    if all(r['n']==10 for r in comparisons):
        passed=sum(r['lo95']>0 for r in comparisons)
        assert h['passed']==passed and h['verdict']==('pass' if passed==9 else 'fail')
s=numbers['stage2_second']
with (repo/'logs/snapback_tuning_second.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(s['gate'])
for index,r in enumerate(rows):
    got=s['gate'][index]
    closure=(float(r['C3_TC'])-float(r['C3_SnapBack']))/(float(r['C3_TC'])-float(r['C3_oracle']))
    ratio=float(r['C0_SnapBack'])/float(r['C0_TC'])
    np.testing.assert_allclose([got['H1_gap_closed'],got['H2_regret_ratio']],[closure,ratio],atol=1e-12)
    assert [got['H1_pass'],got['H2_pass']]==[closure>=.5,ratio<=1.02]
# Recompute each per-seed estimate directly from the experiments' reward arrays.
def regret(stream,method,seed,returns=False):
    if method in ('SnapBack','No recall','Configuration 5'):
        exp='stage2_second_confirm'
    elif stream in ('C0','C1') and method=='TC':
        exp='stage1_core'
    else:
        exp='stage2_baselines'
    with np.load(repo/'results/checkpoints'/exp/stream/method/f'{seed}.npz') as z:
        if not returns:
            T=2500000 if stream in ('C0','C1') else 2000000
            return int(93*T-100*int(z['cum_reward'][-1]))
        ix=z['seg_visit']>1
        durations=(z['seg_end']-z['seg_start'])[ix]
        return int(93*durations.sum()-100*z['seg_reward'][ix].sum())

assert len(s['hypotheses'])==7
for r in s['hypotheses']:
    if r['n']!=10:
        assert r['outcome']=='untested'
        continue
    h,stream=r['hypothesis'],r['stream']
    seeds=range(10,20)
    margin=[]
    ratio=None
    if h in ('H1','H2'):
        num=den=0
    if h=='H4':
        best=min(['Discounted LinUCB','Random-feature ridge'],key=lambda name:sum(regret(stream,name,i) for i in seeds))
        assert r['comparator']==best
    for i in seeds:
        sb=regret(stream,'SnapBack',i,h in ('H1','H3'))
        if h=='H1':
            tc=regret(stream,'TC',i,True); oracle=regret(stream,'Oracle memory',i,True)
            num+=tc-sb; den+=tc-oracle
            v=(2*(tc-sb)-(tc-oracle))/200
        elif h=='H2':
            tc=regret(stream,'TC',i)
            num+=sb; den+=tc
            v=(102*tc-100*sb)/10000
        elif h=='H3':
            v=(regret(stream,'TC',i,True)-sb)/100
        else:
            v=(regret(stream,best,i)-sb)/100
        margin.append(v)
    values=np.asarray(margin)
    if h in ('H1','H2'):
        np.testing.assert_allclose(r['ratio'],num/den)
    avg=values.mean(); width=2.262*values.std(ddof=1)/np.sqrt(10)
    np.testing.assert_allclose([r['mean_margin'],r['lo95'],r['hi95']],[avg,avg-width,avg+width])
    meets=lambda value: value>=0 if h in ('H1','H2') else value>0
    assert r['wins']==int(meets(values).sum()) and r['outcome']==('pass' if meets(avg) else 'fail')
for h,val in s['outcomes'].items():
    subs=[r['outcome'] for r in s['hypotheses'] if r['hypothesis']==h]
    assert val==('fail' if 'fail' in subs else 'pass' if all(x=='pass' for x in subs) else 'untested')
for e in s['ablations']:
    if e['n']!=10: continue
    x=np.array([(regret(e['stream'],e['method'],i)-regret(e['stream'],'SnapBack',i))/100 for i in range(10,20)])
    width=2.262*x.std(ddof=1)/np.sqrt(10)
    np.testing.assert_allclose([e['mean'],e['lo95'],e['hi95']],[x.mean(),x.mean()-width,x.mean()+width])
    assert int((x>0).sum())==e['frozen_wins']
assert all(r['workers']==1 and r['seed']==10 and r['rounds']==200000 and r['seconds']>0 for r in s['costs'])
for fig in ['datasets_regret',*s['figures']]:
    assert (materials/f'{fig}.png').read_bytes().startswith(b'\x89PNG')
    assert (materials/f'{fig}.pdf').read_bytes().startswith(b'%PDF')
    assert (materials/f'{fig}.csv').stat().st_size>100
print('Verified historical JSON keys, dataset hypotheses, gate ratios and decisions, held-out paired means, intervals and wins, comparison selection, ablations, timings and figure bundles.')
