"""Check Stage II decisions and the report against isolated stored fixtures."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from ncb import stage2_experiments as experiments
from ncb.streams import make_stream


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import report_stage2
    import stage2_control
    return report_stage2,stage2_control


def test_ten_seed_interval_uses_appendix_multiplier(modules):
    report,_=modules
    # Both examples have mean one and standard error one.
    assert report.estimate([0]*9+[10])==pytest.approx((1,1-2.262,1+2.262),abs=1e-12)
    assert report.estimate([0,0,3])==pytest.approx((1,1-4.302652729749464,1+4.302652729749464),abs=1e-12)


def test_exact_oracle_tie_and_two_percent_boundary(modules,monkeypatch):
    report,control=modules
    lengths=np.array([128436,103781,127692,116239,111385,73841,120360,81088])
    ends=np.cumsum(lengths)
    hits=np.array([73170,74523,112666,99602,89734,21185,112373,55159])
    tc=dict(seg_start=np.r_[0,ends[:-1]],seg_end=ends,seg_visit=np.full(8,2),seg_reward=hits)
    oracle_hits=hits.copy()
    oracle_hits[0]+=hits[-1]
    oracle_hits[-1]=0
    oracle=dict(tc,seg_reward=oracle_hits)
    snap=dict(tc,recognition=np.full(8,-1),recall_events=np.full((1,4),-1))
    c0=dict(seg_start=np.array([0]),seg_end=np.array([1000]),seg_visit=np.array([1]),
            seg_reward=np.array([830]))
    cases={'C3/TC':tc,'C3/Oracle memory':oracle,'C3/SnapBack':snap,
           'C0/TC':c0,'C0/SnapBack':dict(c0,seg_reward=np.array([828]))}
    monkeypatch.setattr(control,'devrun',lambda experiment,label,seed: cases[label])
    monkeypatch.setattr(control,'gate_params',lambda i: {})
    gate=control.gate_result(1)
    assert gate['H1_gap_closed'] is None and not gate['H1_pass']
    assert gate['H2_regret_ratio']==1.02 and gate['H2_pass']
    runs=defaultdict(dict)
    for label,row in cases.items():
        runs[tuple(label.split('/'))]={s:row for s in report.SEEDS}
    outcomes={(r['hypothesis'],r['stream']):r for r in report.hypotheses(runs)}
    assert outcomes['H1','C3']['outcome']=='fail' and outcomes['H1','C3']['ratio'] is None
    h2=outcomes['H2','C0']
    assert (h2['outcome'],h2['wins'],h2['mean_margin'])==('pass',10,0)
    # The smallest possible positive aggregate oracle improvement is one reward.
    runs['C3','Oracle memory'][10]=dict(tc,seg_reward=hits+np.eye(1,8,1,dtype=int)[0])
    runs['C3','SnapBack'][10]=runs['C3','Oracle memory'][10]
    h1=next(r for r in report.hypotheses(runs) if (r['hypothesis'],r['stream'])==('H1','C3'))
    assert (h1['outcome'],h1['ratio'])==('pass',1)


def test_preregistration_requires_exact_committed_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(experiments,'ROOT',tmp_path)
    memo='docs/PREREGISTRATION_stage2.md'
    frozen='configs/stage2_frozen.json'
    committed={memo:b'Frozen validation.\n',frozen:b'{"tau":0.1}\n'}
    for filename,data in committed.items():
        path=tmp_path/filename
        path.parent.mkdir()
        path.write_bytes(data)
    def mock_history(args,**kwargs):
        assert args[:2]==['git','show'] and kwargs['cwd']==tmp_path
        return SimpleNamespace(returncode=0,stdout=committed[args[-1].removeprefix('HEAD:').removeprefix('./')])
    monkeypatch.setattr(experiments,'subprocess',SimpleNamespace(run=mock_history))
    assert len(experiments.confirm(seeds=[10])[1])==20
    for filename in (memo,frozen):
        (tmp_path/filename).write_bytes(committed[filename]+b' ')
        with pytest.raises(ValueError,match='commit'):
            experiments.confirm(seeds=[10])
        (tmp_path/filename).write_bytes(committed[filename])


def fixture_row(stream,method,seed):
    horizon,cadence=(2_500_000,5_000) if stream in ('C0','C1') else (2_000_000,1_000)
    segments=make_stream(stream,seed,horizon)
    n=len(segments.starts)
    ends=np.r_[segments.starts[1:],horizon]
    lengths=ends-segments.starts
    visits=np.array([1+sum(segments.regimes[:i]==r) for i,r in enumerate(segments.regimes)])
    returns=visits>1
    extra={'Oracle memory':60*returns,'SnapBack':35*returns,'Discounted LinUCB':5,
           'Random-feature ridge':3,'No recall':12*returns}.get(method,0)
    hits=lengths//2+extra
    # Include a padded segment, as in a max-size production batch.
    row=dict(seg_start=np.r_[segments.starts,-1],seg_end=np.r_[ends,-1],seg_regime=np.r_[segments.regimes,-1],
             seg_visit=np.r_[visits,0],seg_reward=np.r_[hits,0],affected_share=np.r_[np.zeros(n),np.nan])
    t=np.arange(cadence,horizon+1,cadence)
    k=np.searchsorted(ends,t,side='left')
    row['cum_reward']=np.r_[0,np.cumsum(hits)][k]+(t-segments.starts[k])*hits[k]//lengths[k]
    acc=np.full((n+1,40),np.nan)
    acc[np.flatnonzero(returns)]=.65
    row['return_accuracy']=acc
    if method=='SnapBack':
        delay=np.full(n+1,-1)
        recalls=np.zeros(n+1,int)
        events=np.full((4,4),-1)
        weights=np.full((n+1,50,32),np.nan) if seed in (0,10) else None
        if returns.any():
            j=np.flatnonzero(returns)[0]
            delay[j],recalls[j]=23,2
            for i,rg in enumerate((segments.regimes[j],(segments.regimes[j]+1)%7)):
                events[i]=[segments.starts[j]+30+i,j,rg,i]
            if weights is not None:
                weights[j,:,:]=1/32
        row.update(writes=np.ones(n+1),snapshots=np.full(n+1,2),stored_params=np.full(n+1,100),
                   recognition=delay,recalls=recalls,recall_events=events)
        if weights is not None:
            row['trace']=weights
    return row


@pytest.mark.parametrize('passed',[True,False],ids=['passing-gate','negative-gate'])
def test_stored_fixtures_to_stage2_archive(tmp_path,monkeypatch,modules,passed):
    report,control=modules
    for name,directory in [('ROOT',''),('RESULT','results'),('MATERIAL','paper_materials'),('REPORT','reports')]:
        monkeypatch.setattr(report,name,tmp_path/directory)
    monkeypatch.setattr(report,'preregistration_committed',lambda:passed)
    monkeypatch.setattr(report,'included',lambda:{})
    configs=tmp_path/'configs'
    configs.mkdir()
    # A leftover file on a negative branch must never authorize confirmation reads.
    (configs/'stage2_frozen.json').write_text('{"J":2}')
    if not passed:
        (configs/'stage2_negative.json').write_text('{"configurations_tried":1}')
    (configs/'stage2_threshold.json').write_text(json.dumps(control.estimate_tau(np.array([.1,.2]),np.array([.4,.5]))))
    gate=dict(configuration=1,parameters='{"tau":0.2}',H1_gap_closed=.6 if passed else .4,H2_regret_ratio=.99,H1_pass=passed,
              H2_pass=True,revisits=7,unrecognized=1,mean_recognition_delay=100,recalls=2,wrong_recalls=1)
    control.write_csv(tmp_path/'logs'/'snapback_tuning.csv',[gate])
    control.write_csv(tmp_path/'logs'/'stage2_discounts.csv',[dict(method='Discounted LinUCB',rho=.999,summed_regret=1)])
    checkpoints=report.RESULT/'checkpoints'
    for stream in report.STREAMS:
        methods=report.BASE if stream in ('C2','C3','C4') else [m for m in report.BASE if m not in ('Oracle memory','Replay','Restart')]
        if passed:
            methods=methods+['SnapBack']+(report.ABLATIONS if stream in ('C2','C3','C4') else [])
        for method in methods:
            exp='stage2_confirm' if method in ['SnapBack',*report.ABLATIONS] else 'stage2_baselines'
            path=checkpoints/exp/stream/method
            path.mkdir(parents=True)
            for seed in sorted(report.SEEDS):
                row=fixture_row(stream,method,seed)
                if stream in ('C0','C1') and method=='TC':
                    row={'cum_reward':row['cum_reward']}
                np.savez_compressed(path/f'{seed}.npz',**row)
    development=checkpoints/'stage2_gate_01'/'C3'/'SnapBack'/'0.npz'
    development.parent.mkdir(parents=True)
    if passed:
        development.write_bytes(b'The held-out trace takes priority. Do not read this fallback.')
    else:
        np.savez_compressed(development,**fixture_row('C3','SnapBack',0))
        path=checkpoints/'stage2_confirm'/'C3'/'SnapBack'
        path.mkdir(parents=True)
        (path/'10.npz').write_bytes(b'Confirmation is forbidden after a negative gate.')
        report.MATERIAL.mkdir()
        (report.MATERIAL/'stage2_weights.pdf').write_bytes(b'Old figure from another report.')
    archive=tmp_path/'stage2.zip'
    monkeypatch.setattr('sys.argv',['report_stage2.py','--zip',str(archive)])
    report.main()
    numbers=json.loads((report.MATERIAL/'stage2_numbers.json').read_text())
    assert numbers['gate_status']==('passed' if passed else 'failed')
    assert set(numbers['hypotheses'].values())==({'pass'} if passed else {'untested'})
    charts={'stage2_visits','stage2_return_accuracy','stage2_weights'}
    with (report.MATERIAL/'stage2_weights.csv').open() as f:
        weights=list(csv.DictReader(f))
    assert {r['method'] for r in weights}=={*(f'Live {k}' for k in range(1,31)),'Snapshot 1','Snapshot 2'}
    assert {int(r['offset']) for r in weights}==set(range(100,5001,100))
    assert {int(r['seed']) for r in weights}=={10 if passed else 0}
    assert {r['cohort'] for r in weights}=={'confirmation' if passed else 'development'}
    assert {r['experiment'] for r in weights}=={'stage2_confirm' if passed else 'stage2_gate_01'}
    if passed:
        charts.add('stage2_ablations')
        assert {r['stream'] for r in weights}=={'C2','C3','C4'}
        assert 'Held-out' in numbers['figures']['stage2_weights']
        for row in numbers['tables']['hypotheses']:
            assert row['n']==10 and row['wins']==10 and row['lo95'] is not None
        assert all(r['ratio']==35/60 for r in numbers['tables']['hypotheses'] if r['hypothesis']=='H1')
        rows=numbers['tables']['recalls']
        assert len(rows)==60 and sum(r['wrong_regime'] for r in rows)==30
    else:
        assert {r['stream'] for r in weights}=={'C3'}
        assert {int(r['segment']) for r in weights}=={2}
        assert all(float(r['mean'])==1/32 for r in weights)
        assert 'DEVELOPMENT' in numbers['figures']['stage2_weights']
        assert numbers['figures']['stage2_weights'] in (report.REPORT/'REPORT_stage2_negative.md').read_text()
        assert not numbers['tables']['recalls']
        assert 'Of 2 recalls, 1 came from a different regime' in (report.REPORT/'REPORT_stage2_negative.md').read_text()
    assert set(numbers['figures'])==charts
    import final_materials
    monkeypatch.setattr(final_materials,'PAPER',report.MATERIAL)
    final_materials.active_figures({'reproduction':{'complete_cohorts':0},
                                   'stage1':{'figures':{}},'stage2':numbers})
    index=(report.MATERIAL/'figure_index.md').read_text()
    assert numbers['figures']['stage2_weights'] in index and '[CSV](stage2_weights.csv)' in index
    with ZipFile(archive) as z:
        assert z.testzip() is None
        if not passed:
            assert 'configs/stage2_frozen.json' not in z.namelist()
        for chart in charts:
            assert z.read(f'paper_materials/{chart}.pdf').startswith(b'%PDF')
            assert z.read(f'paper_materials/{chart}.png').startswith(b'\x89PNG')
            assert len(z.read(f'paper_materials/{chart}.csv').splitlines())>1
        for table in [*report.FIELDS,'gate','calibration','discounts']:
            assert br'\toprule' in z.read(f'paper_materials/stage2_{table}.tex')
            assert f'paper_materials/stage2_{table}.csv' in z.namelist()


@pytest.mark.parametrize('trace',['available','unrecorded','missing checkpoint'])
def test_development_trace_during_embargo(tmp_path,monkeypatch,modules,trace):
    report,_=modules
    for name,directory in [('ROOT',''),('RESULT','results'),('MATERIAL','paper_materials'),('REPORT','reports')]:
        monkeypatch.setattr(report,name,tmp_path/directory)
    monkeypatch.setattr(report,'preregistration_committed',lambda:False)
    monkeypatch.setattr(report,'included',lambda:{})
    checkpoints=report.RESULT/'checkpoints'
    for experiment,stream,method in [('stage2_baselines','C2','TC'),('stage2_baselines','C4','TC'),
                                     ('stage2_confirm','C3','SnapBack')]:
        path=checkpoints/experiment/stream/method/'10.npz'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'Embargoed checkpoint must not be opened.')
    if trace!='missing checkpoint':
        path=checkpoints/'stage2_gate_01'/'C3'/'SnapBack'/'0.npz'
        path.parent.mkdir(parents=True)
        row=fixture_row('C3','SnapBack',0)
        if trace=='unrecorded':
            row['trace'][:]=np.nan
        np.savez_compressed(path,**row)
    archive=tmp_path/'stage2.zip'
    report.MATERIAL.mkdir()
    (report.MATERIAL/'stage2_weights.pdf').write_bytes(b'Stale rendering without an eligible trace.')
    monkeypatch.setattr('sys.argv',['report_stage2.py','--zip',str(archive)])
    report.main()
    numbers=json.loads((report.MATERIAL/'stage2_numbers.json').read_text())
    assert numbers['gate_status']=='incomplete'
    assert not numbers['tables']['segments']
    assert all(item['n']==0 and item['outcome']=='untested' for item in numbers['tables']['hypotheses'])
    content=(report.REPORT/'REPORT_stage2.md').read_text()
    assert 'C2 and C4 remain blinded' in content
    with ZipFile(archive) as z:
        if trace=='available':
            assert set(numbers['figures'])=={'stage2_weights'}
            assert 'DEVELOPMENT' in content and 'DEVELOPMENT' in numbers['figures']['stage2_weights']
            rows=list(csv.DictReader(z.read('paper_materials/stage2_weights.csv').decode().splitlines()))
            assert {r['cohort'] for r in rows}=={'development'}
            assert {r['stream'] for r in rows}=={'C3'}
            assert {r['seed'] for r in rows}=={'0'}
        else:
            assert not numbers['figures']
            assert not any('stage2_weights' in name for name in z.namelist())
            assert 'stage2_weights' in content


def test_partial_confirmation_without_first_return_trace_uses_development(tmp_path,monkeypatch,modules):
    report,_=modules
    monkeypatch.setattr(report,'RESULT',tmp_path)
    path=tmp_path/'checkpoints'/'stage2_gate_01'/'C3'/'SnapBack'/'0.npz'
    path.parent.mkdir(parents=True)
    np.savez_compressed(path,**fixture_row('C3','SnapBack',0))
    runs={('C3','SnapBack'):{10:{'seg_visit':np.array([1,1,2]),'trace':np.empty((0,50,38))}}}
    monkeypatch.setattr(report,'MATERIAL',tmp_path)
    assert 'DEVELOPMENT' in report.weight_figure(runs)
    with (tmp_path/'stage2_weights.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert {(r['cohort'],r['seed'],r['stream']) for r in rows}=={('development','0','C3')}


def test_weight_panels_show_every_trace_with_compact_numeric_legends(modules):
    import matplotlib.pyplot as plt
    report,_=modules
    points={'Live 1':[.07,.06], 'Live 2':[.1,.30], 'Live 4':[.2,.04],
            'Live 9':[.09,.08], 'Live 10':[.12,.11], 'Snapshot 10':[.4,.1], 'Snapshot 2':[.02,.01]}
    weights=[dict(stream='C3',method=label,offset=100*(i+1),mean=value)
             for label,w in points.items() for i,value in enumerate(w)]
    fig=report.weight_panels(weights,'DEVELOPMENT · fixture')
    try:
        live,snap=fig.axes
        assert 'Live members' in live.get_title() and 'Snapshots' in snap.get_title()
        assert [t.get_text() for t in live.get_legend().get_texts()]==['Live 2','Live 4','Live 10','Other 2 live members']
        assert [t.get_text() for t in snap.get_legend().get_texts()]==['Snapshot 2','Snapshot 10']
        assert len(live.lines)==5 and len(snap.lines)==2
        assert sorted(l.get_ydata().tolist() for l in live.lines)==sorted(v for k,v in points.items() if k.startswith('Live'))
        assert sorted(l.get_ydata().tolist() for l in snap.lines)==sorted(v for k,v in points.items() if k.startswith('Snapshot'))
        assert len({l.get_color() for l in live.lines})==4
    finally:
        plt.close(fig)


def test_gate_prose_uses_stored_overrides_and_distinguishes_repeated_returns(modules):
    report,_=modules
    gate=[]
    for index,params,gap,ratio,h1,h2,miss in [
            (1,{'tau':.125},.4,1.031,False,False,1),
            (5,{'P':10000,'tau':.125},.500934,1.020333,True,False,3),
            (6,{'eps':.05,'tau':.125},.482601,1.0088,False,True,0)]:
        gate.append(dict(configuration=str(index),parameters=json.dumps(params),H1_gap_closed=str(gap),
                         H2_regret_ratio=str(ratio),H1_pass=str(h1),H2_pass=str(h2),unrecognized=str(miss),
                         revisits='47',wrong_recalls='2',recalls='31',mean_recognition_delay='1042.14'))
    prose=report.gate_tradeoff(gate)
    assert '50.09%' in prose and '1.0203' in prose and 'write every 10,000 rounds' in prose
    assert 'Only configuration 6' in prose and '48.26%' in prose and '1.0088' in prose
    table='\n'.join(report.gate_display(gate))
    assert 'Skip threshold 5.0%' in table and '1,042.1' in table and '0.500934' not in table
    assert gate[1]['H1_gap_closed']=='0.500934'
    assert report.gate_change({'parameters':'{"tau":0.0625}'},.125)=='Distance threshold 0.06250'
    summary=report.recognition_summary(gate)
    assert 'same 47 distinct C3 returns' in summary and '4 of 141 configuration–return observations' in summary
    assert 'Of 93 recalls, 6 came from a different regime' in summary
