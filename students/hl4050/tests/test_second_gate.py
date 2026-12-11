import numpy as np
import pytest

from ncb import stage2_second_experiments as ex


def test_second_gate_freeze_and_stream_plans(monkeypatch):
    with pytest.raises(ValueError,match='requires seeds'):
        ex.gate(2,seeds=(10,))
    monkeypatch.setattr(ex,'frozen_committed',lambda:False)
    with pytest.raises(ValueError,match='preregistration'):
        ex.confirm()
    assert len(ex.gate(1)[1])==6
    assert [ex.params(i)['P'] for i in range(1,5)]==[10000]*3+[5000]


def test_second_gate_paired_integer_thresholds(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import stage2_second_control as ctl
    def row(name,label,seed):
        hits=850 if label=='C0/TC' else 850
        if label=='C0/SnapBack':
            hits=849
        if label=='C3/Oracle memory':
            hits=870
        if label=='C3/SnapBack':
            hits=860
        return dict(seg_start=np.array([0]),seg_end=np.array([1000]),seg_reward=np.array([hits]),
                    seg_visit=np.array([2]),recognition=np.array([15]),recall_events=np.empty((0,4)))
    monkeypatch.setattr(ctl,'devrun',row)
    result=ctl.gate_row(1)
    assert result['H1_pass'] and result['H2_pass']
    assert result['H1_gap_closed']==.5
    assert result['H2_regret_ratio']==pytest.approx(81/80)


def test_confirmation_uses_only_first_passing_parameters_and_requested_ablations(monkeypatch,tmp_path):
    import json
    settings=ex.params(3)
    frozen=dict(configuration=3,variant='V3',parameters=settings)
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs'/'stage2_second_frozen.json').write_text(json.dumps(frozen))
    monkeypatch.setattr(ex,'ROOT',tmp_path)
    monkeypatch.setattr(ex,'frozen_committed',lambda:True)
    name,runs=ex.confirm()
    assert name=='covtype'
    assert len(runs)==90
    assert len({(r.label,r.seed) for r in runs})==90
    assert {(r.label,r.seed) for r in runs if r.label.endswith('/SnapBack')}=={
        (f'{s}/SnapBack',n) for s in ['C0','C1','C2','C3','C4'] for n in ex.EVAL}
    for r in runs:
        if r.label.endswith('/No recall'):
            assert r.params==dict(settings,recall=False)
        elif r.label.endswith('/Configuration 5'):
            assert r.params==ex.gate_params(5)
        else:
            assert r.params==settings
