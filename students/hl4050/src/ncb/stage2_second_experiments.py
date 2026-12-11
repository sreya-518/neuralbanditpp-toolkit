"""Second SnapBack development gates and frozen held-out confirmation."""
import json
import subprocess

from .stage2_experiments import DEV, EVAL, ROOT, checked_seeds, gate_params, specs

VARIANTS=('V1','V2','V3','V1-P5000')


def diagnose(seeds=DEV):
    checked_seeds(seeds, DEV)
    return specs(['C0'], {'SnapBack': ('memory', dict(gate_params(5), second=True, audit=True))}, seeds)


def params(index):
    if index not in range(1,5):
        raise ValueError('unknown second-attempt gate configuration')
    return dict(P=5000 if index==4 else 10000,J=8,R=30,B=512,tau=gate_params(5)['tau'],
                eps=.02,min_reward=2/3,second=True,vote_while_leading=True,
                share_live_only=index==2,recall_distance=index==3)


def gate(index,seeds=DEV):
    checked_seeds(seeds,DEV)
    return specs(['C0','C3'],{'SnapBack':('memory',params(index))},seeds)


def frozen_committed():
    for relative in ('configs/stage2_second_frozen.json','docs/PREREGISTRATION_stage2_second.md'):
        file=ROOT/relative
        if not file.is_file():
            return False
        old=subprocess.run(['git','show',f'HEAD:./{relative}'],cwd=ROOT,capture_output=True)
        if old.returncode or file.read_bytes()!=old.stdout:
            return False
    return True


def confirm(seeds=EVAL):
    checked_seeds(seeds,EVAL)
    if not frozen_committed():
        raise ValueError('commit the second-attempt preregistration and frozen configuration before confirmation')
    frozen=json.loads((ROOT/'configs'/'stage2_second_frozen.json').read_text())
    settings=params(frozen['configuration'])
    if settings!=frozen['parameters'] or frozen['variant']!=VARIANTS[frozen['configuration']-1]:
        raise ValueError('frozen parameters do not match the registered variant')
    _,runs=specs(['C0','C1','C2','C3','C4'],{'SnapBack':('memory',settings)},seeds)
    ablations={'No recall':('memory',dict(settings,recall=False)),
               'Configuration 5':('memory',gate_params(5))}
    return 'covtype',runs+specs(['C2','C3'],ablations,seeds)[1]


def _make_gate(i):
    def build(seeds=DEV):
        return gate(i,seeds)
    return build


EXPERIMENTS={'stage2_second_diagnose':diagnose,'stage2_second_confirm':confirm,
             **{f'stage2_second_gate_{i}':_make_gate(i) for i in range(1,5)}}
