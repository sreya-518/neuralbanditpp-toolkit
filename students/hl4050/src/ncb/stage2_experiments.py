"""Preregistered Stage II experiments. All adaptive settings originate on seeds 0–2."""
import json
from pathlib import Path
import subprocess

from .runner import RunSpec

ROOT = Path(__file__).resolve().parents[2]
DEV = (0,1,2)
EVAL = tuple(range(10,20))
GRID = (.999,.9999,.99999)
CHANGES = [{},dict(R=60),dict(R=15),dict(P=2500),dict(P=10000),dict(eps=.05),
           dict(eps=.005),dict(tau_factor=.5),dict(tau_factor=2.),dict(J=16),
           dict(min_reward=.75)]


def checked_seeds(seeds, allowed):
    seeds = tuple(seeds)
    if not seeds or not set(seeds).issubset(allowed):
        raise ValueError(f'this experiment requires seeds from {tuple(allowed)}')
    return seeds


def preregistration_committed():
    """The working files must match Git before held-out SnapBack runs or unblinding."""
    for relative in ('docs/PREREGISTRATION_stage2.md', 'configs/stage2_frozen.json'):
        path = ROOT / relative
        if not path.is_file():
            return False
        history = subprocess.run(['git', 'show', f'HEAD:./{relative}'], cwd=ROOT,
                                 capture_output=True)
        if history.returncode or history.stdout != path.read_bytes():
            return False
    return True


def specs(streams, algorithms, seeds, horizon=None):
    runs=[]
    for stream in streams:
        T=horizon or (2_500_000 if stream in ('C0','C1') else 2_000_000)
        for name,(kind,p) in algorithms.items():
            for seed in seeds:
                runs.append(RunSpec(f'{stream}/{name}',kind,p.copy(),env=stream,horizon=T,
                                    seed=seed,log_every=5000 if stream in ('C0','C1') else 1000))
    return 'covtype',runs


def discounted(name,rho):
    return 'discounted',dict(rho=rho,width=.1,feature_count=256 if name=='Random-feature ridge' else 0)


def tune(seeds=DEV):
    seeds = checked_seeds(seeds, DEV)
    return specs(['C3'],{f'{m} rho={r:g}':discounted(m,r) for m in
                         ['Discounted LinUCB','Random-feature ridge'] for r in GRID},seeds)


def cal(seeds=DEV):
    seeds = checked_seeds(seeds, DEV)
    return specs(['C3'],{'Tau calibration':('memory',dict(tau=0.,J=64,recall=False,distance_log=True))},
                 seeds,horizon=1_000_000)


def references(seeds=DEV):
    seeds = checked_seeds(seeds, DEV)
    from .experiments import ours
    _,runs=specs(['C0','C3'],{'TC':ours(select='ewa')},seeds)
    runs+=specs(['C3'],{'Oracle memory':('memory',dict(oracle=True,J=0))},seeds)[1]
    return 'covtype',runs


def choice(key):
    with (ROOT/'configs'/f'stage2_{key}.json').open() as f:
        return json.load(f)


def included():
    cuts = ROOT/'configs'/'stage2_cuts.json'
    return json.loads(cuts.read_text()) if cuts.exists() else {}


def baseline(seeds=EVAL):
    seeds = checked_seeds(seeds, EVAL)
    from .experiments import ours,single
    from .reproduction import methods
    fixed = methods()
    alg = {k:fixed[k] for k in ['NB2 (T1)','NB3 (committee-wide)','NB2-printed (per model)',
                                 'NB3-printed','LinUCB','Banditron']}
    alg.update({'TC':ours(select='ewa'), 'Replay':single(100,.3,loss=1,replay_steps=1,replay_window=10_000),
                'Oracle memory':('memory',dict(oracle=True,J=0)),'Restart':('memory',dict(restart=True,J=0))})
    discounts={k:discounted(k,v) for k,v in choice('discounts').items()}
    alg.update(discounts)
    _,runs = specs(['C2','C3'] if included().get('omit_c4') else ['C2','C3','C4'],alg,seeds)
    return 'covtype',runs+specs(['C0','C1'],discounts,seeds)[1]


def gate_params(i):
    change = dict(CHANGES[i-1] if i <= len(CHANGES) else choice('combined'))
    factor = change.pop('tau_factor',1.)
    return dict(tau=choice('threshold')['tau']*factor,**change)


def gate(i,seeds=DEV):
    seeds = checked_seeds(seeds, DEV)
    return specs(['C0','C3'],{'SnapBack':('memory',gate_params(i))},seeds)


def confirm(seeds=EVAL):
    seeds = checked_seeds(seeds, EVAL)
    if not preregistration_committed():
        raise ValueError('commit the generated Stage II preregistration and frozen configuration before confirmation')
    config = choice('frozen')
    streams = ['C2','C3'] if included().get('omit_c4') else ['C2','C3','C4']
    _,runs=specs(['C0','C1',*streams],{'SnapBack':('memory',config)},seeds)
    ablations={'No recall':dict(recall=False),'Squared only':dict(squared_only=True)}
    if not included().get('limited_ablations'):
        ablations.update({'No skip':dict(skip=False),'Greedy':dict(greedy=True),'Two slots':dict(J=2)})
    return 'covtype',runs+specs(streams,{k:('memory',dict(config,**p)) for k,p in ablations.items()},seeds)[1]


def _gate_fn(i):
    def configured(seeds=DEV):
        return gate(i,seeds)
    return configured


EXPERIMENTS={'stage2_tune':tune,'stage2_threshold':cal,'stage2_references':references,
             'stage2_baselines':baseline,'stage2_confirm':confirm,
             **{f'stage2_gate_{i:02d}':_gate_fn(i) for i in range(1,13)}}
