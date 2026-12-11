"""Process completed second-attempt development gates in the registered order."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from stage2_control import DEV, ROOT, complete, devrun, regret_units, write_csv

STATE=Path(os.environ.get('OVERNIGHT_STATE',Path.home()/'followup'))


def utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def gate_row(index):
    from ncb.stage2_second_experiments import VARIANTS, params
    name=f'stage2_second_gate_{index}'
    c3=[devrun(name,'C3/SnapBack',s) for s in DEV]
    tc3=sum(regret_units(devrun('stage2_references','C3/TC',s),True) for s in DEV)
    oracle3=sum(regret_units(devrun('stage2_references','C3/Oracle memory',s),True) for s in DEV)
    sb3=sum(regret_units(r,True) for r in c3)
    tc0=sum(regret_units(devrun('stage2_references','C0/TC',s)) for s in DEV)
    sb0=sum(regret_units(devrun(name,'C0/SnapBack',s)) for s in DEV)
    if tc3<=oracle3 or tc0<=0:
        raise ValueError('development reference denominators must be positive')
    events=[(row,segment,regime) for row in c3 for _,segment,regime,_ in row['recall_events'] if segment>=0]
    delays=[int(d) for row in c3 for d in row['recognition'][row['seg_visit']>1]]
    recognized=[d for d in delays if d>=0]
    p=params(index)
    return dict(configuration=index,variant=VARIANTS[index-1],P=p['P'],
                parameters=json.dumps(p,sort_keys=True),
                C3_TC=tc3/100,C3_oracle=oracle3/100,C3_SnapBack=sb3/100,
                C0_TC=tc0/100,C0_SnapBack=sb0/100,
                H1_gap_closed=(tc3-sb3)/(tc3-oracle3),H2_regret_ratio=sb0/tc0,
                H1_pass=2*(tc3-sb3)>=tc3-oracle3,H2_pass=100*sb0<=102*tc0,
                revisits=len(delays),unrecognized=delays.count(-1),
                mean_recognition_delay=sum(recognized)/len(recognized) if recognized else None,
                recalls=len(events),wrong_recalls=sum(int(row['seg_regime'][seg]!=r) for row,seg,r in events))


def write_once(path,content):
    if path.exists():
        if path.read_text()!=content:
            raise ValueError(f'recorded freeze differs: {path}')
    else:
        temp=path.with_suffix('.tmp')
        temp.write_text(content)
        temp.replace(path)


def preregister(index):
    from ncb.stage2_second_experiments import VARIANTS, params
    name=VARIANTS[index-1]
    p=params(index)
    prereg=ROOT/'docs'/'PREREGISTRATION_stage2_second.md'
    config=ROOT/'configs'/'stage2_second_frozen.json'
    write_once(config,json.dumps(dict(configuration=index,variant=name,parameters=p),indent=2)+'\n')
    write_once(prereg,f"""# Second SnapBack attempt on held-out seeds

{name} was the first configuration to pass both G1 thresholds on development seeds
0–2. The first attempt also used those development seeds and failed its gate.
The second attempt freezes the following settings before collecting held-out
SnapBack results.

```json
{json.dumps(p,indent=2,sort_keys=True)}
```

The mixed-loss tracking committee uses 30 live models, learning rate 1/2 for
exponential weights, fixed share 0.001, and IGW exploration with scale 10,000.
Snapshots vote only when one has the highest pre-play weight. Every active
entry is scored on the actual play. The stored configuration specifies whether
share is redistributed only to live models and whether recall additionally
requires source distance strictly above tau.

Use Covertype seeds 10–19 with the original five stream definitions, horizons,
log schedules and 0.93 reference. Reuse existing TC, oracle and discounted baseline
runs. Compare the frozen policy on C0–C4 with TC. On C2 and C3, run the frozen
policy with recall disabled and the first attempt’s configuration 5 with votes
always enabled. Revisited-segment regret uses exact segment boundaries and
includes only the second and later visits to each regime.

- H1 (C2, C3): gap closed of at least 50% in revisited segments;
- H2 (C0, C1): total regret at most 1.02 times TC's;
- H3 (C4): regret in revisited segments below TC's;
- H4 (C2, C3): total regret below the better of discounted LinUCB and random-feature ridge.

The primary H1 and H2 point estimates use ratios of paired sums. H4 chooses the
discounted comparator with lower mean total regret separately for each stream.
For each comparison report the paired mean threshold margin, its two-sided
Student t 95% interval and the number of seeds satisfying the corresponding
threshold. Judge the hypothesis by its stated mean threshold on every required
stream. Report coverage for any incomplete cohort. The prespecified deadline
cuts confirmation ablations before C4.
""")
    logged=f'G1 passed at {name} (configuration {index})'
    decisions=STATE/'DECISIONS.md'
    if logged not in decisions.read_text():
        with decisions.open('a') as f:
            print(f'{utc()} — {logged}. Freeze before confirming once on seeds 10–19. H1/H2 use ratios of sums and original decision thresholds.',file=f)
    paths=[prereg.relative_to(ROOT),config.relative_to(ROOT),Path('logs/snapback_tuning_second.csv')]
    subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    diff=subprocess.run(['git','diff','--cached','--quiet','--',*paths],cwd=ROOT)
    if diff.returncode==1:
        subprocess.run(['git','commit','--only','-m',f'Preregister second SnapBack confirmation for {name}','--',*paths],cwd=ROOT,check=True)
    elif diff.returncode!=0:
        raise RuntimeError('cannot inspect preregistration changes')


def enqueue(name):
    with (STATE/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        if not any(line.split()[:1]==[name] for line in f):
            print(f'{name} 3',file=f,flush=True)
            os.fsync(f.fileno())
            print(utc(),'Queued',name,flush=True)


def advance():
    from ncb.stage2_second_experiments import frozen_committed
    if frozen_committed():
        if not complete('stage2_second_confirm'):
            enqueue('stage2_second_confirm')
            return False
        return True
    rows=[]
    for i in range(1,5):
        name=f'stage2_second_gate_{i}'
        if not complete(name):
            if rows:
                write_csv(ROOT/'logs'/'snapback_tuning_second.csv',rows)
            enqueue(name)
            return False
        row=gate_row(i)
        rows.append(row)
        if row['H1_pass'] and row['H2_pass']:
            write_csv(ROOT/'logs'/'snapback_tuning_second.csv',rows)
            preregister(i)
            if not complete('stage2_second_confirm'):
                enqueue('stage2_second_confirm')
                return False
            break
    write_csv(ROOT/'logs'/'snapback_tuning_second.csv',rows)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    with (STATE/'second-gate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A passing full suite is written only by pytest's successful invocation.
        if not (STATE/'S2.tests_passed').is_file():
            raise RuntimeError('run the full suite before releasing the new kernels')
        while not (STATE/'queue.stop').exists():
            if advance():
                (STATE/'S3.complete').write_text(utc()+'\n')
                return
            if args.once:
                return
            time.sleep(5)


if __name__=='__main__':
    main()
