"""Advance development-only decisions and print runnable experiment names.

Run repeatedly after the named queue jobs finish. If the first G1 pass is found,
commit the generated preregistration and configuration before running confirmation.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ncb.stage2_experiments import CHANGES, DEV, GRID, choice, gate_params, preregistration_committed

STATE=Path.home()/'overnight'
RESULT=ROOT/'results'
CONFIG=ROOT/'configs'
LOG=ROOT/'logs'


def freeze(key, val, reason):
    path=CONFIG/f'stage2_{key}.json'
    if path.exists():
        if json.loads(path.read_text()) != val:
            raise ValueError(f'inconsistent previous choice in {path}')
        return
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(val,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)
    if STATE.is_dir():
        from datetime import datetime,timezone
        with (STATE/'DECISIONS.md').open('a') as f:
            print(f'\n{datetime.now(timezone.utc).isoformat()} {reason} Stored in {path.name}.',file=f)


def complete(name):
    return (RESULT/f'{name}.npz').is_file() and (RESULT/f'{name}.json').is_file()


def devrun(name,label,seed):
    if seed not in DEV:
        raise ValueError('development seed required')
    path=RESULT/'checkpoints'/name/label/f'{seed}.npz'
    with np.load(path) as z:
        return dict(z)


def regret_units(row, returns=False):
    """Integer hundredths preserve zero oracle gaps and exact threshold ties."""
    mask = row['seg_start'] >= 0
    if returns:
        mask &= row['seg_visit'] > 1
    rounds = int(np.sum(row['seg_end'][mask]-row['seg_start'][mask]))
    rewards = int(np.sum(row['seg_reward'][mask]))
    return 93*rounds-100*rewards


def total(row):
    return regret_units(row)/100


def revisited(row):
    return regret_units(row,True)/100


def discounts():
    scores={}
    winners={}
    for name in ('Discounted LinUCB','Random-feature ridge'):
        scores[name]={r:sum(regret_units(devrun('stage2_tune',f'C3/{name} rho={r:g}',s)) for s in DEV)/100
                      for r in GRID}
        winners[name]=min(GRID,key=lambda r:scores[name][r])
    freeze('discounts',winners,'Chose minimum summed C3 regret across seeds 0–2 for each discounted method. '+str(winners))
    table=[{'method':m,'rho':r,'summed_regret':v} for m,d in scores.items() for r,v in d.items()]
    write_csv(LOG/'stage2_discounts.csv',table)


def estimate_tau(same,diff):
    if not len(same) or not len(diff):
        raise ValueError('the calibration produced no comparisons for at least one regime class')
    lo,hi=np.quantile(same,.95),np.quantile(diff,.05)
    if lo < hi:
        tau=(lo+hi)/2
    else:
        # Each distinct partition induced by strict distance < tau occurs once.
        union=np.unique(np.concatenate((same,diff)))
        thresholds=np.r_[union[0],union[:-1]+np.diff(union)/2,np.nextafter(union[-1],np.inf)]
        wrong=(len(same)-np.searchsorted(np.sort(same),thresholds)+
               np.searchsorted(np.sort(diff),thresholds))
        tau=thresholds[wrong.argmin()]
    return dict(tau=float(tau),same_p95=float(lo),different_p05=float(hi),overlap=bool(lo>=hi),
                same_pairs=len(same),different_pairs=len(diff),
                mistakes=int((same>=tau).sum()+(diff<tau).sum()))


def threshold():
    pairs=np.concatenate([devrun('stage2_threshold','C3/Tau calibration',s)['distance_pairs'] for s in DEV])
    pairs=pairs[np.isfinite(pairs[:,4])]
    same=pairs[:,2]==pairs[:,3]
    info=estimate_tau(pairs[same,4],pairs[~same,4])
    freeze('threshold',info,f'Calibrated snapshot distance on C3 seeds 0–2 (1M rounds). {info}')


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def gate_result(i):
    name=f'stage2_gate_{i:02d}'
    tc3=sum(regret_units(devrun('stage2_references','C3/TC',s),True) for s in DEV)
    oracle=sum(regret_units(devrun('stage2_references','C3/Oracle memory',s),True) for s in DEV)
    tc0=sum(regret_units(devrun('stage2_references','C0/TC',s)) for s in DEV)
    sb0=sum(regret_units(devrun(name,'C0/SnapBack',s)) for s in DEV)
    sb3=[devrun(name,'C3/SnapBack',s) for s in DEV]
    sb_rev=sum(regret_units(r,True) for r in sb3)
    gap=(tc3-sb_rev)/(tc3-oracle) if tc3>oracle else None
    ratio=sb0/tc0 if tc0>0 else None
    delays=[int(x) for r in sb3 for x in r['recognition'][r['seg_visit']>1]]
    event_count,wrong=0,0
    for r in sb3:
        for _,seg,source,_ in r['recall_events']:
            if seg>=0:
                event_count+=1
                wrong+=int(source!=r['seg_regime'][seg])
    return dict(configuration=i,parameters=json.dumps(gate_params(i),sort_keys=True),
                C3_TC=tc3/100,C3_oracle=oracle/100,C3_SnapBack=sb_rev/100,C0_TC=tc0/100,C0_SnapBack=sb0/100,
                H1_gap_closed=gap,H2_regret_ratio=ratio,H1_pass=tc3>oracle and 2*(tc3-sb_rev)>=tc3-oracle,
                H2_pass=tc0>0 and 100*sb0<=102*tc0,
                revisits=len(delays),unrecognized=delays.count(-1),
                mean_recognition_delay=float(np.mean([x for x in delays if x>=0])) if any(x>=0 for x in delays) else None,
                recalls=event_count,wrong_recalls=wrong)


def combined(rows):
    eligible=sorted([r for r in rows[1:] if r['H2_pass'] and r['H1_gap_closed'] is not None],
                    key=lambda r:-r['H1_gap_closed'])
    for ai,a in enumerate(eligible):
        for b in eligible[ai+1:]:
            ca,cb=CHANGES[a['configuration']-1],CHANGES[b['configuration']-1]
            if ca.keys().isdisjoint(cb):
                return dict(ca,**cb)


def preregister(i):
    conf=gate_params(i)
    freeze('frozen',conf,f'G1 passed first at configuration {i}; froze before confirmation.')
    path=ROOT/'docs'/'PREREGISTRATION_stage2.md'
    if path.exists():
        return
    draft=path.with_suffix(".md.tmp")
    draft.write_text(f"""# SnapBack confirmation preregistration

Configuration {i} passed G1 on seeds 0–2. Frozen overrides are `{json.dumps(conf,sort_keys=True)}`.
Defaults are 30 mixed-loss TC members, P=5,000, J=8, R=30, eps=0.02, B=512,
a 2/3 reward threshold and the calibrated distance. The policy sees only contexts,
chosen actions and observed rewards. Oracle memory and restart use segment labels or times.

Seeds 10–19 share the Covertype order and stream tables across methods. C0 is stationary,
C1 rotates every 500,000 rounds, C2 cycles seven rotations, C3 alternates two rotations
and C4 cycles three slightly perturbed regimes. Regular logs use 5,000 rounds on C0/C1
and 1,000 on C2–C4. Exact segment intervals determine return regret.

- H1 requires at least half the TC-to-oracle regret gap closed on revisited segments of both C2 and C3.
- H2 requires total regret no greater than 1.02 times TC on both C0 and C1.
- H3 requires lower revisited regret than TC on C4.
- H4 requires lower total regret than the better discounted baseline on both C2 and C3.
  The comparator is the same method for every seed of a stream, selected by its lower mean regret.

Each stream is judged by its prespecified mean threshold. H1 and H2 use ratios of sums
and report paired threshold margins, their two-sided Student t intervals and seed wins.
H3 and H4 use paired regret differences. Positive margins favor SnapBack. A hypothesis
requiring two streams passes when both pass. Missing evaluations remain untested.

Baselines include TC, NB2 T1, NB3 committee-wide, printed NB2 per model and NB3, Banditron,
LinUCB, discounted LinUCB, random-feature ridge, sliding-window replay, oracle memory
and restart. Ablations disable recall, skip, cross-entropy members or exploration, or use
two slots. The ordered time cuts in OVERNIGHT.md govern coverage.
""")
    draft.replace(path)


def advance():
    pending=[]
    if complete('stage2_tune'):
        if not (CONFIG/'stage2_discounts.json').is_file() or not (LOG/'stage2_discounts.csv').is_file():
            discounts()
        if not complete('stage2_baselines'):
            pending.append('stage2_baselines')
    else:
        pending.append('stage2_tune')
    if complete('stage2_threshold'):
        if not (CONFIG/'stage2_threshold.json').is_file():
            threshold()
    else:
        pending.append('stage2_threshold')
    if not complete('stage2_references'):
        pending.append('stage2_references')
    if not all(complete(k) for k in ['stage2_threshold','stage2_references']):
        return pending
    rows=[]
    for i in range(1,13):
        if i==12:
            combo=combined(rows)
            if combo is None:
                break
            freeze('combined',combo,'Combined the two best compatible individual changes passing H2.')
        name=f'stage2_gate_{i:02d}'
        if not complete(name):
            return pending+[name]
        item=gate_result(i)
        rows.append(item)
        write_csv(LOG/'snapback_tuning.csv',rows)
        if STATE.exists():
            write_csv(STATE/'logs'/'snapback_tuning.csv',rows)
        if item['H1_pass'] and item['H2_pass']:
            preregister(i)
            if not complete('stage2_confirm'):
                if not preregistration_committed():
                    return pending+['COMMIT_PREREGISTRATION']
                pending.append('stage2_confirm')
            return pending
    freeze('negative',{'configurations_tried':len(rows)},'G1 exhausted all eligible configurations; no held-out SnapBack runs.')
    return pending


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print('\n'.join(advance()))
