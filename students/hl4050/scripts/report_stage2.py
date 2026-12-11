"""Stage II report, tables and figures using only saved experiment outputs."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from stage2_control import ROOT, regret_units, total, revisited
from ncb import figures as F
from ncb.stage2_experiments import included, preregistration_committed

MATERIAL=ROOT/'paper_materials'
REPORT=ROOT/'reports'
RESULT=ROOT/'results'
BASE=['TC','NB2 (T1)','NB3 (committee-wide)','NB2-printed (per model)','NB3-printed',
      'Banditron','LinUCB','Discounted LinUCB','Random-feature ridge','Replay','Oracle memory','Restart']
ABLATIONS=['No recall','No skip','Squared only','Greedy','Two slots']
SEEDS=set(range(10,20))
STREAMS=['C0','C1','C2','C3','C4']
FIELDS={
    'totals':['stream','method','metric','n','mean','lo95','hi95'],
    'segments':['stream','method','seed','segment','regime','visit','start','end','rewards','regret','affected_share'],
    'memory':['stream','method','seed','segment','recognition_delay','writes','snapshots','stored_parameters','recalls','wrong_recalls'],
    'recalls':['stream','method','seed','round','segment','regime','snapshot_regime','source_member','wrong_regime'],
    'gaps':['stream','method','n','regret_saved','oracle_gap','gap_closed','mean_margin','lo95','hi95'],
    'hypotheses':['hypothesis','stream','comparator','n','mean_margin','lo95','hi95','wins','ratio','outcome'],
    'coverage':['stream','method','status','complete_seeds','missing_seeds']}
HYPOTHESES={'H1':['C2','C3'],'H2':['C0','C1'],'H3':['C4'],'H4':['C2','C3']}


def estimate(v):
    x=np.asarray(v,dtype=float)
    if not len(x):
        return None,None,None
    mean=float(x.mean())
    if len(x)<2:
        return mean,None,None
    critical=2.262 if len(x)==10 else student.ppf(.975,len(x)-1)
    half=float(critical*x.std(ddof=1)/np.sqrt(len(x)))
    return mean,mean-half,mean+half


def display(v):
    if v is None or v=='':
        return '—'
    if isinstance(v,float):
        return f'{v:,.5g}'
    return str(v)


def write_table(name,fields,rows):
    with (MATERIAL/f'stage2_{name}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)
    latex=['\\begin{tabular}{'+'l'*len(fields)+'}','\\toprule',
           ' & '.join(k.replace('_','\\_') for k in fields)+r' \\',r'\midrule']
    for row in rows:
        latex.append(' & '.join(display(row[k]).replace('_',r'\_').replace('%',r'\%') for k in fields)+r' \\')
    latex += [r'\bottomrule',r'\end{tabular}']
    (MATERIAL/f'stage2_{name}.tex').write_text('\n'.join(latex)+'\n')


def md(fields,rows):
    lines=['| '+' | '.join(fields)+' |','| '+' | '.join(['---']*len(fields))+' |']
    return lines+['| '+' | '.join(display(row[k]) for k in fields)+' |' for row in rows]


def read_runs(unblind, confirmation=False):
    runs=defaultdict(dict)
    saved=('cum_reward','seg_start','seg_end','seg_regime','seg_visit','seg_reward','affected_share',
           'return_accuracy','writes','snapshots','stored_params','recognition','recalls','recall_events','trace')
    for name in ['stage2_baselines','stage2_confirm','stage1_core','repro_final']:
        if name=='stage2_confirm' and not confirmation:
            continue
        base=RESULT/'checkpoints'/name
        for path in sorted(base.glob('*/*/*.npz')):
            if not path.stem.isdecimal():
                continue
            stream,method=path.parent.relative_to(base).parts
            if not unblind and stream in ['C2','C4']:
                continue
            if method not in [*BASE,'SnapBack',*ABLATIONS]:
                continue
            seed=int(path.stem)
            if seed not in SEEDS:
                raise ValueError(f'unexpected held-out seed in {path}')
            with np.load(path) as z:
                row={k:z[k] for k in saved if k in z.files and
                     (k!='trace' or (seed==10 and method=='SnapBack'))}
            horizon, cadence = (2_500_000,5_000) if stream in ('C0','C1') else (2_000_000,1_000)
            if row['cum_reward'].shape!=(horizon//cadence,):
                raise ValueError(f'incomplete reward checkpoints in {path}')
            if 'seg_start' not in row:
                if stream not in ['C0','C1']:
                    raise ValueError(f'missing segment log in {path}')
                r=row['cum_reward']
                step=500 if stream=='C0' else 100
                end=np.arange(step,501,step)*5000
                row.update(seg_end=end,seg_start=np.r_[0,end[:-1]],seg_regime=np.arange(len(end)),
                           seg_visit=np.ones(len(end),int),seg_reward=np.diff(np.r_[0,r[step-1::step]]))
            valid=row['seg_start']>=0
            starts,ends=row['seg_start'][valid],row['seg_end'][valid]
            hits=row['seg_reward'][valid]
            if (not len(starts) or starts[0]!=0 or ends[-1]!=horizon or
                not np.array_equal(ends[:-1],starts[1:]) or (ends<=starts).any() or
                not np.isfinite(hits).all() or (hits!=np.floor(hits)).any() or
                (hits<0).any() or (hits>ends-starts).any() or hits.sum()!=row['cum_reward'][-1]):
                raise ValueError(f'inconsistent segment log in {path}')
            runs[stream,method][seed]=row
    return runs


def hypotheses(runs):
    out=[]
    for h,streams in HYPOTHESES.items():
        for stream in streams:
            ref='TC' if h in ('H2','H3') else 'TC and oracle' if h=='H1' else 'Better discounted baseline'
            required={'SnapBack', 'TC'} if h!='H4' else {'SnapBack','Discounted LinUCB','Random-feature ridge'}
            if h=='H1':
                required.add('Oracle memory')
            seeds=sorted(set.intersection(*(set(runs[stream,k]) for k in required)))
            if h=='H4' and seeds:
                ref=min(['Discounted LinUCB','Random-feature ridge'],
                        key=lambda k:sum(regret_units(runs[stream,k][s]) for s in seeds))
            values,nums,dens=[],[],[]
            for s in seeds:
                sb=runs[stream,'SnapBack'][s]
                if h=='H1':
                    tc=regret_units(runs[stream,'TC'][s],True)
                    gap=tc-regret_units(runs[stream,'Oracle memory'][s],True)
                    delta=tc-regret_units(sb,True)
                    nums.append(delta); dens.append(gap)
                    values.append(2*delta-gap)
                elif h=='H2':
                    tc=regret_units(runs[stream,'TC'][s])
                    snap=regret_units(sb)
                    nums.append(snap); dens.append(tc)
                    values.append(102*tc-100*snap)
                elif h=='H3':
                    values.append(regret_units(runs[stream,'TC'][s],True)-regret_units(sb,True))
                else:
                    values.append(regret_units(runs[stream,ref][s])-regret_units(sb))
            divisor={'H1':200,'H2':10000,'H3':100,'H4':100}[h]
            mean,lo,hi=estimate(np.asarray(values)/divisor)
            ratio=sum(nums)/sum(dens) if dens and sum(dens)>0 else None
            if len(seeds)<10:
                outcome='untested'
            elif h in ('H1','H2') and ratio is None:
                outcome='fail'
            else:
                outcome='pass' if (sum(values)>=0 if h in ('H1','H2') else sum(values)>0) else 'fail'
            wins=sum(v>=0 if h in ('H1','H2') else v>0 for v in values)
            out.append(dict(hypothesis=h,stream=stream,comparator=ref,n=len(values),mean_margin=mean,
                            lo95=lo,hi95=hi,wins=wins,ratio=ratio,outcome=outcome))
    return out


def summaries(runs, gate_status='incomplete'):
    tables={k:[] for k in FIELDS}
    cuts = included()
    for stream in STREAMS:
        for method in BASE+['SnapBack']+ABLATIONS:
            data=runs[stream,method]
            if stream in ('C0','C1') and method in ['Replay','Oracle memory','Restart',*ABLATIONS]:
                continue
            if stream=='C4' and cuts.get('omit_c4'):
                status='cut'
            elif cuts.get('limited_ablations') and method in ('No skip','Greedy','Two slots'):
                status='cut'
            elif method in ['SnapBack',*ABLATIONS] and gate_status=='failed':
                status='skipped after failed gate'
            elif stream in ('C2','C4') and gate_status=='incomplete':
                status='blinded'
            elif method in ['SnapBack',*ABLATIONS] and gate_status=='incomplete':
                status='awaiting gate'
            else:
                status='complete' if len(data)==10 else 'partial' if data else 'pending'
            tables['coverage'].append(dict(stream=stream,method=method,status=status,
                                          complete_seeds=','.join(map(str,sorted(data))),
                                          missing_seeds=','.join(map(str,sorted(SEEDS-set(data))))
                                          if status in ('complete','partial','pending') else ''))
            if not data:
                continue
            for metric,fn in [('total_regret',total),('revisited_regret',revisited)]:
                if metric=='revisited_regret' and stream in ('C0','C1'):
                    continue
                m,lo,hi=estimate([fn(r) for r in data.values()])
                tables['totals'].append(dict(stream=stream,method=method,metric=metric,
                                             n=len(data),mean=m,lo95=lo,hi95=hi))
            for seed,row in data.items():
                for i in np.flatnonzero(row['seg_start']>=0):
                    start,end=int(row['seg_start'][i]),int(row['seg_end'][i])
                    r=int(row['seg_reward'][i]); regime=int(row['seg_regime'][i])
                    key=dict(stream=stream,method=method,seed=seed,segment=int(i))
                    tables['segments'].append(dict(**key,regime=regime,visit=int(row['seg_visit'][i]),
                        start=start,end=end,rewards=r,regret=.93*(end-start)-r,
                        affected_share=float(row['affected_share'][i]) if 'affected_share' in row else None))
                    if 'writes' in row:
                        e=row['recall_events']
                        events=e[e[:,1]==i]
                        if (len(events)!=int(row['recalls'][i]) or
                            (events[:,0]<=start).any() or (events[:,0]>end).any() or
                            (events[:,2:]<0).any()):
                            raise ValueError(f'inconsistent recall log for {stream} {method} seed {seed}, segment {i}')
                        wrong=int((events[:,2]!=regime).sum())
                        tables['memory'].append(dict(**key,recognition_delay=int(row['recognition'][i]),
                            writes=int(row['writes'][i]),snapshots=int(row['snapshots'][i]),
                            stored_parameters=int(row['stored_params'][i]),recalls=int(row['recalls'][i]),wrong_recalls=wrong))
                        for t,_,origin,source in events:
                            tables['recalls'].append(dict(**key,round=int(t),regime=regime,snapshot_regime=int(origin),
                                                        source_member=int(source),wrong_regime=bool(origin!=regime)))
            if stream in ('C2','C3','C4'):
                paired = sorted(set(data)&set(runs[stream,'TC'])&set(runs[stream,'Oracle memory']))
                if paired:
                    gains = [regret_units(runs[stream,'TC'][s],True)-regret_units(data[s],True) for s in paired]
                    gaps = [regret_units(runs[stream,'TC'][s],True)-regret_units(runs[stream,'Oracle memory'][s],True) for s in paired]
                    mean,lo,hi = estimate((2*np.asarray(gains)-np.asarray(gaps))/200)
                    tables['gaps'].append(dict(stream=stream,method=method,n=len(paired),regret_saved=sum(gains)/100,
                                               oracle_gap=sum(gaps)/100,gap_closed=sum(gains)/sum(gaps) if sum(gaps)>0 else None,
                                               mean_margin=mean,lo95=lo,hi95=hi))
    tables['hypotheses']=hypotheses(runs)
    return tables


def curve_figure(tag,series,xkey,ylab,xlab,heading=None):
    if not series:
        return False
    import matplotlib.pyplot as plt
    F.set_style()
    streams=sorted(set(r['stream'] for r in series))
    methods=sorted(set(r['method'] for r in series))
    fig,axes=plt.subplots(1,len(streams),figsize=(max(4,len(streams)*3),3.25),squeeze=False)
    if heading:
        fig.suptitle(heading)
    for ax,stream in zip(axes[0],streams):
        part=[r for r in series if r['stream']==stream]
        for idx,method in enumerate(methods):
            rows=sorted((r for r in part if r['method']==method),key=lambda r:r[xkey])
            if not rows:
                continue
            x=[r[xkey] for r in rows]; y=[r['mean'] for r in rows]
            color=F.SLOTS[idx%len(F.SLOTS)]
            ax.plot(x,y,label=method,color=color,ls=['-','--',':'][idx//len(F.SLOTS)%3])
            if all(r.get('lo95') is not None for r in rows):
                ax.fill_between(x,[r['lo95'] for r in rows],[r['hi95'] for r in rows],alpha=.1,color=color)
        ax.set(title=stream,xlabel=xlab,ylabel=ylab)
    legend={}
    for ax in axes[0]:
        handles,labels=ax.get_legend_handles_labels()
        legend.update(zip(labels,handles))
    fig.legend(legend.values(),legend.keys(),loc='upper center',bbox_to_anchor=(.5,0),ncol=min(5,len(legend)))
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(MATERIAL/f'stage2_{tag}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    write_table(tag,list(series[0]),series)
    return True


def first_return_weights(row,stream,seed,cohort,experiment):
    """Extract recorded active weights from the first revisited segment of one run."""
    if 'trace' not in row or 'seg_visit' not in row:
        return []
    returns=np.flatnonzero(row['seg_visit']>1)
    if not len(returns):
        return []
    segment=int(returns[0])
    trace=row['trace']
    if trace.ndim!=3 or len(trace)<=segment:
        return []
    rows=[]
    for j,weights in enumerate(trace[segment]):
        for k in np.flatnonzero(np.isfinite(weights)):
            role=f'Live {k+1}' if k<30 else f'Snapshot {k-29}'
            rows.append(dict(stream=stream,method=role,seed=seed,segment=segment,
                             offset=100*(j+1),mean=float(weights[k]),cohort=cohort,experiment=experiment))
    return rows


def weight_panels(weights,heading):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    F.set_style()
    streams=sorted({r['stream'] for r in weights})
    fig,axes=plt.subplots(len(streams),2,figsize=(8.1,3.35*len(streams)+.3),
                          squeeze=False,sharex=True,layout='constrained')
    fig.suptitle(heading,fontsize=11)
    traces=defaultdict(dict)
    offsets=np.array(sorted({r['offset'] for r in weights}))
    for row in weights:
        role,identifier=row['method'].split()
        traces[row['stream'],role,int(identifier)][row['offset']]=row['mean']
    live_colors=[F.SLOTS[i] for i in (0,2,6)]
    snapshot_colors=[F.SLOTS[i] for i in (1,7,3,4)]+['#815a31','#424b54','#815078','#986b00']
    styles=['-','--','-.',':']
    for row_axes,stream in zip(axes,streams):
        for ax,role in zip(row_axes,('Live','Snapshot')):
            members={identifier:points for (s,r,identifier),points in traces.items() if (s,r)==(stream,role)}
            ids=sorted(members)
            selected=sorted(ids,key=lambda i:(-max(members[i].values()),i))[:3] if role=='Live' else ids
            others=[i for i in ids if i not in selected]
            for j,i in enumerate(others):
                values=[members[i].get(x,np.nan) for x in offsets]
                ax.plot(offsets,values,color='#a2a6aa',lw=.65,alpha=.68,
                        label=f'Other {len(others)} live members' if j==0 else '_nolegend_')
            for j,i in enumerate(selected):
                colors=live_colors if role=='Live' else snapshot_colors
                linestyle=styles[j%len(styles)] if role=='Live' else styles[(j//len(colors))%len(styles)]
                values=[members[i].get(x,np.nan) for x in offsets]
                ax.plot(offsets,values,color=colors[j%len(colors)],ls=linestyle,lw=1.45,label=f'{role} {i}')
            title='Live members' if role=='Live' else 'Snapshots'
            ax.set(title=f'{stream} · {title}',xlabel='Rounds after first return',ylabel='Voting weight')
            ax.set_xlim(0,5000)
            ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_ylim(bottom=0,top=min(1,max((max(v.values()) for v in members.values()),default=1)*1.10) or .01)
            if ids:
                handles,labels=ax.get_legend_handles_labels()
                if others:
                    handles=handles[1:]+handles[:1]
                    labels=labels[1:]+labels[:1]
                ax.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,-.23),
                          ncol=min(3,len(labels)),fontsize=7.5,handlelength=2.2,columnspacing=1.2)
            else:
                ax.text(.5,.5,'No active snapshots',ha='center',va='center',transform=ax.transAxes)
    return fig


def weight_figure(runs):
    weights=[]
    for stream in ('C2','C3','C4'):
        row=runs.get((stream,'SnapBack'),{}).get(10)
        if row is not None:
            weights.extend(first_return_weights(row,stream,10,'confirmation','stage2_confirm'))
    if weights:
        heading='Confirmation · seed 10'
        description='Held-out live-member and snapshot weights following the first return on seed 10'
    else:
        experiment='stage2_gate_01'
        path=RESULT/'checkpoints'/experiment/'C3'/'SnapBack'/'0.npz'
        if not path.is_file():
            return None
        with np.load(path) as row:
            weights=first_return_weights(row,'C3',0,'development',experiment)
        if not weights:
            return None
        heading='DEVELOPMENT · default gate configuration · seed 0'
        description=('DEVELOPMENT — live-member and snapshot weights for the first C3 return on seed 0 '
                     'in the default gate configuration. The held-out weight trace was unavailable')
    import matplotlib.pyplot as plt
    fig=weight_panels(weights,heading)
    for ext in ['png','pdf']:
        fig.savefig(MATERIAL/f'stage2_weights.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    write_table('weights',list(weights[0]),weights)
    return (description+'. The three live members with the highest peak weights are highlighted on each stream. '
            'Gray traces show the other live members. The live and snapshot panels use separate vertical scales')


def figures(runs,tables):
    import matplotlib.pyplot as plt
    figlist={}
    visits=defaultdict(lambda:defaultdict(list))
    for row in tables['segments']:
        if row['stream'] in ('C2','C3','C4') and row['method'] in BASE+['SnapBack']:
            visits[row['stream'],row['method'],row['visit']][row['seed']].append(row['regret'])
    curves=[]
    for (stream,method,v),seeds in visits.items():
        m,lo,hi=estimate([np.mean(r) for r in seeds.values()])
        curves.append(dict(stream=stream,method=method,visit=v,n=len(seeds),mean=m,lo95=lo,hi95=hi))
    if curve_figure('visits',curves,'visit','Regret per segment','Regime visit number'):
        figlist['stage2_visits']='Mean segment regret by visit number'
    curves=[]
    for (stream,method),data in runs.items():
        if stream not in ('C2','C3','C4') or not data:
            continue
        if method in BASE+['SnapBack']:
            for j in range(40):
                per_seed=[]
                for row in data.values():
                    if 'return_accuracy' not in row:
                        continue
                    a=row['return_accuracy'][:,j]
                    if np.isfinite(a).any():
                        per_seed.append(np.nanmean(a))
                if per_seed:
                    m,lo,hi=estimate(per_seed)
                    curves.append(dict(stream=stream,method=method,offset=-10000+j*1000,n=len(per_seed),
                                       mean=m,lo95=lo,hi95=hi))
    if curve_figure('return_accuracy',curves,'offset','Mean reward','Rounds from return (block start)'):
        figlist['stage2_return_accuracy']='Accuracy in 1,000-round blocks around regime returns'
    weight_description=weight_figure(runs)
    if weight_description:
        figlist['stage2_weights']=weight_description
    ablations=[]
    for stream in ('C2','C3','C4'):
        for m in ABLATIONS:
            pair=sorted(set(runs[stream,m])&set(runs[stream,'SnapBack']))
            if pair:
                mean,lo,hi=estimate([total(runs[stream,m][s])-total(runs[stream,'SnapBack'][s]) for s in pair])
                ablations.append(dict(stream=stream,method=m,n=len(pair),mean=mean,lo95=lo,hi95=hi))
    if ablations:
        F.set_style()
        labels=[r['stream']+' '+r['method'] for r in ablations]
        fig,ax=plt.subplots(figsize=(6,max(2.5,len(labels)*.27)))
        y=np.arange(len(labels))
        ax.barh(y,[r['mean'] for r in ablations],color=F.SLOTS[0])
        for j,r in enumerate(ablations):
            if r['lo95'] is not None:
                ax.plot([r['lo95'],r['hi95']],[j,j],color=F.INK)
        ax.set_yticks(y,labels); ax.set_xlabel('Total regret difference from SnapBack')
        ax.axvline(0,color=F.MUTED);fig.tight_layout()
        for ext in ['png','pdf']:
            fig.savefig(MATERIAL/f'stage2_ablations.{ext}',dpi=180)
        plt.close(fig)
        write_table('ablations',list(ablations[0]),ablations)
        figlist['stage2_ablations']='Paired regret difference after each component change'
    return figlist


def gate_change(row,default_tau):
    params=json.loads(row.get('parameters') or '{}')
    descriptions=[]
    for name,phrase in [('P','Write every {:,} rounds'),('R','Recall streak of {:,} rounds'),
                        ('eps','Skip threshold {:.1%}'),('J','{} snapshot slots'),
                        ('min_reward','Reward threshold {:.0%}')]:
        if name in params:
            descriptions.append(phrase.format(params[name]))
    tau=params.get('tau')
    if tau is not None and tau!=default_tau:
        descriptions.append(f'Distance threshold {tau:.5f}')
    return ', '.join(descriptions) or 'Defaults'


def gate_display(gate):
    first=json.loads(gate[0].get('parameters') or '{}')
    default_tau=first.get('tau')
    columns=['ID','Change from default','C3 gap closed','C0 regret / TC','Thresholds met',
             'Mean delay (rounds)','Missed / returns','Wrong / recalls']
    rows=[]
    for row in gate:
        gap=row['H1_gap_closed']
        ratio=row['H2_regret_ratio']
        delay=row['mean_recognition_delay']
        met=', '.join(h for h in ('H1','H2') if str(row[h+'_pass'])=='True')
        values=[str(row['configuration']),gate_change(row,default_tau),
                f'{float(gap):.2%}' if gap not in ('',None) else '—',
                f'{float(ratio):.4f}' if ratio not in ('',None) else '—',met or 'None',
                f'{float(delay):,.1f}' if delay not in ('',None) else '—',
                f"{int(row['unrecognized']):,} / {int(row['revisits']):,}",
                f"{int(row['wrong_recalls']):,} / {int(row['recalls']):,}"]
        rows.append(dict(zip(columns,values)))
    return md(columns,rows)


def gate_tradeoff(gate):
    scored=[r for r in gate if r['H1_gap_closed'] not in ('',None)]
    if not scored:
        return 'No configuration had a positive TC-to-oracle regret gap from which to calculate H1.'
    best=max(scored,key=lambda r:float(r['H1_gap_closed']))
    default_tau=json.loads(gate[0].get('parameters') or '{}').get('tau')
    def label(r):
        return f"configuration {r['configuration']} ({gate_change(r,default_tau).lower()})"
    def gap(r):
        return f"{float(r['H1_gap_closed']):.2%}"
    def ratio(r):
        return 'undefined' if r['H2_regret_ratio'] in ('',None) else f"{float(r['H2_regret_ratio']):.4f}"
    text=(f"The highest C3 gap closure was {gap(best)} for {label(best)}. "
          f"Its C0 regret ratio was {ratio(best)} against a maximum of 1.0200.")
    eligible=[r for r in gate if str(r['H2_pass'])=='True']
    comparable=[r for r in eligible if r['H1_gap_closed'] not in ('',None)]
    if not eligible:
        text+=' None of the tested configurations met the stationary regret limit.'
    elif comparable:
        top=max(comparable,key=lambda r:float(r['H1_gap_closed']))
        if top is best:
            text+=' It also met the stationary limit, but its C3 gap closure fell short of 50%.'
        elif len(eligible)==1:
            text+=(f" Only {label(top)} met the stationary limit (ratio {ratio(top)}). "
                   f"It closed {gap(top)} of the C3 gap against the 50% requirement.")
        else:
            text+=(f" Among the {len(eligible)} configurations meeting the stationary limit, "
                   f"{label(top)} closed the most of the C3 gap ({gap(top)}, ratio {ratio(top)}).")
    else:
        text+=' The configurations meeting the stationary limit had undefined C3 gap closure.'
    changed=[r for r in eligible if 2<=int(r['configuration'])<=11]
    if len(gate)==11 and len(changed)<2:
        text+=' Fewer than two individual changes met the stationary limit, so the combined configuration was skipped.'
    return text


def recognition_summary(gate):
    visits=[int(r['revisits']) for r in gate]
    count=len(gate)
    observations=sum(visits)
    missed=sum(int(r['unrecognized']) for r in gate)
    if len(set(visits))==1:
        subject='Each configuration used the same' if count>1 else 'The configuration used'
        unit='return' if visits[0]==1 else 'returns'
        repetition=f'{subject} {visits[0]:,} distinct C3 {unit} across seeds 0–2. '
    else:
        repetition=''
    recalls=sum(int(r['recalls']) for r in gate)
    wrong=sum(int(r['wrong_recalls']) for r in gate)
    unit='recall' if recalls==1 else 'recalls'
    observation='observation' if observations==1 else 'observations'
    return (repetition+f'SnapBack missed recognition in {missed:,} of {observations:,} configuration–return {observation}. '
            f'Of {recalls:,} {unit}, {wrong:,} came from a different regime.')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, help='also write the Stage II report archive')
    args = parser.parse_args()
    MATERIAL.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    passed=preregistration_committed()
    failed=(ROOT/'configs'/'stage2_negative.json').is_file()
    if passed and failed:
        raise ValueError('conflicting passing and negative Stage II gate records')
    gatefile=ROOT/'logs'/'snapback_tuning.csv'
    gate=list(csv.DictReader(gatefile.open())) if gatefile.exists() else []
    runs=read_runs(passed or failed,confirmation=passed)
    status='passed' if passed else 'failed' if failed else 'incomplete'
    tables=summaries(runs,status)
    for name,rows in tables.items():
        write_table(name,FIELDS[name],rows)
    if gate:
        write_table('gate',list(gate[0]),gate)
    figlist=figures(runs,tables)
    threshold_path=ROOT/'configs'/'stage2_threshold.json'
    calibration=json.loads(threshold_path.read_text()) if threshold_path.exists() else {}
    if calibration:
        write_table('calibration',list(calibration),[calibration])
    discount_path=ROOT/'logs'/'stage2_discounts.csv'
    discounts=[]
    if discount_path.exists():
        with discount_path.open() as f:
            discounts=list(csv.DictReader(f))
        if discounts:
            write_table('discounts',list(discounts[0]),discounts)
    headline=f'Development gate {status}. '
    if failed:
        headline+='No configuration met both thresholds, so confirmation was skipped.'
    elif passed:
        headline+=f'The first passing configuration was {gate[-1]["configuration"]}.' if gate else 'The frozen configuration is in configs/stage2_frozen.json.'
    else:
        headline+='The available development runs do not establish whether SnapBack passed G1.'
    outcomes={}
    for h in HYPOTHESES:
        records=[r['outcome'] for r in tables['hypotheses'] if r['hypothesis']==h]
        outcomes[h]='fail' if 'fail' in records else 'pass' if all(r=='pass' for r in records) else 'untested'
    body=['# Stage II · Memory of earlier regimes','',headline,'',
          'SnapBack adds frozen members that vote alongside the tracking committee. The development gate uses C3 returns and C0 stationary regret. The confirmation protocol pairs runs on seeds 10–19.', '',
          '## Confirmation','',', '.join(f'{h} {v}' for h,v in outcomes.items())+'.','',
          *md(FIELDS['hypotheses'],tables['hypotheses']),'',
          'H1 and H2 report the ratio of sums and count a seed win when its paired margin reaches or exceeds zero. H3 and H4 require a strictly positive margin. Each decision requires ten paired seeds. The 95% interval uses the prescribed multiplier 2.262 for ten seeds and the Student-t critical value for smaller cohorts of at least two seeds. A nonpositive aggregate reference denominator fails a ratio criterion. A missing stream leaves its hypothesis untested.', '',
          '## Development gate','']
    if failed:
        start=body.index('## Confirmation')
        end=body.index('## Development gate')
        body[start:end]=[]
    if gate:
        if failed:
            body.extend([gate_tradeoff(gate),''])
        body.extend(['H1 requires at least 50% of the TC-to-oracle regret gap closed on C3 returns. H2 requires a C0 regret ratio of at most 1.0200 relative to TC.',
                     '', 'The defaults use a 5,000-round write interval, eight snapshot slots, a 30-round recall streak, a 2% loss-improvement skip threshold, 512 comparison contexts and a two-thirds reward requirement for recall.',
                     '',*gate_display(gate),'',
                     'Mean delay counts rounds from the segment start until a snapshot from that regime first leads the vote. It averages recognized returns only. A wrong recall copies a snapshot stored in a different regime. [Full-precision gate results](../paper_materials/stage2_gate.csv)'])
    else:
        body+=['No complete gate configuration has been scored.']
    if calibration:
        body+=['',f"The C3 calibration contained {calibration['same_pairs']} same-regime pairs and {calibration['different_pairs']} different-regime pairs. The same-regime 95th percentile was {calibration['same_p95']:.5g} and the different-regime 5th percentile was {calibration['different_p05']:.5g}. The chosen threshold was {calibration['tau']:.5g} with {calibration['mistakes']} misclassified pairs. [Calibration](../paper_materials/stage2_calibration.csv)"]
    if discounts:
        body+=['','Discounts were selected by summed C3 regret on seeds 0–2. [Full grid](../paper_materials/stage2_discounts.csv)']
    if failed:
        if gate:
            body+=['',recognition_summary(gate)]
        body+=['','## Confirmation','',
               'H1, H2, H3 and H4 remain untested on seeds 10–19 because no development configuration passed G1. [Confirmation table](../paper_materials/stage2_hypotheses.csv)']
    body+=['','## Regret','',*md(FIELDS['totals'],tables['totals']),'',
           'Regret uses 0.93 times the number of rounds minus observed rewards. Per-seed tables preserve exact boundaries, visit numbers, and the observed share of switched labels on C4. Stored parameter counts include all live and active snapshot or oracle model parameters and voting weights.',
           '', '## Evidence files','',
           '- [Per-seed segments](../paper_materials/stage2_segments.csv)',
           '- [Fraction of the oracle improvement recovered on revisited segments](../paper_materials/stage2_gaps.csv)',
           '- [Round, source member and stored regime for every recall](../paper_materials/stage2_recalls.csv)',
           '- [Snapshot counts, recognition, recalls and parameters](../paper_materials/stage2_memory.csv)',
           '- [Coverage by stream and method](../paper_materials/stage2_coverage.csv)']
    for name,desc in figlist.items():
        body+=['',f'{desc}. [Figure](../paper_materials/{name}.pdf) · [Plotted values](../paper_materials/{name}.csv)']
    missing=[k for k in ['stage2_visits','stage2_return_accuracy','stage2_weights','stage2_ablations'] if k not in figlist]
    if missing:
        body+=['','Figures without eligible complete trajectories: '+', '.join(missing)+'.']
    if not passed and not failed:
        body+=['','C2 and C4 remain blinded pending completion of the development gate.']
    cuts=ROOT/'configs'/'stage2_cuts.json'
    if cuts.exists():
        body+=['','Recorded time cuts: '+cuts.read_text().strip()]
    path=REPORT/('REPORT_stage2_negative.md' if failed else 'REPORT_stage2.md')
    path.write_text('\n'.join(body)+'\n')
    if failed:
        (REPORT/'REPORT_stage2.md').write_text('# Stage II results\n\n'+headline+
            ' [Development gate diagnostics, baseline results and figures](REPORT_stage2_negative.md)\n')
    (MATERIAL/'stage2_numbers.json').write_text(json.dumps(dict(headline=headline,gate_status=status,
        gate=gate,calibration=calibration,discounts=discounts,hypotheses=outcomes,figures=figlist,tables=tables),allow_nan=False,indent=2)+'\n')
    if args.zip:
        from zipfile import ZipFile, ZIP_DEFLATED
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        tables_written = [*FIELDS,*(['gate'] if gate else []),*(['calibration'] if calibration else []),
                          *(['discounts'] if discounts else [])]
        material = [MATERIAL/'stage2_numbers.json',
                    *(MATERIAL/f'stage2_{key}.{ext}' for key in tables_written for ext in ('csv','tex')),
                    *(MATERIAL/f'{key}.{ext}' for key in figlist for ext in ('csv','tex','png','pdf'))]
        configs = [p for p in sorted((ROOT/'configs').glob('stage2_*.json'))
                   if (p.name!='stage2_frozen.json' or passed) and (p.name!='stage2_negative.json' or failed)]
        items = [path, *([REPORT/'REPORT_stage2.md'] if failed else []), *material,*configs,
                 *(sorted((ROOT/'docs').glob('PREREGISTRATION_stage2.md')) if passed else []),
                 *sorted((ROOT/'logs').glob('snapback_tuning.csv')),
                 *sorted((ROOT/'logs').glob('stage2_discounts.csv'))]
        with ZipFile(args.zip, 'w', ZIP_DEFLATED) as archive:
            for item in items:
                archive.write(item, item.relative_to(ROOT))
    print(headline)


if __name__=='__main__':
    main()
