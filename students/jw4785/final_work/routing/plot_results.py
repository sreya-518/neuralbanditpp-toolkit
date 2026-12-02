"""Generate the held-out trade-off and primary paired contrast figure."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import RESULTS


def main():
    with (RESULTS/'test_summary.csv').open() as f:
        rows = {(r['policy'], float(r['evaluation_lambda'])): r for r in csv.DictReader(f)}
    with (RESULTS/'contrasts.csv').open() as f:
        contrasts = [r for r in csv.DictReader(f) if float(r['evaluation_lambda'])==.25 and r['metric']=='utility']
    fig, (frontier, ci_ax) = plt.subplots(1,2,figsize=(10.8,4.6),gridspec_kw={'width_ratios':[1.22,1]},layout='constrained')
    statics = [rows[(m,0.)] for m in ['Fixed-Instant','Fixed-V2']]
    x=[float(r['cost_per_1000']) for r in statics]
    y=[100*float(r['match']) for r in statics]
    frontier.plot(x,y, color='#989da3',linewidth=1.5,label='Instant/V2 mixtures',zorder=1)
    for name,color,marker,offset in [('NB1','#287089','o',-1),('CA-NB1','#ae492a','D',1),
                                      ('LinUCB','#5b597d','^',1)]:
        rr=[rows[(name,l)] for l in [0.,.1,.25,1.]]
        x=[float(r['cost_per_1000']) for r in rr]
        y=[100*float(r['match']) for r in rr]
        frontier.scatter(x,y,c=color,marker=marker,s=40,label=name,zorder=3,edgecolor='white',linewidth=.6)
        if name=='CA-NB1':
            frontier.annotate('λ = 0.25',(x[2],y[2]),xytext=(9,-16),textcoords='offset points',color=color,fontsize=9)
    frontier.set_xlabel('Historical estimated USD per 1,000 questions')
    frontier.set_ylabel('Numeric final-answer match (%)')
    frontier.set_title('Cost and match across four penalties',loc='left',fontsize=12,weight='bold')
    frontier.legend(loc='lower right', fontsize=8, frameon=False)
    names=['NB1','LinUCB','Validation-best fixed','Validation-budget mixture']
    labels=['NB1','LinUCB','Best fixed (val.)','Budget mixture (val.)']
    for j,(name,label) in enumerate(zip(names,labels)):
        r=next(row for row in contrasts if row['comparator']==name)
        mid,lo,hi=[float(r[k])*100 for k in ['delta','ci_low','ci_high']]
        ci_ax.errorbar(mid,j,xerr=[[mid-lo],[hi-mid]],fmt='o',color='#ae492a',capsize=3)
    ci_ax.set_yticks(np.arange(len(labels)),labels)
    ci_ax.invert_yaxis()
    ci_ax.axvline(0,color='#9199a3',ls='--',lw=1)
    ci_ax.set_xlabel('CA-NB1 minus comparator (utility × 100)')
    ci_ax.set_title('Paired contrasts at λ = 0.25',loc='left',fontsize=12,weight='bold')
    for ax in (frontier,ci_ax):
        ax.grid(alpha=.15)
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(RESULTS/'routing_test.png',dpi=200,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
