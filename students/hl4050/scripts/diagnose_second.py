"""Reproduce the pre-change stationary diagnosis from development checkpoints."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ncb.snapback_audit import AUDIT_FIELDS
from stage2_control import DEV, devrun, total


def diagnosis():
    rows=[]
    for seed in DEV:
        first=devrun('stage2_gate_05','C0/SnapBack',seed)
        replay=devrun('stage2_second_diagnose','C0/SnapBack',seed)
        tc=devrun('stage2_references','C0/TC',seed)
        for key in first:
            if key != 'seconds':
                np.testing.assert_array_equal(first[key],replay[key],err_msg=f'{seed}: {key}')
        row=dict(seed=seed,rounds=int(first['seg_end'][0]),tc_regret=total(tc),sb_regret=total(first),
                 tc_hits=int(tc['cum_reward'][-1]),writes=int(first['writes'].sum()),
                 **dict(zip(AUDIT_FIELDS,replay['audit_totals'],strict=True)))
        assert row['actual_hits']==first['cum_reward'][-1]
        row['share_cost']=row['mixed_live_share_hits']-row['actual_hits']
        row['vote_cost']=row['live_only_live_share_hits']-row['mixed_live_share_hits']
        row['recall_cost']=row['no_recall_live_only_hits']-row['live_only_live_share_hits']
        row['history_residual']=row['tc_hits']-row['no_recall_live_only_hits']
        row['total_excess']=row['sb_regret']-row['tc_regret']
        assert sum(row[k] for k in ('share_cost','vote_cost','recall_cost','history_residual'))==row['total_excess']
        rows.append(row)
    return rows


def main():
    rows=diagnosis()
    out=ROOT/'paper_materials'/'stage2_second_diagnosis.csv'
    with out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def summed(key):
        return sum(row[key] for row in rows)
    def mean(key,denom):
        return summed(key)/summed(denom)
    gate_file=ROOT/'logs'/'snapback_tuning.csv'
    with gate_file.open() as f:
        first=next(r for r in csv.DictReader(f) if int(r['configuration'])==5)
    lines=['# SnapBack, second attempt','',
           '## Stationary diagnosis before modifying the method','',
           f"The first attempt failed its development gate. On the three original development seeds, configuration 5 closed {float(first['H1_gap_closed']):.2%} of the C3 return-regret gap and had {float(first['H2_regret_ratio']):.5f} times TC’s C0 regret. The gate required at least 50% and at most 1.02000, respectively. This second attempt reuses seeds 0–2 for diagnosis and selection.",'',
           f"Across {summed('rounds'):,} stationary rounds, configuration 5 incurred {summed('sb_regret'):,.0f} regret against TC’s {summed('tc_regret'):,.0f}, a difference of {summed('total_excess'):,.0f}. The diagnostic replay matched the first run on every saved reward checkpoint, exploration count, recall event, available weight trace and segment statistic for all three seeds.",'',
           '| Seed | Snapshot share | Snapshot votes | Recall | History and interactions | Total extra regret |',
           '|---|---:|---:|---:|---:|---:|']
    cols=('share_cost','vote_cost','recall_cost','history_residual','total_excess')
    lines.extend('| '+str(r['seed'])+' | '+' | '.join(f"{r[c]:+,.0f}" for c in cols)+' |' for r in rows)
    lines+=['| **Sum** | '+' | '.join(f"**{summed(c):+,.0f}**" for c in cols)+' |','',
        'Positive entries are additional errors. The split follows a specified order. At each round the probes scored the same context and used the same IGW uniform as the original run. Every probe learned from the actual played arm and observed reward. The write times, destinations, frozen slot contents and recall opportunities came from the original run. Only the evaluator saw the rewarded arm for a hypothetical play.','',
        f"**Snapshot share.** Redirecting the 0.001 share distribution to live members changed {summed('mixed_full_share_vs_live_share_changed_actions'):,.0f} scored actions. The bank held {mean('actual_snapshot_mass_sum','rounds'):.2%} of pre-play weight averaged over all rounds. With the live-only distribution it held {mean('shadow_snapshot_mass_sum','rounds'):.2%}. The sum of the original direct floor allocations was {summed('share_floor_mass_sum'):,.2f} units of probability mass over all updates. After subtracting the proportional deduction from snapshots, the net share-step transfer into the bank was {summed('net_share_to_bank_sum'):+,.2f}. Bank weights also changed through predictive loss, writes and recalls.",'',
        f"**Snapshot votes.** With the alternate share rule in both scoring probes, suppressing snapshot votes and renormalizing live weights changed {summed('shadow_mixed_vs_live_changed_actions'):,.0f} actions. Across all original rounds, a snapshot led before the play on {mean('actual_snapshot_leader_rounds','rounds'):.2%}.",'',
        f"**Recalls.** After suppressing snapshot votes, the last probe also kept each source network learning continuously and omitted its weight exchange with the snapshot. This changed {summed('live_with_vs_without_recall_changed_actions'):,.0f} scored actions. There were {summed('recalls'):,.0f} stationary recalls after {summed('writes'):,.0f} writes. Restoring moved an average of {mean('recall_source_mass_gain_sum','recalls'):.2%} of total weight into the source per recall. The mean source–snapshot absolute prediction difference over the last 512 contexts and all arms was {mean('recall_prediction_distance_sum','recalls'):.5f}. On {summed('recall_distances_over_tau'):,.0f} recalls that distance exceeded the frozen threshold.",'',
        '**History and interactions.** The residual compares the final probe on SnapBack’s observed history with TC on its own history. Earlier actions change feedback, future network weights, and the bank. Even without voting, shadow slots participate in loss normalization. These effects cannot be individually identified from one logged trajectory. The diagnostic columns are successive on-history differences. Their attribution depends on the order of the probes and does not estimate the stand-alone performance of three policies.','',
        '[Per-seed counters and decomposition](../paper_materials/stage2_second_diagnosis.csv)','']
    dest=ROOT/'reports'/'REPORT_stage2_second_attempt.md'
    existing=dest.read_text() if dest.exists() else ''
    head='\n'.join(lines)
    if existing and existing!=head and not existing.startswith(head):
        raise ValueError('existing report differs from the reproducible diagnosis')
    if not existing:
        dest.write_text(head)
    print(head)


if __name__=='__main__':
    main()
