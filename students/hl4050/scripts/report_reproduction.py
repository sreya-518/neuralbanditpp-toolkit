"""Build the final Figure 1 report from complete, paired ten-seed cohorts."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ncb import figures as figstyle
from ncb.reproduction import methods

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "paper_materials"
REPORT = ROOT / "reports/REPORT_reproduction_final.md"
CHECKS = ROOT / "results/checkpoints/repro_final"
SEEDS = np.arange(10,20)
TIMES = np.arange(5000, 2_500_001, 5000)
PAPER = json.loads((ROOT / "configs/figure1_digitized.json").read_text())
POINTS = np.array(PAPER["times"])
STREAMS = {"C0":"stationary","C1":"drift"}
BASELINES = ["Banditron","LinUCB","LinTS"]
NB2_PER = "NB2-printed (per model)"
NB2_DRAWN = "NB2-printed (drawn model)"
NB3_PRINTED = "NB3-printed"
NB2_T1 = "NB2 (T1)"
NB3_MARGINAL = "NB3 (committee-wide)"
COMMITTEES = [NB2_PER,NB2_DRAWN,NB3_PRINTED,NB2_T1,NB3_MARGINAL]
VERSIONS = {"As printed, per model":(NB2_PER,NB3_PRINTED),
            "As printed, drawn model":(NB2_DRAWN,NB3_PRINTED),
            "Figure-matching":(NB2_T1,NB3_MARGINAL)}


def summarize(x):
    x = np.asarray(x)
    mean = x.mean(axis=0)
    half = 2.262*x.std(axis=0, ddof=1)/np.sqrt(len(SEEDS))
    return mean, mean-half, mean+half


def ci_fields(x):
    return dict(zip(("mean","low95","high95"), map(float, summarize(x))))


def get_data():
    logs, missing = {}, []
    for stream in STREAMS:
        for name in methods():
            paths = [CHECKS / stream / name / f"{s}.npz" for s in SEEDS]
            absent = [int(s) for s,p in zip(SEEDS, paths) if not p.exists()]
            if absent:
                missing.append(dict(stream=stream, method=name, missing_seeds=absent))
                continue
            curves = []
            for p in paths:
                with np.load(p) as z:
                    r = z["cum_reward"]
                    delta = np.diff(r, prepend=0)
                    if r.shape != TIMES.shape or not np.all((delta >= 0) & (delta <= 5000)) or not np.array_equal(r, r.astype(np.int64)):
                        raise ValueError(f"Invalid cumulative rewards in {p}")
                    curves.append(r)
            logs[stream,name] = np.array(curves)
    return logs, missing


def paper_method(label):
    for prefix in ["Banditron", "LinUCB","LinTS","NB2","NB3"]:
        if label.startswith(prefix):
            return prefix


def reference(stream, name):
    submitted = PAPER["regret_thousands"][STREAMS[stream]].get(paper_method(name), [None]*len(POINTS))
    return [x*1000 if x is not None else None for x in submitted]


def recovery(r):
    """First completed 5k block meeting 95% of the seed's preceding 100k accuracy."""
    blocks = np.diff(r, axis=1, prepend=0) / 5000
    elapsed, hit = [], []
    for start in range(100,len(TIMES),100):
        meets = blocks[:, start:start+100] >= .95*blocks[:,start-20:start].mean(axis=1)[:,None]
        hit.append(meets.any(axis=1))
        elapsed.append(np.where(hit[-1], (meets.argmax(axis=1)+1)*5000, 500_000))
    return np.array(elapsed).T, np.array(hit).T


def paired(r_a, r_b):
    # R_a - R_b = reward_b - reward_a, so a negative difference favors a.
    diffs = r_b[:,-1] - r_a[:,-1]
    return {**ci_fields(diffs), "wins":int((diffs<0).sum()), "ties":int((diffs==0).sum())}, diffs


def endpoint_tables(logs):
    acc, pts, paired_rows, paired_seeds, recoveries = [], [], [], [], []
    for (stream,name),r in logs.items():
        key = dict(stream=stream,method=name)
        a = (r[:,-1]-r[:,-21])/1000
        target = PAPER["accuracy_last_100k"].get(STREAMS[stream],{}).get(paper_method(name))
        target_pct = None if target is None else round(100 * target, 6)
        summary = ci_fields(a)
        acc.append(dict(**key, **summary, paper_pct=target_pct,
                        within_10pct=None if target is None else abs(summary["mean"] - target_pct) <= .1 * target_pct))
        for t,p in zip(POINTS,reference(stream,name)):
            data = ci_fields(.93*t-r[:,t//5000-1])
            pts.append(dict(**key,rounds=int(t),**data,paper=p,
                            within_10pct=None if p is None else bool(abs(data["mean"]-p)<=.1*p)))
        if name in COMMITTEES:
            for linear in ["LinUCB","LinUCB (10k refresh)"]:
                if (stream,linear) in logs:
                    stats, diffs = paired(r,logs[stream,linear])
                    paired_rows.append(dict(**key,reference=linear,**stats))
                    paired_seeds.extend(dict(**key,reference=linear,seed=int(s),difference=float(d)) for s,d in zip(SEEDS,diffs))
        if stream=="C1":
            rec,hit = recovery(r)
            for ix in range(4):
                recoveries.append(dict(**key,drift_at=(ix+1)*500_000,**ci_fields(rec[:,ix]),
                                       reached=int(hit[:,ix].sum()),
                                       in_paper_range=int(((rec[:,ix]>=75000)&(rec[:,ix]<=350000)).sum())))
    return dict(accuracy=acc,points=pts,paired=paired_rows,paired_seeds=paired_seeds,recovery=recoveries)


def order_tables(logs):
    rows=[]
    def rank(values):
        return " < ".join(" = ".join(n for n,v in values.items() if v==p)
                          for p in sorted({v for v in values.values() if v is not None}))
    for stream in STREAMS:
        for t in (1_000_000, 2_500_000):
            for version,(nb2,nb3) in VERSIONS.items():
                methods_=BASELINES+[nb2,nb3]
                if not all((stream,n) in logs for n in methods_):
                    continue
                measured = {n:float(.93*t-logs[stream,n][:,t//5000-1].mean()) for n in methods_}
                paper = {paper_method(n): reference(stream,n)[list(POINTS).index(t)] for n in methods_}
                rows.append(dict(stream=stream,rounds=t,version=version,
                    measured_order=rank(measured), paper_readable_order=rank(paper),
                    paper_unreadable=", ".join(n for n,v in paper.items() if v is None)))
    return rows


def statements(logs):
    rows=[]
    def rate(version, n, text, conditions):
        if conditions is None:
            status = "unassessed"
            yes=total=None
        else:
            yes, total = int(np.sum(conditions)), len(conditions)
            status = "holds" if yes == total else ("partly" if yes else "does not hold")
        rows.append(dict(version=version,statement=n,operational_check=text,status=status,
                         comparisons_holding=yes,comparisons_total=total))
    for v,(nb2,nb3) in VERSIONS.items():
        for stream in STREAMS:
            names = BASELINES+[nb2,nb3]
            complete = all((stream,n) in logs for n in names)
            R = {n:.93*POINTS-logs[stream,n][:,POINTS//5000-1].mean(axis=0) for n in names} if complete else {}
            if stream=="C0":
                rate(v,1,"Banditron has highest stationary regret at each digitized time",
                     [all(R["Banditron"][i]>R[n][i] for n in names[1:]) for i in range(7)] if complete else None)
                rate(v,2,"Each stationary linear endpoint is within 10% of NB3",
                     [abs(R[n][-1]-R[nb3][-1])<=.1*R[nb3][-1] for n in BASELINES[1:]] if complete else None)
                rate(v,3,"NB2 leads all four comparators at each stationary time (proxy for fastest convergence)",
                     [all(R[nb2][i]<R[n][i] for n in names if n!=nb2) for i in range(7)] if complete else None)
            else:
                rate(v,4,"Linear regret exceeds Banditron at every sampled time strictly after the first drift",
                     [R[n][i]>R["Banditron"][i] for n in BASELINES[1:] for i in range(1,7)] if complete else None)
                rate(v,5,"Each committee beats all three baselines by final drift regret",
                     [R[n][-1]<R[b][-1] for n in (nb2,nb3) for b in BASELINES] if complete else None)
                rate(v,6,"NB3 beats NB2 at final drift endpoint", [R[nb3][-1]<R[nb2][-1]] if complete else None)
                recs = [recovery(logs[stream,n])[0].ravel() for n in [nb2,nb3] if (stream,n) in logs]
                rate(v,7,"Recovery falls in 75k–350k across the two committees, four drifts and ten seeds",
                     list((np.concatenate(recs)>=75000)&(np.concatenate(recs)<=350000)) if len(recs)==2 else None)
        ok = all((s,n) in logs for s in STREAMS for n in [nb2,nb3,"LinUCB"])
        rate(v,8,"Each committee beats immediate LinUCB at the endpoint on both streams",
             [logs[s,n][:,-1].mean()>logs[s,"LinUCB"][:,-1].mean() for s in STREAMS for n in (nb2,nb3)] if ok else None)
    return rows


def best_member(logs):
    rows=[]
    for stream in STREAMS:
        candidates=[n for n in methods() if n.startswith("NB1-printed")]
        if not all((stream,n) in logs for n in candidates):
            continue
        winner=max(candidates,key=lambda n:logs[stream,n][:,-1].mean())
        for c in COMMITTEES:
            if (stream,c) in logs:
                comparison,_=paired(logs[stream,c],logs[stream,winner])
                rows.append(dict(stream=stream,method=c,best_single=winner,**comparison,
                                 beats_best=comparison["mean"]<0))
    return rows


def display(x):
    if x is None or x=="":
        return "—"
    if isinstance(x,float):
        return f"{x:,.3f}".rstrip("0").rstrip(".")
    if isinstance(x,bool):
        return "yes" if x else "no"
    return str(x)


def tex(x):
    mapping={"&":r"\&","%":r"\%","_":r"\_","#":r"\#","<":r"$<$","—":"--","–":"--"}
    return "".join(mapping.get(c,c) for c in display(x))


def write_table(name, rows, columns):
    labels = columns.split(",")
    if rows and list(rows[0]) != labels:
        raise ValueError((name, labels, list(rows[0])))
    stem = MATERIALS / f"reproduction_{name}"
    with stem.with_suffix(".csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=labels)
        w.writeheader()
        w.writerows(rows)
    lines=[r"\begin{tabular}{"+"l"*len(labels)+"}",r"\toprule",
           " & ".join(tex(c.replace("_"," ")) for c in labels)+r" \\",r"\midrule"]
    lines += [" & ".join(tex(row[c]) for c in labels)+r" \\" for row in rows]
    stem.with_suffix(".tex").write_text("\n".join([*lines,r"\bottomrule",r"\end{tabular}",""]))
    return "\n".join(["| "+" | ".join(c.replace("_"," ") for c in labels)+" |",
                      "| "+" | ".join("---" for _ in labels)+" |",
                      *["| "+" | ".join(display(row[c]) for c in labels)+" |" for row in rows]])


def figure(logs):
    import matplotlib.pyplot as plt
    figstyle.set_style()
    fig, axes=plt.subplots(2,2,figsize=(8.1,5.8),sharex=True,sharey="col")
    data=[]
    groups=[("As printed",[NB2_PER,NB2_DRAWN,NB3_PRINTED]),("Figure-matching",[NB2_T1,NB3_MARGINAL])]
    shapes={"Banditron":"s","LinUCB":"^","LinTS":"v","NB2":"o","NB3":"D"}
    for i,(v,policies) in enumerate(groups):
        for j,stream in enumerate(STREAMS):
            ax=axes[i,j]
            for name in BASELINES+policies:
                category=paper_method(name)
                color=figstyle.METHOD_COLOR[category.lower()]
                paper=dict(zip(POINTS, reference(stream,name)))
                points=[(t,p) for t,p in paper.items() if p is not None]
                if points and name!=NB2_DRAWN:
                    px,py=zip(*points)
                    ax.plot(px,py,linestyle="none",marker=shapes[category],ms=3,mfc="none",mec=color,zorder=4)
                if (stream,name) not in logs:
                    if name!=NB2_DRAWN:
                        data.extend((v,stream,name,int(t),None,None,None,p) for t,p in points)
                    continue
                x=np.r_[0,TIMES]
                r=logs[stream,name]
                mean,lo,hi=summarize(np.column_stack((np.zeros(len(r)),.93*TIMES-r)))
                line={"LinTS":"--","LinUCB":":",NB2_DRAWN:"-."}.get(name,"-")
                legend=name.replace("NB2-printed (","NB2 (").replace("NB3-printed","NB3")
                ax.plot(x,mean,ls=line,color=color,label=legend)
                ax.fill_between(x,lo,hi,color=color,alpha=.10,linewidth=0)
                for t,m,l,h in zip(x,mean,lo,hi):
                    data.append((v,stream,name,int(t),m,l,h,paper.get(t)))
            ax.set_title(f"{v} · {stream} ({STREAMS[stream]})")
            figstyle.millions(ax)
            figstyle.thousands(ax)
            if j==0:
                ax.set_ylabel("Cumulative regret (thousands)")
            if i==1:
                ax.set_xlabel("Rounds (millions)")
            if j==0:
                ax.plot([],[],linestyle="none",marker="o",mfc="none",mec=figstyle.MUTED,
                        ms=3,label="Published reading")
                ax.legend(loc="upper left",fontsize=6)
    fig.tight_layout()
    figstyle.save(fig,"figure_R1",MATERIALS)
    with (MATERIALS/"figure_R1.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["version","stream","method","rounds","mean","low95","high95","paper"])
        w.writerows(data)


def frozen_validation(logs):
    rows = []
    with (ROOT / "configs/frozen_trajectory_digests.csv").open() as f:
        for row in csv.DictReader(f):
            stream, method, seed = row["stream"], row["method"], int(row["seed"])
            if (stream,method) not in logs:
                continue
            path = logs[stream,method][seed-10].astype("<i8").tobytes()
            match = hashlib.sha256(path).hexdigest() == row["reward_sha256"]
            rows.append(dict(stream=stream, method=method, seed=seed,
                             all_500_checkpoints_match=match, archived_source=row["source"]))
    return rows


def replay_diagnostics(path):
    reference = ROOT / "configs/frozen_seed10_t1_diagnostics.json"
    source = reference.read_bytes()
    # The archived confirmation run ledger pins the diagnostic JSON separately
    # from the rewards CSV. Preserve that distinction in the independent replay.
    digest = hashlib.sha256(source).hexdigest()
    if digest != "610e29eb137c5f73a87bfe72c649b7c7b18f57094fabbc13fb7cb26fe64e39f5":
        raise ValueError(f"Archived T1 diagnostic checksum mismatch in {reference}")
    if not path.exists():
        return {"status":"pending","source_sha256":digest}
    record = json.loads(source)
    members = record["members"]
    with np.load(path) as z:
        rewards = z["cum_reward"]
        weights = z["weight_log"][-1, 0]
        values = dict(log_weight=z["final_log_weights"], weight=weights,
                      probability=.9*weights + .1/len(weights),
                      tail_greedy_hits=z["member_hits"][-20:].sum(axis=0),
                      tail_selected=z["sel_counts"][-20:].sum(axis=0),
                      lifetime_selected=z["sel_counts"].sum(axis=0))
        checks = {key:bool(np.array_equal(value,[m[key] for m in members])) for key,value in values.items()}
        scalars = dict(start=int(z["start"]), non_greedy_plays=int(z["cum_explore"][-1]),
                       total_reward=int(rewards[-1]), committee_tail_hits=int(rewards[-1]-rewards[-21]),
                       leader=int(np.argmax(weights)))
        checks.update({key:value==record[key] for key,value in scalars.items()})
    return {"status":"exact" if all(checks.values()) else "mismatch", "source_sha256":digest,
            "members":len(members), "field_agreement":checks}


def development_table(gate):
    rows = []
    for label, tails in sorted(gate.get("per_seed_pct", {}).items()):
        stream, method = label.split("/")
        targets = gate.get("plain_accuracy_pct", {})
        windows = gate.get("comparison_window_rounds", {})
        if label in targets:
            sample = gate["c1_final50k_per_seed_pct"][label] if stream == "C1" else tails
            measured = float(np.mean(list(sample.values())))
        else:
            measured = None
        rows.append(dict(stream=stream, method=method, seeds=",".join(map(str,sorted(tails))),
                         tail100k_pct=gate["tail_accuracy_pct"][label], check_rounds=windows.get(label),
                         printed_pct=measured, plain_pct=targets.get(label),
                         difference_pp=gate.get("difference_pp", {}).get(label)))
    return rows


def build():
    MATERIALS.mkdir(exist_ok=True)
    REPORT.parent.mkdir(exist_ok=True)
    logs,missing=get_data()
    tables=endpoint_tables(logs)
    tables["frozen_validation"]=frozen_validation(logs)
    tables["order"]=order_tables(logs)
    tables["statements"]=statements(logs)
    tables["best_single"]=best_member(logs)
    gate_file=ROOT/"results/repro_check_gate.json"
    gate = json.loads(gate_file.read_text()) if gate_file.exists() else {"status":"pending"}
    tables["development"]=development_table(gate)
    columns={
        "frozen_validation":"stream,method,seed,all_500_checkpoints_match,archived_source",
        "accuracy":"stream,method,mean,low95,high95,paper_pct,within_10pct",
        "points":"stream,method,rounds,mean,low95,high95,paper,within_10pct",
        "paired":"stream,method,reference,mean,low95,high95,wins,ties",
        "paired_seeds":"stream,method,reference,seed,difference",
        "recovery":"stream,method,drift_at,mean,low95,high95,reached,in_paper_range",
        "order":"stream,rounds,version,measured_order,paper_readable_order,paper_unreadable",
        "statements":"version,statement,operational_check,status,comparisons_holding,comparisons_total",
        "best_single":"stream,method,best_single,mean,low95,high95,wins,ties,beats_best",
        "development":"stream,method,seeds,tail100k_pct,check_rounds,printed_pct,plain_pct,difference_pp",
    }
    captions={
        "frozen_validation":"Per-seed agreement with the 500 frozen reward checkpoints",
        "accuracy":"Accuracy over the last 100,000 plays (%)",
        "points":"Cumulative regret and the seven Figure 1 readings",
        "paired":"Paired endpoint regret difference, committee minus LinUCB",
        "paired_seeds":"Seed-level endpoint differences",
        "recovery":"Recovery rounds after each drift",
        "order":"Order of mean regret from lowest to highest",
        "statements":"Assessment of the eight claims",
        "best_single":"Comparison with the best NB1-printed member in hindsight",
        "development":"Development-seed implementation check",
    }
    markdown={n:write_table(n, rows, columns[n]) for n,rows in tables.items()}
    figure(logs)
    replay = ROOT/"results/checkpoints/a6_replay/C0/NB2 (T1)/10.npz"
    diagnostics = replay_diagnostics(replay)
    replay_agreement=None
    if replay.exists() and ("C0",NB2_T1) in logs:
        with np.load(replay) as rp:
            replay_agreement=bool(np.array_equal(rp["cum_reward"],logs["C0",NB2_T1][0]))
    (MATERIALS/"reproduction_numbers.json").write_text(json.dumps(
        dict(n_per_reported_cohort=10,complete_cohorts=len(logs),missing=missing,dev_gate=gate,
             independent_a6_replay_exact=replay_agreement, independent_a6_diagnostics=diagnostics,
             **tables),indent=2,allow_nan=False)+"\n")
    text=["# Final reproduction of Figure 1",
          "Allesiardo, Féraud and Bouneffouf (2014) use cumulative regret against a 93% reference. We compare the printed greedy-arm update and the two frozen figure-matching committees on the same 94-input Covertype stream.",
          f"Completed evaluation cohorts cover {len(logs)} of {2*len(methods())} method–stream combinations. The Figure 1 comparisons use all ten evaluation seeds (10–19). The development check uses seeds 0–2. Missing seeds and cohorts are listed in the machine-readable results.",
          "## Committees against LinUCB",
          "Negative differences mean the committee earned more reward. The two-sided 95% intervals use paired seed differences and the specified multiplier of 2.262. Wins count strictly lower regret."]
    for row in tables["paired"]:
        if row["reference"]!="LinUCB":
            continue
        text.append(f"- {row['stream']}, {row['method']}: {row['mean']:+,.0f} regret "
                    f"(95% interval {row['low95']:+,.0f} to {row['high95']:+,.0f}), {row['wins']}/10 wins.")
    text.extend(["## Method and interpretation",
                 "Each round reveals only the chosen arm’s reward. Accuracy is the fraction correct over the final 100,000 rounds. Regret at round T is 0.93 × T minus cumulative reward. Both linear widths are 0.1 and ridge is 1 in the frozen manifests. The 10k variants accumulate every observation and refresh coefficients and inverses once every 10,000 rounds.",
                 "NB2-printed (per model) trains a member only when its own greedy arm was played. NB2-printed (drawn model) trains every member on the played arm when that arm was the selected member’s greedy choice. NB3-printed applies the latter condition to the committee’s greedy action. Each eligible gradient is divided by the greedy action probability. The frozen T1 trains only the drawn member, plays greedily and uses a plain step. Frozen NB3 trains all members with the pre-draw committee action probability.",
                 "The frozen trajectories were imported from prior ten-seed runs and verified against archived checksums and per-seed records. This avoids counting the same trajectory twice. Independent A6 seed-10 NB2 replay, all 500 reward checkpoints: "
                 + ("exact match." if replay_agreement else "mismatch." if replay_agreement is False else "pending."),
                 "The development gate used seeds 0–2 on both streams. Its status is "+gate["status"]+". "
                 "For C0, the drawn-model NB2 and NB3 checks compare final 100,000-round accuracy to the historical plain-step runs. "
                 "For C1 the archived plain-step curves supply a like-for-like accuracy target for the final 50,000 rounds, computed by differencing their last two recorded regret values. "
                 "The primary C1 accuracy tables still use 100,000 rounds.",
                 "Within-10% flags compare each mean regret or accuracy to its corresponding readable paper value. The paper supplies approximate points and stationary accuracy, with no seed intervals. The published stationary NB3 and linear readings coincide. Recovery is the end of the first 5,000-round block reaching 95% of the preceding 100,000-round mean accuracy. Unrecovered seeds contribute the full 500,000 rounds. The recovery table reports how many seeds met the threshold and how many recovery times fell in the published range.",
                 "For the claims, “holds” requires every listed comparison, “partly” requires at least one, and “does not hold” means zero. Curve order and the best single model use mean regret on these seeds. Differences against the best single are descriptive because the same seeds identified it. Ties count separately.",
                 "![Pointwise mean cumulative regret with 95% intervals; open symbols are the paper readings.](../paper_materials/figure_R1.png)"])
    matches = sum(r["all_500_checkpoints_match"] for r in tables["frozen_validation"])
    text.append(f"Archive digest comparison: {matches}/{len(tables['frozen_validation'])} available frozen committee trajectories match all 500 logged reward totals.")
    if diagnostics["status"] != "pending":
        failed = [k for k,v in diagnostics["field_agreement"].items() if not v]
        text.append("Independent replay diagnostics matched the archived T1 run for all 15 members, "
                    "including final log weights, selection probabilities and counts, and tail greedy hits."
                    if not failed else "Independent T1 replay diagnostic fields that differed: " + ", ".join(failed) + ".")
    if missing:
        text.append("## Incomplete cohorts")
        text.extend(f"- {row['stream']} {row['method']}: {', '.join(str(s) for s in row['missing_seeds'])} outstanding." for row in missing)
    for name in ["paired","order","statements","best_single","accuracy","points","recovery","paired_seeds","frozen_validation","development"]:
        text.extend([f"## {captions[name]}",
                     f"[CSV](../paper_materials/reproduction_{name}.csv) · [LaTeX](../paper_materials/reproduction_{name}.tex)",
                     markdown[name] if tables[name] else "No complete cohort for this comparison."])
    REPORT.write_text("\n\n".join(text)+"\n")
    print(f"Rendered {len(logs)} complete cohorts; {len(missing)} outstanding.")


def package(path):
    files = [REPORT, ROOT / "docs/reproduction_search.md", ROOT / "configs/figure1_digitized.json",
             ROOT / "configs/frozen_trajectory_digests.csv", ROOT / "configs/frozen_seed10_t1_diagnostics.json",
             *MATERIALS.glob("reproduction_*"), *MATERIALS.glob("figure_R1.*"),
             *(ROOT / "docs/search_sources").rglob("*")]
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".partial")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in files:
            if p.is_file():
                z.write(p,p.relative_to(ROOT))
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("corrupt reproduction archive")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="also export a reproduction materials archive to this path")
    args = parser.parse_args()
    build()
    if args.zip is not None:
        package(args.zip)
