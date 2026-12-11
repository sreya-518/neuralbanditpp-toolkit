"""Compare stored results with Figure 1 of Allesiardo et al. (2014).

    python scripts/compare_figure1.py repro_stationary repro_drift repro_caps_stationary ...

For every algorithm variant it prints the cumulative regret (thousands, against a 93% reference, as in the
paper) at the time points read from the figure, the deviation from the paper at 2.5M rounds, the largest
deviation over all time points that have a reading, and the accuracy on the last 100,000 rounds.
The algorithm is taken from the first word of the label (NB2, NB3, Banditron, LinUCB, LinTS); the panel
(stationary or drift) from the stored configuration.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ncb.runner import load_experiment  # noqa: E402

TARGET = json.loads((ROOT / "configs" / "figure1_digitized.json").read_text())
REF = TARGET["reference_accuracy"]
TIMES = TARGET["times"]


def summarise(name):
    rows = []
    stacked, meta = load_experiment(name)
    for label, d in stacked.items():
        cfg = meta["configs"][label]
        panel = "drift" if cfg["drift_period"] > 0 else "stationary"
        alg = label.split()[0]
        log_every, horizon = cfg["log_every"], cfg["horizon"]
        cr = d["cum_reward"]
        paper = TARGET["regret_thousands"][panel].get(alg)
        reg, dev = [], []
        for j, t in enumerate(TIMES):
            if t > horizon or t % log_every:
                reg.append(None)
                continue
            r = float((REF * t - cr[:, t // log_every - 1]).mean() / 1000.0)
            reg.append(r)
            if paper is not None and paper[j] is not None:
                dev.append(100.0 * (r / paper[j] - 1.0))
        sd = float((REF * horizon - cr[:, -1]).std(ddof=1) / 1000.0) if cr.shape[0] > 1 else float("nan")
        w = min(100_000, horizon) // log_every
        before = cr[:, -w - 1] if cr.shape[1] > w else 0.0
        acc = float(((cr[:, -1] - before) / (w * log_every)).mean())
        acc_paper = TARGET["accuracy_last_100k"].get(panel, {}).get(alg)
        dev_final = 100.0 * (reg[-1] / paper[-1] - 1.0) if (paper and reg[-1] is not None) else float("nan")
        dev_max = max((abs(v) for v in dev), default=float("nan"))
        rows.append(dict(panel=panel, alg=alg, label=label, reg=reg, dev_final=dev_final, dev_max=dev_max,
                         acc=acc, acc_paper=acc_paper, n=int(cr.shape[0]), sd=sd))
    return rows


def main(names):
    rows = [r for name in names for r in summarise(name)]
    rows.sort(key=lambda r: (r["panel"] != "stationary", r["alg"], r["dev_max"] if r["dev_max"] == r["dev_max"] else 1e9))
    print(f"{'panel':10s} {'variant':46s}" + "".join(f"{t / 1e6:>7.2f}M" for t in TIMES)
          + "   dev@2.5M  max|dev|   acc(last100k)  paper  seeds     sd")
    last = None
    for r in rows:
        if (r["panel"], r["alg"]) != last:
            paper = TARGET["regret_thousands"][r["panel"]].get(r["alg"])
            if paper:
                print(f"{r['panel']:10s} {r['alg'] + ' (paper, read from figure)':46s}"
                      + "".join(f"{'' if v is None else v:>8}" for v in paper))
            last = (r["panel"], r["alg"])
        cells = "".join(f"{'' if v is None else format(v, '8.0f'):>8}" for v in r["reg"])
        acc_paper = f"{100 * r['acc_paper']:4.0f}%" if r["acc_paper"] else "    -"
        print(f"{'':10s} {r['label']:46.46s}{cells}   {r['dev_final']:+7.1f}%  {r['dev_max']:6.1f}%   "
              f"{100 * r['acc']:10.1f}%   {acc_paper}  {r['n']:4d} {r['sd']:6.0f}")
    print("\nAcceptance target: every curve within 10% of the paper at 2.5M and at the mid-run readings, the same "
          "ordering of the algorithms, accuracy within 3 points.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
