"""Reference scores for the EV battery-fault task: supervised models that see EVERY true label (the bandits never do),
on the same 22 features and the same vehicle split. Writes results/tables/ev_reference.json.
  * random_forest : trained on all online vehicles, tested on the 200 held-out vehicles
  * rf_LFP_to_NCM : trained on LFP vehicles only, tested on held-out NCM vehicles (what a frozen model gets when a
                    new chemistry arrives)
  * majority      : always answer "normal"
"""
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from common import ROOT
from neuralbandit_pp.ev_battery import load_ev, vehicle_split

d = load_ev()
X, y = d["X"], d["y"]
on, ho = vehicle_split(d)
score = lambda yt, yp: dict(acc=float(accuracy_score(yt, yp)), macro_f1=float(f1_score(yt, yp, average="macro")))
rf = RandomForestClassifier(500, random_state=0, n_jobs=-1).fit(X[on], y[on])
lfp, ncm = on & (d["chem"] == 0), ho & (d["chem"] == 1)
rf2 = RandomForestClassifier(500, random_state=0, n_jobs=-1).fit(X[lfp], y[lfp])
out = dict(random_forest=score(y[ho], rf.predict(X[ho])), rf_LFP_to_NCM=score(y[ncm], rf2.predict(X[ncm])),
           majority=score(y[ho], np.zeros(ho.sum(), int)),
           n_segments=int(len(y)), n_online_segments=int(on.sum()), n_heldout_segments=int(ho.sum()),
           n_vehicles=int(len(np.unique(d["vehicle"]))), n_heldout_vehicles=int(len(np.unique(d["vehicle"][ho]))),
           class_counts_segments=np.bincount(y).tolist())
(ROOT / "results" / "tables" / "ev_reference.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
