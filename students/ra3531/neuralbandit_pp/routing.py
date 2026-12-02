"""Bandit task. One round = one prompt:
context = the prompt text -> TF-IDF -> 10 SVD components (same 10-continuous-input shape as Covertype, binned at 5/10/20/40 bins) + the task category (benchmark / MMLU subject)
as one-hot binary inputs;
action  = which LLM to call; reward = 1 if its saved answer is correct, minus the price of the call.
prices  = each model's mean cost per prompt, divided by the most expensive model's, times LAMBDA (the "willingness to pay" of RouterBench).
So with LAMBDA = 0.3 the most expensive model costs 0.3 per call.
Protocol: prompts in a fixed random order; the first 10% are calibration only (fit TF-IDF/SVD/bins, never scored), the rest is the stream, every prompt seen once.
Metric: average net reward and accuracy on the stream.
Drift ("silent model downgrade"): from the middle of the stream on, the strongest model's endpoint quietly serves the weakest model's answers at the same price,
a real-world failure the router must detect and route around.
"""
from pathlib import Path
import glob
import numpy as np
import pandas as pd
from .data import DATA_DIR, encode_continuous

ROUTERBENCH = DATA_DIR / "routerbench" / "routerbench_0shot.pkl"
ROUTELLM = DATA_DIR / "routellm"
ROUTELLM_PRICE = {"gpt-4-1106-preview": 10.0 + 30.0, "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.6 + 0.6}

"""Returns (prompts, category, models, correct [n x m] 0/1, mean cost per model)"""
def load_routerbench(path=ROUTERBENCH):
    df = pd.read_pickle(path)
    models = [c[: -len("|total_cost")] for c in df.columns if c.endswith("|total_cost")]
    models = [m for m in models if m in df.columns]
    score = df[models].astype(float).fillna(0.0).to_numpy()
    correct = (score >= 0.5).astype(np.int64)                  # MT-Bench scores are in [0, 1], others are 0/1
    cost = df[[m + "|total_cost" for m in models]].astype(float).fillna(0.0).to_numpy().mean(0)
    prompts = df["prompt"].astype(str).to_numpy()
    return prompts, df["eval_name"].astype(str).to_numpy(), models, correct, cost

def load_routellm_mmlu(root=ROUTELLM):
    if not (root / "routellm").exists():
        import subprocess
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/lm-sys/RouteLLM", str(root)], check=True)
    parts = []
    for f in sorted(glob.glob(str(root / "routellm/evals/mmlu/responses/*.csv"))):
        d = pd.read_csv(f); d["cat"] = Path(f).stem; parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    models = list(ROUTELLM_PRICE)
    correct = df[models].astype(bool).to_numpy().astype(np.int64)
    cost = np.array([ROUTELLM_PRICE[m] for m in models])
    return df["prompt"].astype(str).to_numpy(), df["cat"].to_numpy(), models, correct, cost

def routing_stream(source="routerbench", lam=0.3, seed=0, calib_frac=0.1):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    prompts, cat, models, correct, cost = load_routerbench() if source == "routerbench" else load_routellm_mmlu()
    n = len(prompts)
    order = np.random.RandomState(seed).permutation(n)
    n_cal = int(calib_frac * n)
    cal, stream = order[:n_cal], order[n_cal:]
    tf = TfidfVectorizer(max_features=50000, sublinear_tf=True, stop_words="english").fit(prompts[cal])
    svd = TruncatedSVD(10, random_state=0).fit(tf.transform(prompts[cal]))
    Zs = svd.transform(tf.transform(prompts))
    idx_c, n_cont = encode_continuous(Zs, cal, "multires")
    cats = np.unique(cat)
    cat_id = np.searchsorted(cats, cat)
    idx = np.column_stack([idx_c, n_cont + cat_id]).astype(np.int32)
    price = lam * cost / cost.max()
    return dict(idx=idx[stream], correct=correct[stream], n_features=n_cont + len(cats), models=models, price=price, cost=cost, category=cat[stream], n_calib=n_cal)
