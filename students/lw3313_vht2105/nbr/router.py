"""Cost-aware LLM routing as a contextual bandit, built on RouterBench (Hu et al., 2024).

Each round a prompt arrives, the router picks ONE LLM and only sees that LLM's outcome.
RouterBench stores every model's score and cost for every prompt, so the full reward
table is known offline and regret against the per-prompt oracle is exact.

Reward (in [0, 1] so sigmoid networks can fit it):
    r = (score - lam * c_norm + lam) / (1 + lam),   c_norm = min(cost / c_ref, 1)
which is an affine map of score - lam * c_norm, so it ranks models identically.
"""
import os

import numpy as np

ROUTERBENCH_MODELS = [
    "WizardLM/WizardLM-13B-V1.2", "claude-instant-v1", "claude-v1", "claude-v2",
    "gpt-3.5-turbo-1106", "gpt-4-1106-preview", "meta/code-llama-instruct-34b-chat",
    "meta/llama-2-70b-chat", "mistralai/mistral-7b-chat", "mistralai/mixtral-8x7b-chat",
    "zero-one-ai/Yi-34B-Chat",
]


def load_routerbench(path=None):
    """Return prompts (list[str]), task (array[str]), models, scores (n,K), costs (n,K)."""
    import pandas as pd
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "data", "routerbench_0shot.pkl")
    df = pd.read_pickle(path)
    models = []
    for m in ROUTERBENCH_MODELS:
        if m in df.columns and (m + "|total_cost") in df.columns:
            models.append(m)
    scores = df[models].to_numpy(dtype=np.float64)
    costs = df[[m + "|total_cost" for m in models]].to_numpy(dtype=np.float64)
    keep = np.isfinite(scores).all(1) & np.isfinite(costs).all(1)
    prompts = []
    for p in df["prompt"].to_numpy()[keep]:
        # some prompts are stored as lists of turns
        if isinstance(p, (list, tuple, np.ndarray)):
            p = " ".join(str(x) for x in p)
        prompts.append(str(p))
    task = df["eval_name"].astype(str).to_numpy()[keep]
    return prompts, task, models, np.clip(scores[keep], 0, 1), costs[keep]


def synthetic(n=8000, K=11, n_tasks=8, dim=64, seed=0):
    """Stand-in with RouterBench's structure: tasks with model-specific accuracy and
    a cost ladder spanning ~2 orders of magnitude. Only for smoke tests."""
    rng = np.random.default_rng(seed)
    task = rng.integers(0, n_tasks, n)
    centers = rng.normal(size=(n_tasks, dim))
    emb = centers[task] + 0.8 * rng.normal(size=(n, dim))
    skill = rng.uniform(0.2, 0.9, size=(n_tasks, K))
    skill[:, -1] = np.clip(skill.max(1) + 0.05, 0, 0.95)  # an expensive "GPT-4"
    difficulty = rng.normal(size=n)
    logits = np.log(skill[task] / (1 - skill[task])) - difficulty[:, None]
    scores = (rng.random((n, K)) < 1 / (1 + np.exp(-logits))).astype(np.float64)
    price = np.geomspace(1e-5, 2e-3, K)
    costs = price[None, :] * rng.uniform(200, 800, size=(n, 1))
    models = ["model_%d" % k for k in range(K)]
    return emb, task.astype(str), models, scores, costs


def task_group_name(eval_name):
    """Map a RouterBench eval_name to its benchmark (all 'mmlu-<subject>' -> 'MMLU')."""
    e = str(eval_name).lower()
    if e.startswith("mmlu"):
        return "MMLU"
    if e.startswith("mtbench") or e.startswith("mt-bench") or e.startswith("mt_bench"):
        return "MT-Bench"
    if "gsm" in e or "grade-school-math" in e or "grade_school_math" in e:
        return "GSM8K"
    if e.startswith("arc"):
        return "ARC-Challenge"
    if e.startswith("hellaswag"):
        return "HellaSwag"
    if e.startswith("winogrande"):
        return "Winogrande"
    if e.startswith("mbpp"):
        return "MBPP"
    return str(eval_name)


def task_groups(task):
    """Return (sorted group names, int group index per prompt)."""
    g = np.array([task_group_name(t) for t in task])
    names = sorted(set(g.tolist()))
    lookup = {n: i for i, n in enumerate(names)}
    return names, np.array([lookup[x] for x in g], dtype=np.int64)


def encode_prompts(prompts, method="minilm", dim=64, seed=0, cache=None):
    """Frozen prompt encoder -> (n, dim) float array.

    'minilm' : sentence-transformers/all-MiniLM-L6-v2 (384-d) then PCA to `dim`
    'tfidf'  : TF-IDF + truncated SVD (no download needed; used as a fallback)
    """
    if cache is not None and os.path.exists(cache):
        return np.load(cache)
    if method == "minilm":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        E = model.encode(prompts, batch_size=128, show_progress_bar=True,
                         normalize_embeddings=True)
        from sklearn.decomposition import PCA
        E = PCA(n_components=dim, random_state=seed).fit_transform(E)
    else:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer(max_features=50000, sublinear_tf=True).fit_transform(prompts)
        E = TruncatedSVD(n_components=dim, random_state=seed).fit_transform(X)
    if cache is not None:
        np.save(cache, E)
    return E


def to_sparse_inputs(E):
    """Standardise embeddings, append a bias input, return the (idx, val, D) format."""
    Z = (E - E.mean(0)) / (E.std(0) + 1e-8)
    Z = Z / np.sqrt(Z.shape[1])  # keep pre-activations O(1) for U(-0.5,0.5) init
    Z = np.hstack([Z, np.ones((Z.shape[0], 1))])
    n, D = Z.shape
    idx = np.tile(np.arange(D, dtype=np.int32), (n, 1))
    return idx, Z.astype(np.float64), D


def reward_from(scores, costs, lam, c_ref):
    c = np.minimum(costs / c_ref, 1.0)
    return ((scores - lam * c + lam) / (1.0 + lam)).astype(np.float32)


def build_scenario(scores, costs, lam, T, scenario="stationary"):
    """Reward / score / cost tables per segment for a drift scenario.

    Returns dict(R, S, C, seg, active_from, info) where R, S, C have shape (n_seg, n, K).

    stationary : prices and quality fixed
    price_drop : at T/2 the most expensive model's price falls 10x
    degrade    : at T/2 the best-quality model silently starts returning the answers of
                 the worst model (e.g. a bad deployment or an over-quantised rollout)
    launch     : the best-quality model only becomes available at T/3
    """
    K = scores.shape[1]
    c_ref = float(np.quantile(costs, 0.99))
    seg = np.zeros(T, dtype=np.int64)
    active_from = np.zeros(K, dtype=np.int64)
    quality = scores.mean(0)
    best_q = int(np.argmax(quality))
    worst_q = int(np.argmin(quality))
    priciest = int(np.argmax(costs.mean(0)))
    S_list = [scores]
    C_list = [costs]
    info = ""
    if scenario == "stationary":
        pass
    elif scenario == "price_drop":
        c2 = costs.copy()
        c2[:, priciest] = c2[:, priciest] / 10.0
        S_list.append(scores)
        C_list.append(c2)
        seg[T // 2:] = 1
        info = "price of model %d / 10 at t=%d" % (priciest, T // 2)
    elif scenario == "degrade":
        s2 = scores.copy()
        s2[:, best_q] = scores[:, worst_q]
        S_list.append(s2)
        C_list.append(costs)
        seg[T // 2:] = 1
        info = "model %d returns model %d's answers from t=%d" % (best_q, worst_q, T // 2)
    elif scenario == "launch":
        active_from[best_q] = T // 3
        info = "model %d launched at t=%d" % (best_q, T // 3)
    else:
        raise ValueError(scenario)
    S = np.stack(S_list).astype(np.float32)
    C = np.stack(C_list).astype(np.float32)
    R = np.zeros(S.shape, dtype=np.float32)
    for i in range(S.shape[0]):
        R[i] = reward_from(S[i], C[i], lam, c_ref)
    return dict(R=R, S=S, C=C, seg=seg, active_from=active_from, info=info, c_ref=c_ref)


def oracle_and_fixed(R, rows, seg, active_from):
    """Per-step oracle reward and the reward of every fixed-model policy."""
    T = rows.shape[0]
    K = R.shape[2]
    Rt = R[seg, rows, :].astype(np.float64)  # (T, K)
    avail = np.arange(T)[:, None] >= active_from[None, :]
    Rt_masked = np.where(avail, Rt, -np.inf)
    oracle = Rt_masked.max(1)
    fixed = np.where(avail, Rt, np.nan)
    return oracle, fixed
