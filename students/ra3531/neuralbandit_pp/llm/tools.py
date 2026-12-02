"""Tools for the Track 8 agent (llm/): frozen classical models, retrieval for the LLM, and the LLM's answers.

Data split for the tool experiments (rows of the shuffled data set, shuffled once more with RandomState(0)):
knowledge base/tool training rows: the first 30,000 (the LLM's retrieved examples come from here)
stream ("pool"): the next 200,000 (the agent's rounds; tools never saw them)
extra rows for the strong tool: the next 100,000 (so the expert tool is clearly better) """

import numpy as np
import pandas as pd
from ..data import K

V2_ORDER = [5, 4, 6, 7, 2, 3, 1]        # the renamed LLM tool lists the classes in this (alphabetical) order

def tool_split(n_rows, seed=0):
    perm = np.random.RandomState(seed).permutation(n_rows)
    return perm[:30000], perm[30000:230000], perm[230000:330000]

def binary_matrix(idx, n_features):
    X = np.zeros((len(idx), n_features), np.float32)
    for r in range(idx.shape[1]):
        X[np.arange(len(idx)), idx[:, r]] = 1.0
    return X

"""k-nearest-neighbour vote, similarity = number of shared active binary features"""
def knn_predict(X_train, y_train, X_query, k, chunk=4000):
    out = np.zeros(len(X_query), np.int64)
    for s in range(0, len(X_query), chunk):
        sim = X_query[s:s + chunk] @ X_train.T
        nn = np.argpartition(-sim, k, axis=1)[:, :k]
        votes = np.zeros((len(nn), K))
        for j in range(k):
            votes[np.arange(len(nn)), y_train[nn[:, j]]] += 1
        out[s:s + chunk] = votes.argmax(1)
    return out

"""Answers of the frozen tools on the stream rows: strong random forest on raw features (130k rows), kNN (k=5) and logistic regression on the binary features (30k rows)"""
def build_tool_bank(idx, labels, n_features, X_raw, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    pre, pool, extra = tool_split(len(labels), seed)
    Xb = binary_matrix(idx, n_features)
    strong = RandomForestClassifier(100, n_jobs=-1, random_state=0).fit(
        X_raw[np.concatenate([pre, extra])], labels[np.concatenate([pre, extra])])
    bank = {"pool": pool,
            "strong_rf": strong.predict(X_raw[pool]),
            "knn5": knn_predict(Xb[pre], labels[pre], Xb[pool], 5),
            "logreg": LogisticRegression(max_iter=300).fit(Xb[pre], labels[pre]).predict(Xb[pool])}
    return bank

# Retrieval for the LLM (RAG)
CONT = ["elevation_m", "aspect_deg", "slope_deg", "hdist_water_m", "vdist_water_m", "hdist_road_m",
        "hillshade_9am", "hillshade_noon", "hillshade_3pm", "hdist_fire_m"]

"""Rows as a readable table for the LLM prompts"""
def readable_frame(X_raw, rows):
    d = pd.DataFrame(X_raw[rows][:, :10].astype(int), columns=CONT)
    d["wilderness"] = X_raw[rows][:, 10:14].argmax(1) + 1
    d["soil_type"] = X_raw[rows][:, 14:54].argmax(1) + 1
    return d

"""RAG2 retrieval: nearest knowledge-base rows by standardised raw measurements (elevation and the long distances weighted more),
plus a penalty if wilderness area or soil type differ (RAG v1 used overlap of the coarse binary features, this is what lifted the LLM from 80.8% to 86.8%.)"""
def retrieve_neighbours(kb, stream, n=10, chunk=2000):
    mu, sd = kb[CONT].mean(), kb[CONT].std()
    w = np.array([4, 1, 1, 1, 1, 2, 1, 1, 1, 2.])

    def feat(df):
        Z = ((df[CONT] - mu) / sd).values * w
        return np.hstack([Z, np.eye(4)[df.wilderness.values - 1] * 3,
                          np.eye(40)[df.soil_type.values - 1] * 3]).astype(np.float32)
    Kf, Q = feat(kb), feat(stream)
    kn = (Kf ** 2).sum(1)
    nb = np.zeros((len(stream), n), np.int64)
    for a in range(0, len(stream), chunk):
        D2 = kn[None, :] - 2 * Q[a:a + chunk] @ Kf.T
        nb[a:a + chunk] = np.argsort(D2, 1)[:, :n]
    return nb

"""LLM answers (0..6, or -1 if missing) from the CSV written by llm_tool/llm_tool.py, in the numbering the tool itself used
(the renamed '*_v2' versions are not translated, the agent has to cope with that)"""
def load_llm_answers(path, version, n_rows):
    d = pd.read_csv(path)
    out = np.full(n_rows, -1, np.int64)
    g = d[d.version == version]
    out[g.row_id.values] = g.answer_number.values - 1
    return out

"""Accuracy of an LLM version, renamed versions are translated back with V2_ORDER"""
def llm_accuracy(path, version, true_labels_1to7):
    d = pd.read_csv(path)
    g = d[d.version == version]
    a = g.answer_number.values
    cls = np.array([V2_ORDER[x - 1] if (version.endswith("_v2") and x > 0) else x for x in a])
    return float(np.mean(cls == true_labels_1to7[g.row_id.values]))
