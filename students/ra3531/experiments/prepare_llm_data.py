"""Builds the files the LLM tool needs (llm_tool/knowledge_base.csv and llm_tool/stream_rows.csv):
  * knowledge base = the 30,000 tool-training rows with their cover type (the LLM's retrieved examples)
  * stream rows    = the first 50,000 stream rows (no labels), with two sets of 10 retrieved neighbours:
      nb_bin*  - RAG v1: most shared coarse binary features (ties broken at random)
      nb_raw*  - RAG v2: nearest by standardised raw measurements (llm/tools.py: retrieve_neighbours)"""
import numpy as np
from common import ROOT
from neuralbandit_pp.data import load_stream
from neuralbandit_pp.llm.tools import tool_split, readable_frame, binary_matrix, retrieve_neighbours

if __name__ == "__main__":
    idx, y, D, X = load_stream("paper")
    kb_rows, pool, _ = tool_split(len(y))
    st_rows = pool[:50000]
    kb = readable_frame(X, kb_rows); kb.insert(0, "kb_id", np.arange(len(kb_rows))); kb["cover_type"] = y[kb_rows] + 1
    st = readable_frame(X, st_rows); st.insert(0, "row_id", np.arange(len(st_rows)))
    Xb = binary_matrix(idx, D); Kb = Xb[kb_rows]; rng = np.random.RandomState(1)
    nb_bin = np.zeros((len(st_rows), 10), np.int64)
    for a in range(0, len(st_rows), 2000):
        sim = Xb[st_rows[a:a + 2000]] @ Kb.T + rng.random((min(2000, len(st_rows) - a), len(kb_rows))) * 1e-3
        nb_bin[a:a + 2000] = np.argsort(-sim, 1)[:, :10]
    nb_raw = retrieve_neighbours(kb, st)
    for j in range(10):
        st[f"nb_bin{j}"] = nb_bin[:, j]
    for j in range(10):
        st[f"nb_raw{j}"] = nb_raw[:, j]
    out = ROOT / "llm_tool"
    kb.to_csv(out / "knowledge_base.csv", index=False); st.to_csv(out / "stream_rows.csv", index=False)
    yk = kb.cover_type.values; yt = y[st_rows] + 1
    for name, nb in (("binary overlap (RAG v1)", nb_bin), ("raw features (RAG v2)", nb_raw)):
        vote = np.array([np.bincount(yk[r], minlength=8).argmax() for r in nb])
        print(f"10-neighbour majority vote with {name}: {np.mean(vote == yt):.4f}")
