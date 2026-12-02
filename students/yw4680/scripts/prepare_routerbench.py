"""Turn RouterBench (0-shot) into arrays: quality, cost, task family, prompt
embeddings.  Output: data/routerbench_processed.npz

    python scripts/prepare_routerbench.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nbpp.llm.embed import embed_prompts, tfidf_lsa  # noqa: E402

META = ("sample_id", "prompt", "eval_name", "oracle_model_to_route_to")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    df = pd.read_pickle(os.path.join(args.data, "routerbench_0shot.pkl"))
    models = [c for c in df.columns if "|" not in c and c not in META]
    Q = df[models].to_numpy(np.float32)
    C = df[[m + "|total_cost" for m in models]].to_numpy(np.float64)
    family = df["eval_name"].str.replace(r"^mmlu-.*", "mmlu", regex=True).to_numpy()
    prompts = df["prompt"].astype(str).tolist()
    print(f"{len(df)} prompts, {len(models)} models, {len(set(family))} task families")
    emb = embed_prompts(prompts)
    lsa = tfidf_lsa(prompts, dim=64)
    np.savez_compressed(os.path.join(args.data, "routerbench_processed.npz"),
                        Q=Q, C=C, family=family, eval_name=df["eval_name"].to_numpy(),
                        models=np.array(models), emb=emb, lsa=lsa,
                        prompt_len=np.array([len(p) for p in prompts]))
    print("saved", emb.shape, lsa.shape)


if __name__ == "__main__":
    main()
