import argparse

import numpy as np
import pandas as pd


MODELS = ["math", "coding", "general"]

# Price per 1M output tokens; must match MODEL_POOL in LLM/baseline_router.py
PRICES = np.array([0.02, 0.02, 0.03])


def build_outcomes(graded, prompt_ids):

    def table(column):
        out = graded.pivot(
            index="id", columns="model", values=column
        ).reindex(index=prompt_ids, columns=MODELS)

        if out.isna().any().any():
            missing = out.index[out.isna().any(axis=1)].tolist()
            raise ValueError(
                f"{len(missing)} prompts are missing '{column}' "
                f"for some model, e.g. {missing[:3]}"
            )

        return out.to_numpy(dtype=float)

    Q = table("reward")

    if not np.isin(Q, [0, 1]).all():
        raise ValueError("Rewards must be 0 or 1")

    C = table("generated_tokens") * PRICES / 1e6

    return Q, C


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--graded", default="data/graded_responses.parquet")
    parser.add_argument("--prompts", default="data/prompts.parquet")
    parser.add_argument("--out", default="data/outcomes.npz")
    args = parser.parse_args()

    graded = pd.read_parquet(args.graded)
    prompt_ids = pd.read_parquet(args.prompts)["id"].tolist()

    # Keep only prompts answered by all three models (allows a subset run)
    n_models = graded.groupby("id")["model"].nunique()
    done = set(n_models[n_models == len(MODELS)].index)
    prompt_ids = [i for i in prompt_ids if i in done]
    print(f"Prompts answered by all {len(MODELS)} models: {len(prompt_ids)}")

    Q, C = build_outcomes(graded, prompt_ids)

    np.savez(
        args.out,
        ids=np.asarray(prompt_ids, dtype=str),
        Q=Q,
        C=C
    )

    print("Accuracy per model:", dict(zip(MODELS, Q.mean(axis=0).round(3))))
    print("Oracle accuracy:", Q.max(axis=1).mean().round(3))
    print(f"Saved {len(prompt_ids)} rows -> {args.out}")


if __name__ == "__main__":
    main()
