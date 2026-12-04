
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ["math", "coding", "general"]

RESPONSE_DIR = Path("data/responses_final")

REQUIRED_COLUMNS = [
    "id",
    "domain",
    "model",
    "response",
    "generated_tokens",
    "latency_seconds",
    "hit_token_limit",
    "prompt_version"
]


def main():

    prompts = pd.read_parquet(
        "data/prompts.parquet"
    )

    assert prompts["id"].is_unique, (
        "Duplicate dataset prompt IDs"
    )

    prompt_domains = prompts.set_index(
        "id"
    )["domain"]

    model_ids = {}
    model_frames = {}

    for model in MODELS:

        path = RESPONSE_DIR / (
            f"responses_{model}.jsonl"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_json(path, lines=True)

        print("\n" + "=" * 50)
        print("Model:", model)
        print("=" * 50)

        missing = set(REQUIRED_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        assert len(df) > 0, "Empty response file"

        assert df["id"].is_unique, (
            "Duplicate response IDs"
        )

        assert df["model"].eq(model).all(), (
            "Incorrect model labels"
        )

        assert df["id"].isin(prompts["id"]).all(), (
            "Unknown prompt IDs"
        )

        expected_domains = df["id"].map(
            prompt_domains
        )

        assert df["domain"].eq(expected_domains).all(), (
            "Domain mismatch"
        )

        assert df["response"].map(
            lambda x: isinstance(x, str)
        ).all(), "Invalid response values"

        for column in [
            "generated_tokens",
            "latency_seconds"
        ]:
            values = pd.to_numeric(
                df[column], errors="raise"
            )

            assert np.isfinite(values).all()
            assert (values >= 0).all()

        assert df["hit_token_limit"].isin(
            [True, False]
        ).all(), "Invalid token limit flags"

        assert df["prompt_version"].eq("v3").all(), (
            "Unexpected prompt version"
        )

        model_ids[model] = set(df["id"])
        model_frames[model] = df

        print("Total responses:", len(df))
        print("Unique prompts:", df["id"].nunique())

        print("\nDomain distribution:")
        print(df["domain"].value_counts())

        print("\nAverage latency by domain:")
        print(
            df.groupby("domain")[
                "latency_seconds"
            ].mean().round(3)
        )

        print("\nAverage generated tokens:")
        print(
            df.groupby("domain")[
                "generated_tokens"
            ].mean().round(2)
        )

        print("\nToken limit rate:")
        print(
            df.groupby("domain")[
                "hit_token_limit"
            ].mean().round(4)
        )

        print("\nEmpty responses:",
              df["response"].str.strip().eq("").sum())

        print("\nPrompt versions:")
        print(df["prompt_version"].value_counts())

    common_ids = set.intersection(
        *model_ids.values()
    )

    all_ids = set.union(
        *model_ids.values()
    )

    print("\n" + "=" * 50)
    print("FINAL VALIDATION")
    print("=" * 50)

    print("Shared prompts:", len(common_ids))
    print("Total distinct prompts:", len(all_ids))

    print(
        "All models used identical prompts:",
        common_ids == all_ids
    )

    for model in MODELS:
        print(
            f"{model} responses outside shared set:",
            len(model_ids[model] - common_ids)
        )

    if not common_ids:
        raise ValueError("No shared prompts")

    shared_prompts = prompts[
        prompts["id"].isin(common_ids)
    ]

    print("\nShared prompt domain distribution:")
    print(shared_prompts["domain"].value_counts())

    print("\nTotal usable responses:",
          len(common_ids) * len(MODELS))

    print("\nResponse validation passed.")


if __name__ == "__main__":
    main()
