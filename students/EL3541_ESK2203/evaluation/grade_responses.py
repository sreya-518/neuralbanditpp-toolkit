import argparse
from pathlib import Path

import pandas as pd

from evaluation.reward import compute_reward


MODELS = ["math", "coding", "general"]


def load_responses(response_dir):

    frames = []

    for model in MODELS:

        path = Path(response_dir) / (
            f"responses_{model}.jsonl"
        )

        df = pd.read_json(path, lines=True)

        print(f"Loaded {len(df)} responses from {model}")

        if not df["model"].eq(model).all():
            raise ValueError(
                f"Incorrect model labels in {path}"
            )

        frames.append(df)

    responses = pd.concat(
        frames, ignore_index=True
    )

    if responses.duplicated(["id", "model"]).any():
        raise ValueError("Duplicate model responses")

    # Keep only prompts answered by all three models
    counts = responses.groupby("id")["model"].nunique()

    shared_ids = counts[
        counts == len(MODELS)
    ].index

    responses = responses[
        responses["id"].isin(shared_ids)
    ].copy()

    if responses.empty:
        raise ValueError("No shared prompts")

    print("Shared prompts:", len(shared_ids))

    return responses


def grade_responses(responses, prompts):

    df = responses.merge(
        prompts[["id", "domain", "prompt", "reference"]],
        on=["id", "domain"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    if not df["_merge"].eq("both").all():
        raise ValueError(
            "Some responses have no matching prompt"
        )

    df = df.drop(columns="_merge")

    rewards = []

    total = len(df)

    for i, row in enumerate(
        df.itertuples(index=False),
        start=1
    ):

        reward = compute_reward(
            row.domain,
            row.response,
            row.reference,
            row.prompt
        )

        rewards.append(reward)

        if i % 50 == 0 or i == total:

            print(
                f"Graded {i}/{total} responses",
                flush=True
            )

    df["reward"] = rewards

    if not df["reward"].isin([0, 1]).all():
        raise ValueError("Invalid or missing rewards")

    return df


def summarize(df):

    print("\nAccuracy by model:")
    print(
        df.groupby("model")["reward"]
        .mean().round(4)
    )

    print("\nAccuracy by model and domain:")
    print(
        df.groupby(["model", "domain"])["reward"]
        .mean()
        .unstack()
        .round(4)
    )

    print("\nNumber of graded responses:")
    print(df["reward"].count())

    print("\nCorrect responses:")
    print(df["reward"].sum())

    print("\nIncorrect responses:")
    print((df["reward"] == 0).sum())

    print("\nAccuracy by token limit status:")
    print(
        df.groupby(
            ["model", "hit_token_limit"]
        )["reward"].mean().round(4)
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--response-dir",
        default="data/responses_final"
    )

    parser.add_argument(
        "--domains",
        nargs="+",
        choices=["math", "coding", "qa"],
        default=["math", "qa"]
    )

    parser.add_argument(
        "--out",
        default="data/graded_math_qa.parquet"
    )

    args = parser.parse_args()

    prompts = pd.read_parquet(
        "data/prompts.parquet"
    )

    responses = load_responses(
        args.response_dir
    )

    responses = responses[
        responses["domain"].isin(args.domains)
    ].copy()

    print("\nDomains:", args.domains)
    print("Responses to grade:", len(responses))

    graded = grade_responses(
        responses,
        prompts
    )

    summarize(graded)

    output = Path(args.out)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    graded.to_parquet(
        output,
        index=False
    )

    print(f"\nSaved graded responses to {output}")


if __name__ == "__main__":
    main()
