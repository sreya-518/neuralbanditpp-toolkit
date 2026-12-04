import pandas as pd

MODELS = ["math", "coding", "general"]


def build_reward_matrix(df):

    # Convert model responses into one row per question
    matrix = df.pivot(
        index=["id", "domain"],
        columns="model",
        values="reward"
    )

    # Ensure consistent action ordering
    matrix = matrix.reindex(columns=MODELS)

    # Check for missing or ungraded responses
    if matrix.isna().any().any():
        raise ValueError(
            "Reward matrix contains missing rewards."
        )

    # Validate binary rewards
    if not matrix.isin([0, 1]).all().all():
        raise ValueError("Rewards must be 0 or 1.")

    matrix = matrix.astype(int)

    # Best achievable reward for each question
    matrix["oracle_reward"] = matrix[MODELS].max(axis=1)

    return matrix.reset_index()


def main():

    df = pd.read_parquet(
        "data/graded_responses.parquet"
    )

    matrix = build_reward_matrix(df)

    print("\nReward matrix:")
    print(matrix.to_string(index=False))

    print("\nModel accuracies:")
    print(matrix[MODELS].mean())

    print("\nOracle accuracy:")
    print(matrix["oracle_reward"].mean())

    best_fixed = matrix[MODELS].mean().max()
    oracle = matrix["oracle_reward"].mean()

    print("\nPotential routing improvement:")
    print(f"{(oracle - best_fixed) * 100:.2f} percentage points")

    matrix.to_parquet(
        "data/reward_matrix.parquet",
        index=False
    )

    print("\nSaved to data/reward_matrix.parquet")


if __name__ == "__main__":
    main()