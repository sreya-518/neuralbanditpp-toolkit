from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import KBinsDiscretizer


def main():

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading Forest Cover Type dataset...")

    dataset = fetch_covtype()

    X = dataset.data
    y = dataset.target

    print("Original feature shape:", X.shape)
    print("Original label shape:", y.shape)

    # Separate continuous and binary features.
    continuous = X[:, :10]
    binary = X[:, 10:]

    print("Continuous features:", continuous.shape[1])
    print("Binary features:", binary.shape[1])

    # Convert each continuous feature into five bins.
    print("Discretizing continuous features...")

    discretizer = KBinsDiscretizer(
        n_bins=5,
        encode="onehot-dense",
        strategy="quantile",
        subsample=None
    )

    continuous_encoded = discretizer.fit_transform(
        continuous
    )

    # Combine the encoded and original binary features.
    X_processed = np.hstack([
        continuous_encoded,
        binary
    ]).astype(np.float32)

    # Convert class labels from 1-7 to 0-6.
    y_processed = (y - 1).astype(np.int64)

    # Validate the processed dataset.
    assert X_processed.shape[1] == 94
    assert np.isin(X_processed, [0, 1]).all()
    assert np.array_equal(
        np.unique(y_processed),
        np.arange(7)
    )

    # Shuffle the dataset reproducibly.
    rng = np.random.default_rng(42)

    order = rng.permutation(len(y_processed))

    X_processed = X_processed[order]
    y_processed = y_processed[order]

    # Save the processed dataset.
    output_path = output_dir / "covertype.npz"

    np.savez_compressed(
        output_path,
        X=X_processed,
        y=y_processed
    )

    print("\nDataset preparation complete.")
    print("Processed features:", X_processed.shape)
    print("Processed labels:", y_processed.shape)
    print("Classes:", np.unique(y_processed))

    print("\nClass distribution:")

    for label, count in enumerate(
        np.bincount(y_processed)
    ):
        print(f"Arm {label}: {count} samples")

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()