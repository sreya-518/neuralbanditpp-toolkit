"""Forest Cover Type data and the paper's 94-feature binary encoding (Section 5).

581,012 rows, 7 classes (the 7 actions). Each of the 10 continuous columns is recoded into 5
equal-frequency bins (one-hot), and the 44 binary columns are kept: 10 x 5 + 44 = 94 features.
"""
import gzip
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

UCI_URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"


def load_raw():
    """Raw features (581012 x 54, float32) and labels 1-7.

    Tries scikit-learn first; if its download mirror is blocked (it sometimes is on Colab), uses a
    copy of covertype.zip in the Colab session or at the top of Google Drive, else the UCI site.
    """
    try:
        from sklearn.datasets import fetch_covtype
        dataset = fetch_covtype()
        data, target = dataset.data, dataset.target
    except Exception as error:
        print("scikit-learn download failed:", error)
        raw = None
        for path in [Path("/content/covertype.zip"), Path("/content/drive/MyDrive/covertype.zip")]:
            if path.exists():
                print("Using", path)
                raw = path.read_bytes()
                break
        if raw is None:
            print("Downloading from the UCI repository...")
            raw = urllib.request.urlopen(UCI_URL).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            table = np.loadtxt(io.BytesIO(gzip.decompress(z.read("covtype.data.gz"))), delimiter=",")
        data, target = table[:, :-1], table[:, -1]
    return data.astype(np.float32), target.astype(np.int64)


def encode(X_raw):
    """94 binary features: 5 equal-frequency bins for each continuous column + the 44 binary columns."""
    X_numeric, X_binary = X_raw[:, :10], X_raw[:, 10:]
    quantile_edges = np.quantile(X_numeric, q=[0.2, 0.4, 0.6, 0.8], axis=0)   # 4 edges -> 5 bins
    identity = np.eye(5, dtype=np.float32)
    encoded = [identity[np.searchsorted(quantile_edges[:, j], X_numeric[:, j], side="right")]
               for j in range(X_numeric.shape[1])]
    X_numeric_encoded = np.concatenate(encoded, axis=1)
    X = np.concatenate([X_numeric_encoded, X_binary], axis=1).astype(np.float32)

    # Each continuous column activates exactly one of its five bins.
    assert X.shape[1] == 94
    assert np.all(X_numeric_encoded.reshape(-1, 10, 5).sum(axis=2) == 1)
    return X


def load_covertype():
    """Encoded contexts X (581012 x 94, binary float32) and actions y (0-6)."""
    X_raw, y_raw = load_raw()
    X = encode(X_raw)
    y = y_raw - 1
    print(f"CoverType: {X.shape[0]:,} rows, {X.shape[1]} binary features, {len(np.unique(y))} actions")
    return X, y
