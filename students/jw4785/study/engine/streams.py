"""Write the binary streams read by bandit.cpp (format documented in that file)."""
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "original" / "NeuralBandit_Final_Project"


def write_stream(path, rows, rewards, aux=None, n_features=None):
    """rows: list of (index array, value array); rewards: [N, T, K]; aux: [N, T, A, K] or None."""
    rewards = np.asarray(rewards, dtype="<f4")
    n, t, k = rewards.shape
    aux = np.zeros((n, t, 0, k), "<f4") if aux is None else np.asarray(aux, dtype="<f4")
    if aux.shape[:2] != (n, t) or aux.shape[3] != k or len(rows) != n:
        raise ValueError("Misaligned stream arrays")
    if rewards.min() < 0 or rewards.max() > 1:
        raise ValueError("Rewards must lie in [0, 1]")
    with open(path, "wb") as file:
        file.write(struct.pack("<5i", k, n_features, t, aux.shape[2], n))
        for (index, value), reward, extra in zip(rows, rewards, aux):
            index = np.asarray(index, dtype="<u2")
            value = np.asarray(value, dtype="<f4")
            pairs = np.empty(len(index), dtype=[("i", "<u2"), ("v", "<f4")])
            pairs["i"], pairs["v"] = index, value
            file.write(struct.pack("<H", len(index)))
            file.write(pairs.tobytes())
            file.write(reward.tobytes())
            file.write(extra.tobytes())


def forest_stream(path):
    """The shuffled Covertype training partition with 94 binary inputs and 7 actions."""
    archive = STAGE / "02_Stage2_Baselines" / "data" / "forest_prepared.npz"
    with np.load(archive, allow_pickle=False) as data:
        x, y = data["X_train"], data["y_train"]
    if x.shape[1] != 94 or not np.all((x == 0) | (x == 1)) or y.min() < 0 or y.max() > 6:
        raise ValueError("Unexpected Forest archive")
    rows = [(np.flatnonzero(r), np.ones(int(r.sum()), "f4")) for r in x]
    write_stream(path, rows, np.eye(7, dtype="f4")[y][:, None, :], n_features=94)
    return len(y)
