import os
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
DATA_DIR = "data"
RAW_PATH = os.path.join(DATA_DIR, "covtype.data.gz")
CACHE_PATH = os.path.join(DATA_DIR, "covtype_94.pt")

N_CONT = 10    
N_BINS = 5
N_ARMS = 7
N_FEATURES = 94

def load_covtype(path=RAW_PATH):
    """Returns raw X [581012, 54] and labels y [581012] in 0..6."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading Forest Cover Type to {path} ...")
        urllib.request.urlretrieve(URL, path)
    raw = torch.from_numpy(np.loadtxt(path, delimiter=",", dtype=np.float32))
    return raw[:, :54], raw[:, 54].long() - 1   # labels 1..7 -> 0..6


def recode_features(X):
    """10 continuous cols -> 5 equal-frequency one-hot bins each; 44 binary cols pass through.
    Returns a uint8 tensor [N, 94]."""
    qs = torch.tensor([0.2, 0.4, 0.6, 0.8])
    cols = []
    for j in range(N_CONT):
        edges = torch.quantile(X[:, j], qs)
        bins = torch.bucketize(X[:, j], edges)          
        cols.append(F.one_hot(bins, N_BINS).to(torch.uint8))
    cols.append(X[:, N_CONT:].to(torch.uint8))             # 4 wilderness + 40 soil
    return torch.cat(cols, dim=1)


def shuffle_dataset(X, y, seed=0):
    """Shuffle the data."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    return X[perm], y[perm]


def get_dataset(seed=0, cache_path=CACHE_PATH):
    """Returns (X float32 [N, 94], y long [N]). Processed result is cached after the first call."""
    if os.path.exists(cache_path):
        d = torch.load(cache_path)
        return d["X"].float(), d["y"]
    X, y = load_covtype()
    X = recode_features(X)
    X, y = shuffle_dataset(X, y, seed)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save({"X": X, "y": y}, cache_path)
    return X.float(), y


class Stream:
    """Looped datastream with a random start offset and optional cyclic class drift.

    drift_every=None -> stationary.
    drift_every=500_000 -> every 500k steps the label-to-arm mapping shifts by one
    (1->2, 2->3, ..., 7->1), as in the paper's non-stationary experiment.
    shifts=[0, 1, 2] (with drift_every) -> RECURRING drift: the rotation applied in period k is
    shifts[k % len(shifts)], so mappings 0, 1, 2, 0, 1, 2, ... keep coming back (tests memory).
    """

    def __init__(self, X, y, drift_every=None, n_arms=N_ARMS, seed=0, shifts=None):
        self.X, self.y = X, y
        self.N = len(y)
        self.n_arms = n_arms
        self.drift_every = drift_every
        self.shifts = list(shifts) if shifts else None
        g = torch.Generator().manual_seed(seed)
        self.start = int(torch.randint(0, self.N, (1,), generator=g))

    @property
    def dim(self):
        return self.X.shape[1]

    def _idx(self, t):
        return (self.start + t) % self.N

    def context(self, t):
        return self.X[self._idx(t)]

    def shift(self, t):
        """Label->arm rotation in force at step t."""
        if not self.drift_every:
            return 0
        k = t // self.drift_every
        return self.shifts[k % len(self.shifts)] if self.shifts else k

    def change_points(self, T):
        """Steps < T at which the label->arm mapping actually changes."""
        if not self.drift_every:
            return []
        return [t for t in range(self.drift_every, T, self.drift_every)
                if self.shift(t) % self.n_arms != self.shift(t - 1) % self.n_arms]

    def true_action(self, t):
        return (int(self.y[self._idx(t)]) + self.shift(t)) % self.n_arms

    def reward(self, t, arm):
        return 1.0 if arm == self.true_action(t) else 0.0


if __name__ == "__main__":
    X, y = get_dataset()
    print("X:", tuple(X.shape), "y:", tuple(y.shape))
    assert X.shape[1] == N_FEATURES, "expected 94 features"
    assert (X[:, : N_CONT * N_BINS].sum(1) == N_CONT).all(), "each continuous feature must be in exactly one bin"
    print("class counts:", torch.bincount(y, minlength=N_ARMS).tolist())

    s = Stream(X, y, drift_every=5, seed=1)
    base = int(y[s._idx(0)])
    print("true action over t=0..14 (drift every 5):", [s.true_action(t) for t in range(15)])
    assert s.true_action(0) == base and s.true_action(5) == (int(y[s._idx(5)]) + 1) % N_ARMS
    print("context shape:", tuple(s.context(0).shape), "| reward for correct arm:", s.reward(0, base))
    print("OK")