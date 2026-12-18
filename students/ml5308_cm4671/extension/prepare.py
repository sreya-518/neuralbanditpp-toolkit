"""Encode UCI Covertype as sorted indices of active binary features."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--shuffle-seed", type=int, default=20261126)
parser.add_argument("--rows", type=int, default=581012, help="Keep this many rows after shuffling")
args = parser.parse_args()
if not 1 <= args.rows <= 581012:
    parser.error("--rows must be between 1 and 581012")
expected = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"
if hashlib.sha256(args.archive.read_bytes()).hexdigest() != expected:
    parser.error("unexpected UCI covtype.data.gz SHA-256")
data = np.loadtxt(args.archive, delimiter=",", dtype=np.int32)
assert data.shape == (581012, 55)
encoded = np.zeros((len(data), 14), dtype=np.uint8)
for feature in range(10):
    edges = np.quantile(data[:, feature], [.2, .4, .6, .8])
    encoded[:, feature] = 5 * feature + np.searchsorted(
        edges, data[:, feature], side="right"
    )
for column, (first, stop) in enumerate(((10, 14), (14, 54)), start=10):
    group = data[:, first:stop]
    assert np.all(np.isin(group, [0, 1])) and np.all(group.sum(axis=1) == 1)
    encoded[:, column] = 50 + first - 10 + group.argmax(axis=1)
assert np.all((data[:, -1] >= 1) & (data[:, -1] <= 7))
encoded[:, 12] = data[:, -1] - 1
order = np.random.default_rng(args.shuffle_seed).permutation(len(encoded))[:args.rows]
encoded[order].tofile(args.output)
