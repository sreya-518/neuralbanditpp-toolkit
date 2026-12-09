# Forest Cover Type preparation for the Stage 2 pilot

This preparation uses the complete official UCI Covertype dataset: 581,012 rows,
54 features, and seven cover classes. The file has ten continuous columns,
four wilderness-area indicators, forty soil indicators, and a final class
column. Each continuous feature becomes a five-column one-hot bin encoding;
the existing 44 binary columns are preserved. The result has exactly 94 binary
features. Original class labels 1 through 7 become action indices 0 through 6.

## Rebuild and load

From the package directory:

```bash
python scripts/prepare_forest.py
```

The script downloads the official 11,240,707-byte gzip file to a sibling
`cache` directory if missing and rejects it unless its SHA-256 is
`614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771`.
To choose locations explicitly:

```bash
python scripts/prepare_forest.py --cache /path/to/covtype.data.gz --output /path/to/forest_prepared.npz
```

It writes `data/forest_prepared.npz` and `data/forest_provenance.json` by
default. Only NumPy and Python's standard library are needed. Loading never
requires pickle:

```python
import numpy as np

with np.load("data/forest_prepared.npz", allow_pickle=False) as data:
    X_train = data["X_train"]       # uint8; cast a row when the learner needs floats
    y_train = data["y_train"]       # uint8; actions 0 through 6
    source_rows = data["row_index_train"]
```

The reusable `prepare_forest(cache_path, output_path)`,
`encode_contexts(raw_features, quantile_edges)`, and
`load_forest_prepared(path)` functions are available in
`scripts/prepare_forest.py`.

## Split and encoding rules

A `numpy.random.Generator(PCG64(42))` permutation assigns rows before fitting
the encoder. The first floor(60% × N) rows form training, the next
floor(20% × N) form validation, and the rest form test: 348,607 / 116,202 /
116,203 rows. Arrays preserve this permuted order. Their stored source-row
indices are zero-based, mutually disjoint, and exhaustive.

For each of the ten continuous columns, four cutpoints are the training-only
20th, 40th, 60th, and 80th percentiles, computed with NumPy's `linear`
quantile method. The stored `quantile_edges` array has shape (10, 4).
`searchsorted(..., side="right")` assigns equal-to-edge values to the right
bin. All five output positions remain present even if cutpoints repeat;
duplicate edges can leave empty bins. Discrete values and ties mean that
five exact equal-frequency bins are not guaranteed. Per-feature edges,
duplicate-edge counts, and training bin counts are recorded in provenance.
Validation and test features use the frozen training edges, including values
outside the training range. Source binaries remain unchanged.

The NPZ contains `X_train`, `y_train`, `X_validation`, `y_validation`,
`X_test`, `y_test`, `row_index_train`, `row_index_validation`,
`row_index_test`, and `quantile_edges`. Contexts and targets use `uint8`;
source-row indices use `int32`; edges use `float64`. Fixed archive timestamps
and member order make the archive reproducible in the same NumPy/zlib
environment; array hashes allow checking values across environments.

These are row-disjoint splits. Quantization can map distinct source rows to
identical contexts, and random splitting does not test geographical transfer.
Neither context uniqueness nor spatial independence is claimed. Label
range/schema checks are performed for all source rows; test accuracy,
rewards, class proportions, and other test outcome summaries are not computed.

## Relationship to the original experiment

Allesiardo, Féraud, and Bouneffouf (2014), Section 5, describe five
equal-frequency binary bins per continuous variable, yielding 94 contexts
and seven actions. They shuffle and repeatedly loop through the data,
average ten runs starting at random positions, and also study cyclic label
changes every 500,000 rounds. Their regret reference is an offline classifier
with 93% accuracy. This script matches the feature dimensionality and action
definition, but makes explicit conservative holdouts and training-only
encoder fitting that are not specified in that paper protocol.

The Stage 2 bounded pilot checks data and online learning mechanics. It is
not a completed reproduction of the paper's long streams, ten-run curves,
nonstationarity study, committee results, or reported accuracy. A pilot's
mistake count cannot be relabeled as the paper's reported regret, and its
held-out accuracy cannot be compared directly with a paper stream endpoint.

Only the chosen action's reward, `float(action == true_class)`, may enter
an online learner's update. All class labels belong to the environment or
evaluator. No full label, unchosen reward, or test feedback is supplied to
the learner during training. A training prefix can be used for a bounded
pilot without changing the full saved data or the held-out splits.

## Provenance and attribution

- Jock Blackard (1998), *Covertype*, UCI Machine Learning Repository,
  DOI: https://doi.org/10.24432/C50K5N.
- Official dataset page: https://archive.ics.uci.edu/dataset/31/covertype.
- Official file: https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz.
- UCI lists the dataset under CC BY 4.0:
  https://creativecommons.org/licenses/by/4.0/.
- Original paper: https://arxiv.org/html/1409.8191v1.

This project redistributes a bin-encoded and randomly partitioned derivative;
these transformations are the project's changes, not changes made by the
dataset creators. The original gzip remains in cache and need not be bundled.
