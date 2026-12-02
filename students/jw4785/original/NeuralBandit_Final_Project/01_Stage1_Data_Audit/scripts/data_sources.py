import importlib
import json
import pickle
from pathlib import Path

import pandas as pd


ALLOWED = {
    ('numpy', 'dtype'), ('numpy', 'ndarray'),
    ('numpy.core.numeric', '_frombuffer'),
    ('numpy._core.numeric', '_frombuffer'),
    ('numpy.core.multiarray', '_reconstruct'),
    ('numpy._core.multiarray', '_reconstruct'),
    ('pandas.core.internals.managers', 'BlockManager'),
    ('pandas.core.frame', 'DataFrame'),
    ('pandas._libs.internals', '_unpickle_block'),
    ('pandas.core.indexes.base', '_new_Index'),
    ('pandas.core.indexes.base', 'Index'),
    ('pandas.core.indexes.range', 'RangeIndex'),
    ('builtins', 'slice'),
}


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f'Unexpected pickle global: {module}.{name}')
        return getattr(importlib.import_module(module), name)


