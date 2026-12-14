import numpy as np
import pytest

from src.envs.covertype import CovertypeData, load_covertype


@pytest.fixture(scope="session")
def covertype_data() -> CovertypeData:
    return load_covertype()


@pytest.fixture
def tiny() -> CovertypeData:
    n = 10
    active = np.stack([(np.arange(12) * 7 + i) % 94 for i in range(n)]).astype(np.int32)
    X = np.zeros((n, 94), dtype=np.uint8)
    np.put_along_axis(X, active.astype(np.int64), 1, axis=1)
    assert (X.sum(1) == 12).all()
    return CovertypeData(X=X, active=active, y=(np.arange(n) % 7).astype(np.int8))
