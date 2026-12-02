import math

import numpy as np

from analysis.make_figures import macro_name, mstd, paired, pm, spearman


def test_macro_names_are_latex_safe():
    assert macro_name("acc", "nb2", "stationary") == "accNbtwoStationary"
    assert macro_name("acc", "nb2_iwtrue", "drift") == "accNbtwoiwtrueDrift"
    assert macro_name("dAccLoo", "minus_weight_decay", "drift").isalpha()


def test_mean_std_and_pm_formatting():
    m, s, n = mstd([0.7, 0.8, float("nan")])
    assert n == 2 and math.isclose(m, 0.75) and math.isclose(s, np.std([0.7, 0.8], ddof=1))
    assert pm([0.76] * 10, 100) == "76.0 $\\pm$ 0.0"
    assert pm([0.5, 0.7], 100, expected=10).endswith("$^{(2)}$")
    assert pm([], 100) == "--"
    assert pm([0.01, 0.03], 100, signed=True).startswith("+2.0")


def test_paired_uses_common_seeds():
    assert paired({0: 1.0, 1: 2.0, 2: 3.0}, {1: 5.0, 2: 4.0, 3: 0.0}) == [3.0, 1.0]


def test_spearman():
    a = np.array([1.0, 2, 3, 4])
    assert spearman(a, a * 10) == 1.0 and spearman(a, -a) == -1.0
    assert math.isnan(spearman(a, np.ones(4)))


def test_macro_clash_raises(tmp_path):
    import pytest

    from analysis.make_figures import Out
    out = Out(tmp_path / "f", tmp_path / "t")
    out.macro("x", 1.0)
    out.macro("x", 1.0)  # same value twice is fine
    with pytest.raises(ValueError):
        out.macro("x", 2.0)
