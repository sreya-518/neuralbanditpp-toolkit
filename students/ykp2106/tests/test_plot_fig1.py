"""Figure 1 reproduction: regret curve math and that the figure renders from synthetic results."""
import numpy as np

from experiments.plot_fig1 import SERIES, regret_band, plot_fig1


def test_regret_band_matches_definition_and_ci():
    r = np.array([[1, 0, 1, 1], [0, 0, 1, 1]], dtype=np.uint8)
    steps, mean, half = regret_band(r, n_points=4)
    assert steps.tolist() == [1, 2, 3, 4]
    per_seed = np.array([0.93 * steps - np.cumsum(row) for row in r])
    assert np.allclose(mean, per_seed.mean(0))
    assert (half >= 0).all() and half[0] > 0  # seeds differ at step 1


def test_regret_band_single_seed_has_zero_band():
    _, _, half = regret_band(np.ones((1, 10), np.uint8), n_points=5)
    assert (half == 0).all()


def test_plot_fig1_writes_png_and_pdf(tmp_path):
    rng = np.random.default_rng(0)
    curves = {(env, a): (rng.random((3, 3000)) < p).astype(np.uint8)
              for env in ("covertype", "covertype_drift")
              for a, p in zip(SERIES, (0.14, 0.57, 0.72, 0.73, 0.78, 0.73))}
    paths = plot_fig1(curves, drift_period=1000, out_base=tmp_path / "fig1")
    assert [p.suffix for p in paths] == [".png", ".pdf"]
    assert all(p.exists() and p.stat().st_size > 5_000 for p in paths)
