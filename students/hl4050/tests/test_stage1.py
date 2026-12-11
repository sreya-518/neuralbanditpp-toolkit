import numpy as np
import pytest

from ncb.runner import RunSpec, run_one
from ncb.stage1_experiments import (
    ABLATIONS, H_SQUARED, LADDER, stage1_core, stage1_f7_f9,
    stage1_singles_c0, stage1_singles_c1, tc,
)
from test_core import tiny_dataset


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_f9_draw_and_full_information_update(seed):
    ds, _ = tiny_dataset()
    p = tc(select="ewa_sample", hidden=[1, 3, 7], lrs=[0.01, 0.1, 1.0], loss=[0, 1, 1], alpha=0.03)
    horizon = 300
    result = run_one(ds, RunSpec("weighted draw", "committee", p[1], horizon=horizon,
                                 log_every=1, seed=seed))
    counts = result["sel_counts"]
    assert np.array_equal(counts.sum(axis=1), np.ones(horizon))
    losses = np.diff(result["member_sq_loss"], axis=0, prepend=np.zeros((1, 3)))
    prev = np.full(3, 1 / 3)
    # Every expert receives its own predictive loss, regardless of the draw.
    # The logged selection must also explain the committee loss.
    rng = np.random.RandomState(30000 + seed)
    total = 0.0
    for t, loss in enumerate(losses):
        chosen = np.searchsorted(prev.cumsum(), rng.random_sample(), side="right")
        rng.random_sample()  # arm draw, deterministic rewards use no extra RNG
        assert np.argmax(counts[t]) == chosen
        total += loss[chosen]
        assert result["agg_sq_loss"][t] == pytest.approx(total)
        posterior = prev * np.exp(-p[1]["eta"] * loss)
        prev = (1 - p[1]["alpha"]) * posterior / posterior.sum() + p[1]["alpha"] / len(prev)
        assert result["weight_log"][t, 0] == pytest.approx(prev)


def test_no_share_can_recover_from_underflow():
    ds, _ = tiny_dataset()
    # Large eta drives probabilities below the smallest representable value.
    # Cumulative log losses remain finite and define the exact no-share weights.
    p = tc(hidden=[1, 5, 9], lrs=[0.01, 0.1, 1.0], loss=0, eta=9e5, alpha=0.0)
    res = run_one(ds, RunSpec("no share", "committee", p[1], horizon=1000, log_every=1))
    logw = -p[1]["eta"] * res["member_sq_loss"]
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    assert (w == 0.0).any()
    assert np.count_nonzero(np.diff(w.argmax(axis=1))) > 0
    np.testing.assert_allclose(res["weight_log"][:, 0], w, rtol=1e-8, atol=1e-12)


def test_stage1_streams_and_aliases():
    specs = [s for fn in (stage1_core, stage1_f7_f9, stage1_singles_c0, stage1_singles_c1)
             for s in fn(seeds=(0,))[1]]
    by_label = {s.label: s for s in specs}
    assert len(specs) == len(by_label)
    assert by_label["C1/" + H_SQUARED].params["loss"] == 0
    assert by_label["C1/TC"].params["select"] == "ewa"
    assert by_label["C1/" + LADDER[4]].params["loss"] == 0
    assert sum(s.label.startswith("C1/Single h=") for s in specs) == 15
    for stream in ("C0", "C1"):
        for label in [*LADDER[1:], *ABLATIONS]:
            assert by_label[f"{stream}/{label}"].drift_period == (500000 if stream == "C1" else 0)
