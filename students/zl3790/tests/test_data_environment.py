"""Deterministic data and environment tests; no network or real dataset needed.

File-based cases use pytest's temporary directory, never project data folders.
"""

from copy import deepcopy
import gzip
import json

import numpy as np
import pytest

from configs.stationary import CONFIG
from neuralbandit.data import covertype
from neuralbandit.environments.classification_stream import ClassificationStream


def make_table(rows=11):
    """Create valid raw records with easy-to-check numeric quantiles."""
    table = np.zeros((rows, 55), dtype=np.float64)
    table[:, :10] = np.arange(rows)[:, None] * 10 + np.arange(10)[None, :] * 1000
    table[np.arange(rows), 10 + np.arange(rows) % 4] = 1
    table[np.arange(rows), 14 + np.arange(rows) % 40] = 1
    table[:, 54] = 1 + np.arange(rows) % 7
    return table


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Data/environment tests must not access the network")
    monkeypatch.setattr(covertype, "urlopen", fail)


@pytest.fixture
def stream_config():
    config = deepcopy(CONFIG)
    config["experiment"]["rounds"] = 10
    config["environment"].update(shuffle=False, random_start=False)
    return config


def stream_arrays(rows=7):
    contexts = np.zeros((rows, 94), dtype=np.uint8)
    contexts[np.arange(rows), np.arange(rows) % 94] = 1
    labels = 1 + np.arange(rows) % 7
    return contexts, labels


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
def test_load_raw_preserves_rows_duplicates_and_original_labels(tmp_path, compressed):
    table = make_table()
    table = np.vstack([table, table[0]])
    path = tmp_path / ("raw.data.gz" if compressed else "raw.csv")
    opener = gzip.open if compressed else open
    with opener(path, "wt", encoding="utf-8") as handle:
        np.savetxt(handle, table, delimiter=",", fmt="%.18g")
    features, labels = covertype.load_raw(path, expected_rows=None)
    np.testing.assert_array_equal(features, table[:, :54])
    np.testing.assert_array_equal(labels, table[:, 54])
    assert labels.dtype == np.int64
    assert len(features) == 12


def test_load_raw_rejects_wrong_columns_and_row_count(tmp_path):
    path = tmp_path / "raw.csv"
    np.savetxt(path, make_table()[:, :-1], delimiter=",")
    with pytest.raises(ValueError, match="feature columns"):
        covertype.load_raw(path, expected_rows=None)
    np.savetxt(path, make_table(), delimiter=",")
    with pytest.raises(ValueError, match="expected"):
        covertype.load_raw(path)  # A small fixture must not masquerade as full data.


@pytest.mark.parametrize("invalid_label", [0, 8, 1.5, np.nan])
def test_load_raw_rejects_invalid_labels(tmp_path, invalid_label):
    table = make_table()
    table[0, 54] = invalid_label
    path = tmp_path / "raw.csv"
    np.savetxt(path, table, delimiter=",")
    with pytest.raises(ValueError, match="Labels"):
        covertype.load_raw(path, expected_rows=None)


@pytest.mark.parametrize("column,value", [
    (0, np.nan), (0, np.inf), (0, .5),
    (10, 2), (10, 0), (11, 1), (14, 0), (15, 1),
])
def test_invalid_features_are_rejected_without_mutation(column, value):
    features = make_table()[:, :54].copy()
    features[0, column] = value
    before = features.copy()
    with pytest.raises(ValueError):
        covertype.validate_features(features)
    np.testing.assert_array_equal(features, before)


def test_hand_calculated_quantiles_and_94_column_encoding():
    features = make_table()[:, :54]
    edges = covertype.fit_bin_edges(features)
    expected = np.array([20, 40, 60, 80])[None, :] + np.arange(10)[:, None] * 1000
    np.testing.assert_allclose(edges, expected)
    encoded = covertype.encode_features(features, edges)
    assert encoded.shape == (11, 94)
    assert encoded.dtype == np.uint8
    assert np.isin(encoded, [0, 1]).all()
    np.testing.assert_array_equal(encoded[:, :50].reshape(11, 10, 5).sum(axis=2), 1)
    np.testing.assert_array_equal(encoded[:, 50:], features[:, 10:])


def test_exact_boundaries_use_configured_side(monkeypatch):
    features = make_table(5)[:, :54]
    features[:, :10] = np.array([-5, 10, 20, 40, 50])[:, None]
    edges = np.tile([10, 20, 30, 40], (10, 1))
    monkeypatch.setitem(covertype.PREPROCESSING_CONFIG, "bin_boundary_side", "right")
    encoded = covertype.encode_features(features, edges)
    np.testing.assert_array_equal(encoded[:, :5].argmax(axis=1), [0, 1, 2, 4, 4])
    monkeypatch.setitem(covertype.PREPROCESSING_CONFIG, "bin_boundary_side", "left")
    encoded = covertype.encode_features(features, edges)
    np.testing.assert_array_equal(encoded[:, :5].argmax(axis=1), [0, 0, 1, 3, 4])


def test_duplicate_quantiles_keep_five_columns_and_one_active_bin(monkeypatch):
    features = make_table(4)[:, :54]
    features[:, :10] = 7
    edges = covertype.fit_bin_edges(features)
    np.testing.assert_array_equal(edges, np.full((10, 4), 7))
    monkeypatch.setitem(covertype.PREPROCESSING_CONFIG, "bin_boundary_side", "right")
    encoded = covertype.encode_features(features, edges)
    blocks = encoded[:, :50].reshape(4, 10, 5)
    np.testing.assert_array_equal(blocks.sum(axis=2), 1)
    np.testing.assert_array_equal(blocks.argmax(axis=2), 4)


def test_quantile_method_comes_from_config(monkeypatch):
    features = make_table(4)[:, :54]
    monkeypatch.setitem(covertype.PREPROCESSING_CONFIG, "quantile_method", "lower")
    expected = np.array([0, 10, 10, 20])[None, :] + np.arange(10)[:, None] * 1000
    np.testing.assert_array_equal(covertype.fit_bin_edges(features), expected)


def test_preparation_does_not_use_labels_and_saved_data_round_trips(tmp_path):
    table = make_table()
    first_path, second_path = tmp_path / "first.csv", tmp_path / "second.csv"
    np.savetxt(first_path, table, delimiter=",")
    table[:, 54] = table[::-1, 54].copy()
    np.savetxt(second_path, table, delimiter=",")
    first = covertype.prepare_data(first_path, expected_rows=None)
    second = covertype.prepare_data(second_path, expected_rows=None)
    np.testing.assert_array_equal(first.contexts, second.contexts)
    np.testing.assert_array_equal(first.bin_edges, second.bin_edges)
    assert not np.array_equal(first.labels, second.labels)
    target = tmp_path / "prepared.npz"
    covertype.save_prepared(first, target)
    with np.load(target, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["contexts"], first.contexts)
        np.testing.assert_array_equal(saved["labels"], first.labels)
        np.testing.assert_array_equal(saved["bin_edges"], first.bin_edges)
        metadata = json.loads(str(saved["metadata"].item()))
        assert metadata["source_sha256"] == covertype.sha256_file(first_path)
        assert metadata["rows"] == 11
        assert not metadata["is_full_dataset"]
    with pytest.raises(FileExistsError):
        covertype.save_prepared(first, target)
    config = deepcopy(CONFIG)
    config["environment"].update(shuffle=False, random_start=False)
    config["experiment"]["rounds"] = 1
    env = ClassificationStream.from_npz(target, config=config)
    np.testing.assert_array_equal(env.next_context(), first.contexts[0])
    assert env.step(int(first.labels[0]) - 1) == 1


@pytest.mark.parametrize("label", range(1, 8))
def test_original_labels_map_to_zero_based_actions(stream_config, label):
    contexts, _ = stream_arrays(1)
    env = ClassificationStream(contexts, np.array([label]), config=stream_config)
    env.next_context()
    assert env.step(label - 1) == 1
    env.next_context()
    assert env.step(label % 7) == 0


def test_context_action_protocol_and_copy_protection(stream_config):
    contexts, labels = stream_arrays(1)
    env = ClassificationStream(contexts, labels, config=stream_config)
    with pytest.raises(RuntimeError):
        env.step(0)
    shown = env.next_context()
    assert env.completed_rounds == 0
    shown[:] = 0
    with pytest.raises(RuntimeError):
        env.next_context()
    for invalid in (-1, 7, .5, True, np.bool_(False)):
        with pytest.raises(ValueError):
            env.step(invalid)
        assert env.completed_rounds == 0
    assert env.step(0) == 1
    assert env.completed_rounds == 1
    with pytest.raises(RuntimeError):
        env.step(0)
    np.testing.assert_array_equal(env.next_context(), contexts[0])


@pytest.mark.parametrize("loop,expected_length", [(True, 10), (False, 7)])
def test_playback_and_exhaustion(stream_config, loop, expected_length):
    stream_config["environment"]["loop"] = loop
    contexts, labels = stream_arrays()
    env = ClassificationStream(contexts, labels, config=stream_config)
    for t in range(expected_length):
        assert env.record_index == t % 7
        np.testing.assert_array_equal(env.next_context(), contexts[t % 7])
        assert env.step(t % 7) == 1
    assert env.exhausted
    assert env.completed_rounds == expected_length
    with pytest.raises(StopIteration):
        env.next_context()


def test_seeded_shuffle_random_start_and_loop_are_reproducible(stream_config):
    stream_config["environment"].update(shuffle=True, random_start=True)
    stream_config["experiment"]["rounds"] = 21
    contexts, labels = stream_arrays()
    a = ClassificationStream(contexts, labels, config=stream_config, seed=12)
    b = ClassificationStream(contexts, labels, config=stream_config, seed=12)
    algorithm_rng = np.random.default_rng(99)
    visited = []
    for _ in range(21):
        algorithm_rng.random(100)
        assert a.record_index == b.record_index
        visited.append(a.record_index)
        np.testing.assert_array_equal(a.next_context(), b.next_context())
        assert a.step(0) == b.step(0)
    assert sorted(visited[:7]) == list(range(7))
    assert visited[:7] == visited[7:14] == visited[14:]


def test_short_drift_changes_labels_but_not_contexts_or_record_order(stream_config):
    drift_config = deepcopy(stream_config)
    drift_config["environment"].update(mode="abrupt_drift", drift_interval=3, drift_step=1)
    # Repeat class 7 to expose 7->1 wrapping and the next shift to class 2.
    contexts, _ = stream_arrays(1)
    labels = np.array([7])
    stationary = ClassificationStream(contexts, labels, config=stream_config)
    drift = ClassificationStream(contexts, labels, config=drift_config)
    expected_drift_actions = [6, 6, 6, 0, 0, 0, 1, 1, 1, 2]
    for action in expected_drift_actions:
        assert stationary.record_index == drift.record_index
        np.testing.assert_array_equal(stationary.next_context(), drift.next_context())
        assert stationary.step(6) == 1
        assert drift.step(action) == 1


def test_formal_500000_boundary_without_running_half_a_million_rounds(stream_config):
    stream_config["experiment"]["rounds"] = 1_000_001
    stream_config["environment"].update(mode="abrupt_drift", drift_interval=500_000, drift_step=1)
    contexts, _ = stream_arrays(1)
    env = ClassificationStream(contexts, np.array([7]), config=stream_config)
    # Position only the clock; the next two transitions use the real step method.
    env._completed_rounds = 499_999
    env.next_context()
    assert env.step(6) == 1  # Round 500,000: original class 7.
    env.next_context()
    assert env.step(0) == 1  # Round 500,001: class 7 has become class 1.
    env._completed_rounds = 1_000_000
    env.next_context()
    assert env.step(1) == 1  # Round 1,000,001: class 7 has become class 2.


def test_environment_keeps_its_own_configuration_and_data(stream_config):
    contexts, labels = stream_arrays(1)
    env = ClassificationStream(contexts, labels, config=stream_config)
    contexts[:] = 0
    labels[:] = 7
    stream_config["experiment"]["rounds"] = 1
    stream_config["environment"]["mode"] = "abrupt_drift"
    assert env.next_context()[0] == 1
    assert env.step(0) == 1
    assert not env.exhausted
