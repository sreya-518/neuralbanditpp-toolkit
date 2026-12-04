"""Run reproduction and Track 5 algorithms through a partial-feedback online loop.

Summary results remain JSON-compatible. When artifact_dir is supplied, this
module also writes detailed traces, model states, and atomic recovery checkpoints.
Importing it does not load data, construct algorithms, or start experiments.
"""

from __future__ import annotations

from copy import deepcopy
from collections import deque
from dataclasses import asdict
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Callable, Iterator

import numpy as np
import torch

from configs.stationary import CONFIG
from neuralbandit.environments.classification_stream import ClassificationStream
from neuralbandit.evaluation.metrics import MetricPoint, MetricsTracker, aggregate_curves
from neuralbandit.nonstationary.policy import AdaptiveBandit, RoundAdaptation
from neuralbandit.nonstationary.telemetry import process_rss, selector_entropy
from neuralbandit.nonstationary.variants import VARIANTS, base_algorithm, selector_list


ALGORITHM_NAMES = ("nb1", "nb2", "nb3", "linucb")
SUPPORTED_ALGORITHMS = (*ALGORITHM_NAMES, *VARIANTS)


def _optimizers(algorithm, name: str) -> list:
    if isinstance(algorithm, AdaptiveBandit):
        algorithm = algorithm.core
    name = base_algorithm(name)
    if name == "linucb":
        return []
    if name == "nb1":
        return list(algorithm.optimizers)
    return [optimizer for group in algorithm.optimizers for optimizer in group]


def _selectors(algorithm, name: str) -> list:
    if isinstance(algorithm, AdaptiveBandit):
        algorithm = algorithm.core
    return selector_list(algorithm, base_algorithm(name))


def algorithm_state(algorithm, name: str) -> dict:
    """Export independent tensors, optimizer states, EXP3 weights, and RNG states.

    Checkpoints are accepted only between complete rounds, after feedback.
    Gradients are not needed: every next update zeroes its optimizer's gradients.
    """
    adaptive = algorithm if isinstance(algorithm, AdaptiveBandit) else None
    if adaptive is not None:
        algorithm = adaptive.core
        name = adaptive.variant.base
    if algorithm._pending_decision is not None:
        raise RuntimeError("Cannot checkpoint an algorithm with pending feedback")
    if name == "linucb":
        return {"A": torch.from_numpy(algorithm.A),
                "A_inv": torch.from_numpy(algorithm.A_inv),
                "b": torch.from_numpy(algorithm.b)}
    state = {
        "models": deepcopy(algorithm.models.state_dict()),
        "optimizers": [deepcopy(opt.state_dict()) for opt in _optimizers(algorithm, name)],
        "action_rng": deepcopy(algorithm._rng.bit_generator.state),
        "selectors": [
            {"log_weights": torch.from_numpy(selector.log_weights),
             "rng": deepcopy(selector._rng.bit_generator.state)}
            for selector in _selectors(algorithm, name)
        ],
    }
    if adaptive is not None:
        state["track5"] = adaptive.state_dict()
    return state


def restore_algorithm(algorithm, name: str, state: dict) -> None:
    """Restore an already constructed algorithm of the same configuration."""
    adaptive = algorithm if isinstance(algorithm, AdaptiveBandit) else None
    if (adaptive is not None) != ("track5" in state):
        raise ValueError("Checkpoint Track 5 variant does not match")
    if adaptive is not None:
        algorithm = adaptive.core
        name = adaptive.variant.base
    if name == "linucb":
        for attribute, key in (("_A", "A"), ("_A_inv", "A_inv"), ("_b", "b")):
            array = state[key].cpu().numpy()
            if array.shape != getattr(algorithm, attribute).shape or not np.isfinite(array).all():
                raise ValueError("LinUCB checkpoint statistics have invalid shapes or values")
            setattr(algorithm, attribute, array.copy())
    else:
        algorithm.models.load_state_dict(state["models"], strict=True)
        optimizers, selectors = _optimizers(algorithm, name), _selectors(algorithm, name)
        if len(optimizers) != len(state["optimizers"]) or len(selectors) != len(state["selectors"]):
            raise ValueError("Checkpoint optimizer or selector count does not match")
        for optimizer, saved in zip(optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
        algorithm._rng.bit_generator.state = deepcopy(state["action_rng"])
        for selector, saved in zip(selectors, state["selectors"]):
            weights = saved["log_weights"].cpu().numpy()
            if weights.shape != selector.log_weights.shape or not np.isfinite(weights).all():
                raise ValueError("Checkpoint EXP3 weights do not match")
            selector._log_weights = weights.copy()
            selector._rng.bit_generator.state = deepcopy(saved["rng"])
    algorithm._pending_decision = None
    algorithm._pending_context = None
    if adaptive is not None:
        adaptive.load_state_dict(state["track5"])


def _atomic_write(path: Path, writer) -> None:
    """Flush a sibling temporary file, then atomically replace the destination.

    A failed write leaves the last completed checkpoint untouched. This assumes
    a local filesystem supporting atomic replacement within one directory.
    """
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_checkpoint(path: str | Path, state: dict) -> None:
    """Save a recovery or final-model state without changing its parent directory."""
    _atomic_write(Path(path), lambda handle: torch.save(state, handle))


def load_checkpoint(path: str | Path) -> dict:
    """Load tensor/plain-container state without unpickling algorithm instances."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("checkpoint_version") not in (1, 2):
        raise ValueError("Unsupported checkpoint version")
    return state


def load_model(path: str | Path):
    """Reconstruct a final trained algorithm for inspection or further analysis.

    The returned algorithm has its trained parameters/statistics and optimizer
    and selector states. This alone does not resume the environment or metrics;
    run_one(..., resume=True) uses the separate recovery checkpoint for that.
    """
    state = load_checkpoint(path)
    if state.get("kind") != "final_model":
        raise ValueError("Expected a final-model artifact")
    algorithm = create_algorithm(state["algorithm"], config=state["config"], seed=state["seed"])
    restore_algorithm(algorithm, state["algorithm"], state["algorithm_state"])
    return algorithm


def _iter_trace_chunks(root: Path, index: dict) -> Iterator[dict]:
    """Read only indexed blocks, one at a time; ignore uncommitted orphan files."""
    if index.get("trace_version") != 2:
        raise ValueError("Expected a chunked version-2 trace index")
    expected_first = 1
    for chunk in index["chunks"]:
        filename = chunk["file"]
        if Path(filename).name != filename or not filename.startswith("trace_") or not filename.endswith(".npz"):
            raise ValueError("Invalid trace chunk filename")
        first, last = chunk["first_round"], chunk["last_round"]
        if first != expected_first or last < first or last > index["count"]:
            raise ValueError("Trace chunks contain a gap, overlap, or invalid range")
        with np.load(root / filename, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"].item()))
            arrays = {key: saved[key] for key in saved.files if key != "metadata"}
        if metadata != {**index["metadata"], "first_round": first, "last_round": last}:
            raise ValueError("Trace chunk metadata does not match its index")
        if not arrays or any(value.ndim == 0 or len(value) != last - first + 1 for value in arrays.values()):
            raise ValueError("Trace chunk array lengths do not match the indexed range")
        expected_first = last + 1
        yield arrays
        # Drop this block before the next NPZ is loaded, keeping reader memory bounded.
        del arrays
    if expected_first - 1 != index["count"]:
        raise ValueError("Trace index does not cover all recorded rounds")


def iter_trace_chunks(index_path: str | Path) -> Iterator[dict]:
    """Read a completed trace_index.json without loading the entire experiment.

    Each yielded dictionary contains arrays for one contiguous block. Use the
    index's first_round/last_round entries to map rows to one-based online rounds.
    """
    path = Path(index_path)
    with path.open(encoding="utf-8") as handle:
        index = json.load(handle)
    if not index.get("complete"):
        raise ValueError("Expected a completed trace index")
    yield from _iter_trace_chunks(path.parent, index)


class _RunTrace:
    """Buffer at most one fixed-size block of compact per-round arrays.

    Include all decision scores, the chosen action's probability and greedy
    action for neural methods, and selected configuration indices/probabilities
    for committees. LinUCB additionally retains predictions and UCB bonuses.
    Contexts and labels are not duplicated; record_index links to prepared data.
    """

    def __init__(self, capacity: int, name: str, algorithm, n_records: int,
                 root: Path, metadata: dict, *, track5=False, replay_batch=0):
        self.count = 0
        self.buffered = 0
        self.capacity = capacity
        self.name = name
        self.n_records = n_records
        self.root = root
        self.metadata = json.loads(json.dumps(metadata))
        self.chunks: list[dict] = []
        action_dtype = np.min_scalar_type(algorithm.n_actions - 1)
        self.arrays = {
            "record_index": np.empty(capacity, dtype=np.min_scalar_type(n_records - 1)),
            "action": np.empty(capacity, dtype=action_dtype),
            "reward": np.empty(capacity, dtype=np.uint8),
            "scores": np.empty((capacity, algorithm.n_actions), dtype=np.float64),
        }
        if name == "linucb":
            for key in ("predicted_rewards", "confidence_bonuses"):
                self.arrays[key] = np.empty((capacity, algorithm.n_actions), dtype=np.float64)
        else:
            self.arrays["greedy_action"] = np.empty(capacity, dtype=action_dtype)
            self.arrays["action_probability"] = np.empty(capacity, dtype=np.float64)
        if name in ("nb2", "nb3"):
            shape = (capacity,) if name == "nb2" else (capacity, algorithm.n_actions)
            self.arrays["model_index"] = np.empty(shape, dtype=np.min_scalar_type(algorithm.n_models - 1))
            self.arrays["model_probability"] = np.empty(shape, dtype=np.float64)
        if track5:
            self.arrays.update(
                detector_probability=np.empty(capacity, dtype=np.float64),
                alarm=np.empty(capacity, dtype=np.bool_),
                reset_code=np.empty(capacity, dtype=np.uint8),
                selector_entropy=np.empty(capacity, dtype=np.float64),
            )
            if replay_batch:
                self.arrays["replay_rounds"] = np.empty((capacity, replay_batch), dtype=np.int64)

    def append(self, record_index: int, decision, reward: int, adaptation=None, entropy=-1.0) -> None:
        if self.buffered >= self.capacity:
            raise RuntimeError("Flush the full trace block before appending")
        index = self.buffered
        self.arrays["record_index"][index] = record_index
        self.arrays["action"][index] = decision.action
        self.arrays["reward"][index] = reward
        self.arrays["scores"][index] = decision.scores
        if self.name == "linucb":
            for key in ("predicted_rewards", "confidence_bonuses"):
                self.arrays[key][index] = getattr(decision, key)
        else:
            self.arrays["greedy_action"][index] = decision.greedy_action
            self.arrays["action_probability"][index] = decision.action_probability
        if self.name == "nb2":
            self.arrays["model_index"][index] = decision.model_selection.model_index
            self.arrays["model_probability"][index] = decision.model_selection.probability
        elif self.name == "nb3":
            self.arrays["model_index"][index] = [s.model_index for s in decision.model_selections]
            self.arrays["model_probability"][index] = [s.probability for s in decision.model_selections]
        if adaptation is not None:
            self.arrays["detector_probability"][index] = adaptation.probability
            self.arrays["alarm"][index] = adaptation.alarm
            self.arrays["reset_code"][index] = adaptation.reset_code
            self.arrays["selector_entropy"][index] = entropy
            if "replay_rounds" in self.arrays:
                row = self.arrays["replay_rounds"][index]
                row.fill(0)
                row[:len(adaptation.replay_rounds)] = adaptation.replay_rounds
        self.count += 1
        self.buffered += 1

    def snapshot(self) -> dict:
        """Checkpoint only committed block positions, not accumulated trace arrays."""
        if self.buffered:
            raise RuntimeError("Flush trace data before saving a recovery checkpoint")
        return {
            "trace_version": 2, "count": self.count, "chunk_size": self.capacity,
            "metadata": deepcopy(self.metadata), "chunks": deepcopy(self.chunks),
        }

    def restore(self, state: dict, count: int, tail_window: int) -> tuple:
        """Validate committed blocks and rebuild digest/reward checks in bounded memory."""
        if state.get("count") != count or state.get("chunk_size") != self.capacity:
            raise ValueError("Checkpoint trace progress or chunk size does not match")
        if state.get("metadata") != self.metadata:
            raise ValueError("Checkpoint trace configuration does not match")
        digest = hashlib.sha256()
        reward_sum = 0
        tail = deque(maxlen=int(tail_window))
        for arrays in _iter_trace_chunks(self.root, state):
            if set(arrays) != set(self.arrays):
                raise ValueError("Trace chunk fields do not match this algorithm")
            for key, target in self.arrays.items():
                source = arrays[key]
                if len(source) > self.capacity or source.shape[1:] != target.shape[1:] or source.dtype != target.dtype:
                    raise ValueError(f"Trace chunk shape or dtype mismatch: {key}")
                if not np.isfinite(source).all():
                    raise ValueError(f"Trace chunk contains nonfinite values: {key}")
            if not np.isin(arrays["reward"], [0, 1]).all():
                raise ValueError("Trace contains nonbinary rewards")
            if (arrays["record_index"] >= self.n_records).any():
                raise ValueError("Trace contains out-of-range record indices")
            if (arrays["action"] >= self.arrays["scores"].shape[1]).any():
                raise ValueError("Trace contains out-of-range actions")
            reward_sum += int(arrays["reward"].sum())
            tail.extend(int(value) for value in arrays["reward"])
            digest.update(np.asarray(arrays["record_index"], dtype="<u8").tobytes())
            del arrays
        self.count = count
        self.chunks = deepcopy(state["chunks"])
        return reward_sum, list(tail), digest

    def flush(self) -> None:
        """Atomically commit the current block before checkpointing its position.

        If checkpoint writing subsequently fails, this block is an orphan relative
        to the older checkpoint. Resume ignores it and deterministically rewrites
        the affected range; only indexed blocks are considered part of the trace.
        """
        if not self.buffered:
            return
        first = self.count - self.buffered + 1
        filename = f"trace_{first:09d}_{self.count:09d}.npz"
        arrays = {key: value[:self.buffered] for key, value in self.arrays.items()}
        arrays["metadata"] = np.array(json.dumps(
            {**self.metadata, "first_round": first, "last_round": self.count}
        ))
        path = self.root / filename
        _atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays))
        self.chunks.append({"file": filename, "first_round": first, "last_round": self.count})
        self.buffered = 0

    def save_index(self) -> Path:
        """Mark the final block list complete without combining blocks into a huge file."""
        index = {**self.snapshot(), "complete": True}
        path = self.root / "trace_index.json"
        text = (json.dumps(index, indent=2) + "\n").encode("utf-8")
        _atomic_write(path, lambda handle: handle.write(text))
        return path


def _recovery_state(name, seed, config, algorithm, environment, metrics, trace, elapsed,
                    *, peak_rss=None) -> dict:
    if environment._pending_index is not None or metrics.rounds != environment.completed_rounds:
        raise RuntimeError("Recovery state must be captured after a complete round")
    state = {
        "checkpoint_version": 2, "kind": "recovery", "algorithm": name,
        "seed": seed, "config": deepcopy(config), "loop_seconds": elapsed,
        "algorithm_state": algorithm_state(algorithm, name),
        "torch_rng": torch.random.get_rng_state().clone(),
        "environment": {
            "order": torch.from_numpy(environment._order.copy()),
            "start": environment._start, "limit": environment._limit,
            "completed_rounds": environment.completed_rounds,
        },
        "metrics": {
            "rounds": metrics.rounds, "cumulative_reward": metrics.cumulative_reward,
            "tail": list(metrics._tail), "tail_reward": metrics._tail_reward,
            "last_logged_round": metrics._last_logged_round,
            "last_logged_reward": metrics._last_logged_reward,
            "points": metrics.curve,
        },
        "trace": trace.snapshot(),
    }
    if "track5" in config:
        state["track5_measurements"] = {
            "peak_sampled_rss_bytes": peak_rss,
            "detector_seconds": getattr(algorithm, "detector_seconds", 0.0),
            "replay_seconds": getattr(algorithm, "replay_seconds", 0.0),
        }
    return state


def _restore_run(state, name, seed, config, algorithm, environment, metrics, trace) -> tuple:
    if state.get("kind") != "recovery" or state["algorithm"] != name or state["seed"] != seed:
        raise ValueError("Checkpoint kind, algorithm, or seed does not match")
    if state["config"] != config:
        raise ValueError("Resume requires the same experiment configuration")
    saved_env, saved_metrics = state["environment"], state["metrics"]
    count = saved_env["completed_rounds"]
    if not isinstance(count, Integral) or not 0 <= count <= environment._limit:
        raise ValueError("Checkpoint completed-round count is out of range")
    order = saved_env["order"].cpu().numpy()
    if saved_env["limit"] != environment._limit or order.shape != environment._order.shape:
        raise ValueError("Checkpoint dataset length or round limit does not match")
    if not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError("Checkpoint record order is not a permutation")
    if not 0 <= saved_env["start"] < len(order) or saved_metrics["rounds"] != count:
        raise ValueError("Checkpoint stream and metric progress are inconsistent")
    reward_sum, tail, digest = trace.restore(state["trace"], count, metrics.tail_window)
    expected_digest = state.get("expected_record_order_sha256")
    if expected_digest is not None and digest.hexdigest() != expected_digest:
        raise ValueError("Trace record order differs from the completed source run")
    if reward_sum != saved_metrics["cumulative_reward"]:
        raise ValueError("Checkpoint rewards and cumulative metrics disagree")
    if saved_metrics["tail"] != tail:
        raise ValueError("Checkpoint trailing window does not match recorded rewards")
    if saved_metrics["tail_reward"] != sum(saved_metrics["tail"]):
        raise ValueError("Checkpoint trailing reward sum is inconsistent")
    restore_algorithm(algorithm, name, state["algorithm_state"])
    if isinstance(algorithm, AdaptiveBandit):
        if algorithm.rounds != count:
            raise ValueError("Track 5 and environment checkpoint rounds disagree")
        measurements = state["track5_measurements"]
        algorithm.detector_seconds = measurements["detector_seconds"]
        algorithm.replay_seconds = measurements["replay_seconds"]
    environment._order = order.copy()
    environment._start = saved_env["start"]
    environment._completed_rounds = count
    environment._pending_index = None
    metrics.rounds = count
    metrics.cumulative_reward = saved_metrics["cumulative_reward"]
    metrics._tail = deque(saved_metrics["tail"], maxlen=int(metrics.tail_window))
    metrics._tail_reward = saved_metrics["tail_reward"]
    metrics._last_logged_round = saved_metrics["last_logged_round"]
    metrics._last_logged_reward = saved_metrics["last_logged_reward"]
    metrics._points = [MetricPoint(**point) for point in saved_metrics["points"]]
    metrics._finalized = False
    torch.random.set_rng_state(state["torch_rng"])
    return float(state["loop_seconds"]), digest


def create_algorithm(name: str, *, config: dict, seed: int):
    """Construct one fresh algorithm without passing it labels or the environment."""
    base = base_algorithm(name)
    if base == "nb1":
        from neuralbandit.algorithms.neuralbandit1 import NeuralBandit1
        algorithm_type = NeuralBandit1
    elif base == "nb2":
        from neuralbandit.algorithms.neuralbandit2 import NeuralBandit2
        algorithm_type = NeuralBandit2
    elif base == "nb3":
        from neuralbandit.algorithms.neuralbandit3 import NeuralBandit3
        algorithm_type = NeuralBandit3
    elif base == "linucb":
        from neuralbandit.algorithms.linucb import LinUCB
        algorithm_type = LinUCB
    else:
        raise ValueError(f"Unknown algorithm {name!r}; choose from {SUPPORTED_ALGORITHMS}")
    core_config = config
    if "track5" in config or "drift_schedule" in config.get("environment", {}):
        # The detector and learner receive no evaluation schedule or labels.
        core_config = {key: config[key] for key in
                       ("data", "neural", "randomness", "nb1", "nb3", "committee", "linucb")}
        core_config["experiment"] = {"seeds": [seed]}
        core_config["data"] = {key: config["data"][key] for key in ("context_dim", "n_actions")}
    core = algorithm_type(config=core_config, seed=seed)
    if name not in VARIANTS:
        return core
    if "track5" not in config:
        raise ValueError("Track 5 variants require the track5 configuration")
    settings = deepcopy(config["track5"])
    if VARIANTS[name].uses_detector:
        path = settings["detector"].get("path")
        if path is None:
            raise ValueError("LSTM variants require a frozen detector path")
        detector_path = Path(path).expanduser()
        if not detector_path.is_absolute():
            detector_path = Path(__file__).resolve().parents[2] / detector_path
        settings["detector"]["path"] = str(detector_path)
    return AdaptiveBandit(core, VARIANTS[name], settings)


def load_prepared(config: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read one prepared dataset for reuse across runs; never download or refit.

    Relative paths resolve from the project root. The environment validates
    feature and label values when each run is constructed.
    """
    path = Path(config["data"]["prepared_path"]).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    with np.load(path, allow_pickle=False) as prepared:
        contexts = prepared["contexts"]
        labels = prepared["labels"]
        metadata = json.loads(str(prepared["metadata"].item()))
    return contexts, labels, metadata


def run_one(
    algorithm_name: str,
    *,
    config: dict | None = None,
    seed: int | None = None,
    contexts: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    data_metadata: dict | None = None,
    on_checkpoint: Callable[[dict], None] | None = None,
    artifact_dir: str | Path | None = None,
    checkpoint_interval: int = 10_000,
    trace_chunk_size: int = 10_000,
    resume: bool = False,
) -> dict:
    """Execute one algorithm/seed run and return its configuration and metrics.

    Supply both contexts and labels for in-memory verification, or neither to
    read the configured prepared file. Algorithms receive only a context, their
    own decision, and the reward of their executed action. The order hash records
    actual visited row indices, excluding rewards and algorithm randomness.
    on_checkpoint receives metric dictionaries, never labels or the environment.
    With artifact_dir, save chunked traces, model.pt, and checkpoint.pt. Trace
    buffering is limited to trace_chunk_size rounds, independent of run length.
    Checkpoint boundaries also flush partial blocks before committing progress.
    Resume requires
    the same prepared data, code, configuration, and execution environment. Data
    contents and code versions are not fingerprinted by this recovery facility.
    Existing legacy calls without artifact_dir retain in-memory-only behavior.
    """
    selected = deepcopy(CONFIG if config is None else config)
    if algorithm_name not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name!r}")
    if seed is None:
        seed = selected["experiment"]["seeds"][0]
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    if (contexts is None) != (labels is None):
        raise ValueError("Supply both contexts and labels, or neither")
    if not isinstance(checkpoint_interval, Integral) or isinstance(checkpoint_interval, bool) or checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval must be a positive integer")
    if not isinstance(trace_chunk_size, Integral) or isinstance(trace_chunk_size, bool) or trace_chunk_size <= 0:
        raise ValueError("trace_chunk_size must be a positive integer")
    if resume and artifact_dir is None:
        raise ValueError("Resume requires an artifact_dir containing checkpoint.pt")
    artifact_root = None
    if artifact_dir is not None:
        artifact_root = Path(artifact_dir).expanduser()
        if not artifact_root.is_absolute():
            artifact_root = Path(__file__).resolve().parents[2] / artifact_root
        artifact_root = artifact_root.resolve()
        if not resume and artifact_root.exists():
            raise FileExistsError(f"Artifact directory already exists: {artifact_root}")
        if resume and not (artifact_root / "checkpoint.pt").is_file():
            raise FileNotFoundError("No recovery checkpoint exists in artifact_dir")
    if contexts is None:
        contexts, labels, metadata = load_prepared(selected)
    else:
        metadata = {} if data_metadata is None else deepcopy(data_metadata)

    setup_started = perf_counter()
    environment = ClassificationStream(contexts, labels, config=selected, seed=seed)
    algorithm = create_algorithm(algorithm_name, config=selected, seed=seed)
    track5 = "track5" in selected
    adaptive = algorithm if isinstance(algorithm, AdaptiveBandit) else None
    core = adaptive.core if adaptive is not None else algorithm
    base = base_algorithm(algorithm_name)
    drift_rounds = list(environment.drift_rounds)
    oracle_rounds = set(drift_rounds) if adaptive and adaptive.variant.reset == "oracle" else set()
    peak_rss = process_rss() if track5 else None
    metrics = MetricsTracker(config=selected)
    order_hash = hashlib.sha256()
    trace = None
    previous_seconds = 0.0
    last_saved_round = -1
    if artifact_root is not None:
        trace_metadata = {
            "algorithm": algorithm_name, "seed": seed, "action_index_base": 0,
            "n_actions": int(core.n_actions),
            "candidate_configs": (
                list(core.candidate_configs) if base in ("nb2", "nb3") else None
            ),
            "nb3_selector_reward_rule": (
                core.selector_reward_rule if base == "nb3" else None
            ),
        }
        trace = _RunTrace(
            min(int(trace_chunk_size), environment._limit), base, core,
            len(contexts), artifact_root, trace_metadata, track5=track5,
            replay_batch=adaptive.replay["batch_size"] if adaptive and adaptive.buffer is not None else 0,
        )
        if resume:
            saved = load_checkpoint(artifact_root / "checkpoint.pt")
            previous_seconds, order_hash = _restore_run(
                saved, algorithm_name, seed, selected, algorithm, environment, metrics, trace
            )
            last_saved_round = trace.count
            if track5:
                prior_peak = saved["track5_measurements"]["peak_sampled_rss_bytes"]
                peak_rss = max(peak_rss or 0, prior_peak or 0) or None
        else:
            artifact_root.mkdir(parents=True, exist_ok=False)
            save_checkpoint(artifact_root / "checkpoint.pt", _recovery_state(
                algorithm_name, seed, selected, algorithm, environment, metrics, trace, 0.0,
                peak_rss=peak_rss,
            ))
            last_saved_round = 0
    setup_seconds = perf_counter() - setup_started
    loop_started = perf_counter()
    last_reported_round = metrics._last_logged_round if resume else 0
    empty_adaptation = RoundAdaptation() if track5 else None

    while not environment.exhausted:
        # Capture record identity for pairing checks, without exposing its label.
        record_index = environment.record_index
        context = environment.next_context()
        entropy = selector_entropy(core, base) if track5 else -1.0
        decision = algorithm.select_action(context)
        reward = environment.step(decision.action)
        algorithm.update(context, decision, reward)
        if environment.completed_rounds in oracle_rounds:
            adaptive.oracle_signal()
        point = metrics.record(reward)
        if track5 and (metrics.rounds % 250 == 0 or environment.exhausted):
            peak_rss = max(peak_rss or 0, process_rss() or 0) or None
        order_hash.update(record_index.to_bytes(8, byteorder="little", signed=False))
        if trace is not None:
            trace.append(record_index, decision, reward,
                         adaptive.latest if adaptive is not None else empty_adaptation, entropy)
            if trace.buffered == trace.capacity:
                trace.flush()
            if metrics.rounds % checkpoint_interval == 0 or environment.exhausted:
                trace.flush()
                save_checkpoint(artifact_root / "checkpoint.pt", _recovery_state(
                    algorithm_name, seed, selected, algorithm, environment, metrics, trace,
                    previous_seconds + perf_counter() - loop_started,
                    peak_rss=peak_rss,
                ))
                last_saved_round = metrics.rounds
        # Checkpoints precede progress callbacks so callback interruptions are resumable.
        if point is not None and on_checkpoint is not None:
            on_checkpoint({"algorithm": algorithm_name, "seed": seed, **asdict(point)})
            last_reported_round = point.round

    summary = metrics.finalize()
    curve = metrics.curve
    if on_checkpoint is not None and curve and last_reported_round != summary["rounds"]:
        on_checkpoint({"algorithm": algorithm_name, "seed": seed, **curve[-1]})
    loop_seconds = previous_seconds + perf_counter() - loop_started
    if summary["rounds"] != environment.completed_rounds:
        raise RuntimeError("Environment and metrics disagree on the completed round count")
    artifacts = None
    if trace is not None:
        # Recovery state was saved before finalize(), retaining exact rolling metrics.
        if last_saved_round != summary["rounds"]:
            raise RuntimeError("Final recovery checkpoint was not saved")
        save_checkpoint(artifact_root / "model.pt", {
            "checkpoint_version": 2, "kind": "final_model", "algorithm": algorithm_name,
            "seed": seed, "config": selected, "rounds": summary["rounds"],
            "algorithm_state": algorithm_state(algorithm, algorithm_name),
        })
        index_path = trace.save_index()
        artifacts = {"trace_index": str(index_path),
                     "model": str(artifact_root / "model.pt"),
                     "checkpoint": str(artifact_root / "checkpoint.pt")}
    result = {
        "schema_version": 1,
        "algorithm": algorithm_name,
        "seed": seed,
        "config": selected,
        "data_metadata": deepcopy(metadata),
        "requested_rounds": int(selected["experiment"]["rounds"]),
        "rounds": summary["rounds"],
        "environment_mode": selected["environment"]["mode"],
        "drift_rounds": drift_rounds,
        "nb3_selector_reward_rule": (
            core.selector_reward_rule if base == "nb3" else None
        ),
        "record_order_sha256": order_hash.hexdigest(),
        "setup_seconds": setup_seconds,
        "loop_seconds": loop_seconds,
        "rounds_per_second": summary["rounds"] / loop_seconds if loop_seconds > 0 else None,
        "summary": summary,
        "curve": curve,
    }
    if artifacts is not None:
        result["artifacts"] = artifacts
    if track5:
        replay_records = adaptive.replay_records if adaptive else 0
        updates_per_record = getattr(core, "n_models", 1) if base != "linucb" else 0
        result["track5"] = {
            "base_algorithm": base, "replay_mode": adaptive.variant.replay if adaptive else "none",
            "reset_mode": adaptive.variant.reset if adaptive else "none",
            "interaction_rounds": summary["rounds"], "replay_records": replay_records,
            "optimizer_steps": (summary["rounds"] + replay_records) * updates_per_record,
            "detector_inference_seconds": adaptive.detector_seconds if adaptive else 0.0,
            "replay_seconds": adaptive.replay_seconds if adaptive else 0.0,
            "peak_sampled_rss_bytes": peak_rss,
            "checkpoint_bytes": (artifact_root / "checkpoint.pt").stat().st_size if trace else None,
            "alarm_rounds": adaptive.alarm_rounds if adaptive else [],
            "reset_events": adaptive.resets if adaptive else [],
        }
    return result


def iter_runs(
    *,
    config: dict | None = None,
    contexts: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    data_metadata: dict | None = None,
    on_checkpoint: Callable[[dict], None] | None = None,
    artifact_dir: str | Path | None = None,
    checkpoint_interval: int = 10_000,
    trace_chunk_size: int = 10_000,
    resume: bool = False,
) -> Iterator[dict]:
    """Yield completed runs seed-first, enabling a script to save each promptly.

    Load prepared arrays once. Recreate the same stream for each algorithm in a
    seed and verify its actual row-order hash and drift schedule before yielding.
    Each algorithm starts fresh for every seed. Exceptions propagate to the caller;
    failed runs are not silently skipped or included in averages.
    """
    selected = deepcopy(CONFIG if config is None else config)
    algorithms = list(selected["experiment"]["algorithms"])
    seeds = list(selected["experiment"]["seeds"])
    if not algorithms or any(name not in SUPPORTED_ALGORITHMS for name in algorithms):
        raise ValueError(f"Choose a nonempty subset of {SUPPORTED_ALGORITHMS}")
    if len(set(algorithms)) != len(algorithms):
        raise ValueError("Algorithm names must not be repeated")
    if not seeds or any(not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be a nonempty sequence of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Independent runs must have distinct seeds")
    if (contexts is None) != (labels is None):
        raise ValueError("Supply both contexts and labels, or neither")
    if resume and artifact_dir is None:
        raise ValueError("Resume requires an artifact directory")
    artifact_root = None
    if artifact_dir is not None:
        artifact_root = Path(artifact_dir).expanduser()
        if not artifact_root.is_absolute():
            artifact_root = Path(__file__).resolve().parents[2] / artifact_root
        if artifact_root.exists() and not resume:
            raise FileExistsError(f"Artifact directory already exists: {artifact_root}")
    if contexts is None:
        contexts, labels, data_metadata = load_prepared(selected)
    for seed in seeds:
        expected_stream = None
        for name in algorithms:
            artifact_options = {}
            if artifact_root is not None:
                directory = artifact_root / f"{name}_seed_{seed}"
                artifact_options = {
                    "artifact_dir": directory, "checkpoint_interval": checkpoint_interval,
                    "trace_chunk_size": trace_chunk_size,
                    "resume": resume and directory.exists(),
                }
            result = run_one(
                name, config=selected, seed=int(seed), contexts=contexts, labels=labels,
                data_metadata=data_metadata, on_checkpoint=on_checkpoint,
                **artifact_options,
            )
            signature = (result["record_order_sha256"], result["rounds"], result["drift_rounds"])
            if expected_stream is None:
                expected_stream = signature
            elif signature != expected_stream:
                raise RuntimeError("Algorithms within a seed did not receive identical streams")
            yield result


def run_experiment(
    *,
    config: dict | None = None,
    contexts: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    data_metadata: dict | None = None,
    on_checkpoint: Callable[[dict], None] | None = None,
    artifact_dir: str | Path | None = None,
    checkpoint_interval: int = 10_000,
    trace_chunk_size: int = 10_000,
    resume: bool = False,
) -> dict:
    """Collect all runs and per-algorithm cross-seed mean curves in memory.

    Timings are measured observations and need not repeat exactly across runs.
    Metrics and record-order hashes should repeat for identical data/config/seeds.
    """
    selected = deepcopy(CONFIG if config is None else config)
    runs = list(iter_runs(
        config=selected, contexts=contexts, labels=labels,
        data_metadata=data_metadata, on_checkpoint=on_checkpoint,
        artifact_dir=artifact_dir, checkpoint_interval=checkpoint_interval,
        trace_chunk_size=trace_chunk_size, resume=resume,
    ))
    mean_curves = {
        name: aggregate_curves([run["curve"] for run in runs if run["algorithm"] == name])
        for name in selected["experiment"]["algorithms"]
    }
    return {"schema_version": 1, "config": selected, "runs": runs, "mean_curves": mean_curves}
