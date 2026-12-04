"""Initialize a longer run from a completed checkpoint and its trace prefix."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from neuralbandit.runner import SUPPORTED_ALGORITHMS, load_checkpoint, save_checkpoint


def read_completed_source(directory):
    """Read matching settings and a finished manifest from a resumable run."""
    settings = json.loads((directory / "run_settings.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        settings.get("format_version") != 1
        or manifest.get("schema_version") != 1
        or manifest.get("status") != "complete"
        or manifest.get("artifact_format") != "chunked_trace_v2"
        or any(settings[key] != manifest.get(key)
               for key in ("config", "checkpoint_interval", "trace_chunk_size"))
    ):
        raise ValueError(f"Expected a completed run with matching settings and chunked traces: {directory}")
    experiment = settings["config"]["experiment"]
    algorithms, seeds = experiment["algorithms"], experiment["seeds"]
    if (any(name not in SUPPORTED_ALGORITHMS for name in algorithms)
            or any(type(seed) is not int or seed < 0 for seed in seeds)):
        raise ValueError(f"Invalid algorithms or seeds in the source settings: {directory}")
    requested = {(name, seed) for name in algorithms for seed in seeds}
    observed = {(run["algorithm"], run["seed"]) for run in manifest["runs"]}
    if (not requested or len(requested) != len(algorithms) * len(seeds)
            or requested != observed or len(requested) != manifest["completed_runs"]
            or len(observed) != len(manifest["runs"])):
        raise ValueError(f"Source manifest does not cover every requested run: {directory}")
    return settings, manifest


def _stage_run(source, destination, source_settings, target_config, run):
    name, seed = run["algorithm"], run["seed"]
    coordinate = f"{name}_seed_{seed}"
    original = source / "artifacts" / coordinate
    completed = run["rounds"]
    state = load_checkpoint(original / "checkpoint.pt")
    old_config = source_settings["config"]
    old_limit = old_config["experiment"]["rounds"]
    if not old_config["environment"]["loop"]:
        old_limit = min(old_limit, len(state["environment"]["order"]))
    if (
        state.get("kind") != "recovery" or state["algorithm"] != name or state["seed"] != seed
        or state["config"] != old_config
        or state["metrics"]["rounds"] != completed
        or state["metrics"]["cumulative_reward"] != run["summary"]["cumulative_reward"]
        or state["environment"]["completed_rounds"] != completed
        or state["environment"]["limit"] != completed or completed != old_limit
    ):
        raise ValueError(f"Source checkpoint is not the completed state of {coordinate}")

    trace = state["trace"]
    index = json.loads((original / "trace_index.json").read_text(encoding="utf-8"))
    chunk_size = source_settings["trace_chunk_size"]
    if (index != {**trace, "complete": True} or trace["trace_version"] != 2
            or trace["count"] != completed or trace["chunk_size"] != min(chunk_size, completed)):
        raise ValueError(f"Source trace does not match the checkpoint of {coordinate}")

    limit = target_config["experiment"]["rounds"]
    if not target_config["environment"]["loop"]:
        limit = min(limit, len(state["environment"]["order"]))
    if limit <= completed:
        raise ValueError(f"No more interactions are available for {coordinate}")
    state["config"] = target_config
    state["environment"]["limit"] = limit
    state["trace"]["chunk_size"] = min(chunk_size, limit)
    state["expected_record_order_sha256"] = run["record_order_sha256"]

    branch = destination / "artifacts" / coordinate
    branch.mkdir(parents=True)
    # Only indexed prefix chunks are copied. The branch writes its own summary
    # and trace index after the additional rounds finish.
    next_round = 1
    for chunk in trace["chunks"]:
        first, last = chunk["first_round"], chunk["last_round"]
        filename = f"trace_{first:09d}_{last:09d}.npz"
        if first != next_round or not first <= last <= completed or chunk["file"] != filename:
            raise ValueError(f"Invalid source trace range for {coordinate}")
        shutil.copyfile(original / filename, branch / filename)
        next_round = last + 1
    if next_round != completed + 1:
        raise ValueError(f"Source trace ends early for {coordinate}")
    save_checkpoint(branch / "checkpoint.pt", state)
    return {
        "algorithm": name, "seed": seed, "rounds": completed,
        "cumulative_reward": state["metrics"]["cumulative_reward"], "loop_seconds": state["loop_seconds"],
    }


def stage_continuation(source, output, source_settings, manifest, settings):
    """Publish all initial recovery files together, leaving the source read-only."""
    config = settings["config"]
    with np.load(config["data"]["prepared_path"], allow_pickle=False) as prepared:
        metadata = json.loads(str(prepared["metadata"].item()))
    # The raw cache's location has no bearing on the prepared observations.
    original_metadata = {key: value for key, value in manifest["data_metadata"].items() if key != "source_path"}
    metadata.pop("source_path", None)
    if metadata != original_metadata:
        raise ValueError("The prepared dataset metadata differs from the source experiment")
    names = config["experiment"]["algorithms"]
    seeds = config["experiment"]["seeds"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        stage = Path(temporary)
        origins = [
            _stage_run(source, stage, source_settings, config, run)
            for run in manifest["runs"] if run["algorithm"] in names and run["seed"] in seeds
        ]
        settings["continuation"]["origins"] = origins
        (stage / "run_settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
        stage.rename(output)
