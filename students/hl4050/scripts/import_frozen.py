"""Reuse archived full trajectories once, validating their manifests, seed starts and reward paths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ncb.data import DATA_DIR, load_covtype_binary
from ncb.reproduction import methods
from ncb.runner import RESULTS_DIR, _committee_args


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def import_archived(archive, destination):
    root = archive / "results"
    folders = {
        "base": root / "claude_marginal/confirmation",
        "selected": root / "claude_nb2_selected/confirmation",
        "controls": root / "claude_marginal/figure_controls",
        "refresh": root / "claude_nb2_no_arm/linear",
    }
    manif = {name: read_json(path / "manifest.json") for name, path in folders.items()}
    ds = load_covtype_binary()
    seeds = list(range(10, 20))
    starts = {str(s): int(np.random.default_rng(10_000+s).integers(ds.n)) for s in seeds}
    for m in manif.values():
        assert m["raw_sha256"] == digest(DATA_DIR / "covtype.data.gz")
        assert m["shuffled_features_sha256"] == hashlib.sha256(ds.indices).hexdigest()
        assert m["shuffled_labels_sha256"] == hashlib.sha256(ds.labels).hexdigest()
        assert m["starts"] == starts and m["seeds"] == seeds
        assert (m["shift_interval"], m["horizon"], m["checkpoint"]) == (500_000, 2_500_000, 5_000)
    common_hash = digest(folders["base"] / "manifest.json")
    assert manif["selected"]["base_manifest_sha256"] == common_hash
    assert manif["controls"]["study_manifest_sha256"] == common_hash
    assert manif["refresh"]["archived_main_manifest_sha256"] == common_hash
    assert manif["base"]["action_seed_offset"] == 30_000 and manif["base"]["initialization_seed_offset"] == 20_000
    assert manif["refresh"]["setting"] == "drifting" and manif["refresh"]["action_seed_offset"] == 30_000
    for name in ["base", "selected", "controls"]:
        assert manif[name]["settings"] == ["stationary", "drifting"]
    policy = methods()
    for label, group, old in [
        ("NB2 (T1)", "selected", "T1"), ("NB3 (committee-wide)", "base", "nb3_marginal"),
        ("LinTS", "controls", "cts"), ("LinUCB", "base", "linucb"), ("Banditron", "controls", "banditron")
    ]:
        params = manif[group]["parameters"][old]
        kind, requested = policy[label]
        if kind == "committee":
            assert _committee_args(params) == _committee_args(requested)
        else:
            assert params == requested
    for old, mode in [("nb2_conditional", "exp3"), ("nb3_conditional", "exp3_per_arm")]:
        assert manif["base"]["parameters"][old] == dict(ipw="literal", select=mode, nb3_update_all=True)
    for label in ["LinUCB", "LinTS"]:
        requested = policy[f"{label} (10k refresh)"][1]
        for key in ["ridge", "width", "refresh"]:
            assert manif["refresh"][key] == requested[key]

    rows = []
    saved_policies = {"nb2":"NB2 (T1)", "nb3":"NB3 (committee-wide)", "linucb":"LinUCB",
                      "cts":"LinTS", "banditron":"Banditron"}
    for row in records(root / "frozen_figure1/per_seed.csv"):
        if row["method"] not in saved_policies:
            continue
        rows.append(("repro_final", row["setting"], saved_policies[row["method"]],
                     int(row["seed"]), archive / row["source"], row["source_sha256"],
                     int(row["total_reward"]), float(row["last100k_accuracy_pct"])))
    timing = read_json(folders["refresh"] / "timing.json")
    for row in records(folders["refresh"] / "endpoints_by_seed.csv"):
        name, seed = row["method"], row["seed"]
        path = folders["refresh"] / name / f"{seed}.csv"
        rows.append(("repro_final", "drifting", saved_policies[name] + " (10k refresh)",
                     int(seed), path, timing[f"{name}/{seed}"]["sha256"],
                     2_325_000 - int(row["delayed_regret"]), None))
    for row in records(folders["base"] / "per_seed.csv"):
        name = row["method"]
        if name not in ("nb2_conditional", "nb3_conditional"):
            continue
        setting, seed = row["setting"], row["seed"]
        path = folders["base"] / setting / name / f"{seed}.csv"
        label = name[:3].upper() + "-literal"
        rows.append(("stage1_core", setting, label, int(seed), path, None,
                     int(row["cumulative_reward"]), float(row["tail_accuracy_pct"])))
    assert len(rows) == 160
    times = np.arange(5000, 2_500_001, 5000)
    provenance = []
    for family, setting, label, seed, path, fingerprint, final, tail in rows:
        actual = digest(path)
        if fingerprint is not None:
            assert actual == fingerprint, path
        t, rewards = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, unpack=True)
        np.testing.assert_array_equal(t, times)
        diff = np.diff(rewards, prepend=0)
        assert np.all((diff >= 0) & (diff <= 5000)) and rewards[-1] == final
        if tail is not None:
            np.testing.assert_allclose((rewards[-1]-rewards[-21]) / 1000, tail, atol=0.000001)
        stream = {"stationary":"C0","drifting":"C1"}[setting]
        dest = destination / "checkpoints" / family / stream / label / f"{seed}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            with np.load(dest) as existing:
                np.testing.assert_array_equal(rewards, existing["cum_reward"])
        else:
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, cum_reward=rewards, cum_regret=t-rewards, start=starts[str(seed)])
            tmp.replace(dest)
        provenance.append(dict(experiment=family, stream=stream, method=label, seed=seed,
                               source=str(path.relative_to(archive)), sha256=actual,
                               archived_sha256_checked=fingerprint is not None,
                               reward_sha256=hashlib.sha256(rewards.astype("<i8").tobytes()).hexdigest()))
    with (destination / "frozen_provenance.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=provenance[0])
        writer.writeheader()
        writer.writerows(provenance)
    # This small digest ledger lets a fresh checkout audit newly computed trajectories,
    # even when the archived CSVs are on another machine.
    reference = Path(__file__).resolve().parents[1] / "configs/frozen_trajectory_digests.csv"
    expected = [row for row in provenance if row["method"] in ("NB2 (T1)", "NB3 (committee-wide)")]
    with reference.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=expected[0])
        writer.writeheader()
        writer.writerows(expected)
    print(f"Verified and imported {len(rows)} trajectories")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=Path.home() / "trials/neuralbandit")
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    import_archived(args.archive, args.results)
