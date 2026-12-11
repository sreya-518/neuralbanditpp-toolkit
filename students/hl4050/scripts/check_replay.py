"""Compare the independent A6 replay with the complete archived reward trajectory."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check_replay():
    label = Path("C0/NB2 (T1)/10.npz")
    checkpoints = ROOT / "results/checkpoints"
    with np.load(checkpoints / "a6_replay" / label) as replay:
        actual = replay["cum_reward"]
        start = int(replay["start"])
    with np.load(checkpoints / "repro_final" / label) as archived:
        reference = archived["cum_reward"]
        ref_start = int(archived["start"])
    with (ROOT / "configs/frozen_trajectory_digests.csv").open() as f:
        expected = next(row["reward_sha256"] for row in csv.DictReader(f)
                        if (row["stream"], row["method"], row["seed"]) == ("C0", "NB2 (T1)", "10"))
    sha = hashlib.sha256(actual.astype("<i8").tobytes()).hexdigest()
    equal = np.array_equal(actual, reference)
    differs = np.flatnonzero(actual != reference)
    result = dict(exact=bool(equal and sha == expected and start == ref_start), checkpoints=len(actual),
                  reward_sha256=sha, archived_sha256=expected, start=start, archived_start=ref_start,
                  first_difference_round=int((differs[0]+1)*5000) if len(differs) else None)
    return result


if __name__ == "__main__":
    result = check_replay()
    (ROOT / "results/a6_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    raise SystemExit(0 if result["exact"] else 1)
