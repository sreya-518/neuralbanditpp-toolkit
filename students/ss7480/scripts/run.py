"""run one config: python scripts/run.py configs/smoke.yaml

writes results/<name>.parquet (one row per round and seed) and prints the summary metrics.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

from nbpp.algorithms import REGISTRY
from nbpp.evaluation import metrics, streams
from nbpp.evaluation.runner import run

ROOT = Path(__file__).resolve().parent.parent


def load_data(cfg):
    if cfg["dataset"] == "synthetic":
        return streams.make_synthetic(seed=0)
    X, y = streams.load_covertype(str(ROOT / "data"))
    return streams.encode_bins94(X), y


def main(path):
    cfg = yaml.safe_load(Path(path).read_text())
    X, y = load_data(cfg)
    frames = []
    for seed in cfg["seeds"]:
        # same seed for the stream across policies = common random numbers
        stream = streams.Stream(X, y, regime=cfg["regime"], seed=seed, **cfg.get("stream", {}))
        policy = REGISTRY[cfg["policy"]](stream.n_features, stream.n_actions, seed=seed, **cfg.get("policy_args", {}))
        out = run(policy, stream, cfg["rounds"])
        frames.append(pd.DataFrame({"seed": seed, "t": range(cfg["rounds"]), "correct": out["correct"], "reward": out["reward"]}))
        w = cfg.get("window", 10_000)
        print(
            f"seed {seed}: acc {out['correct'].mean():.4f}  "
            f"post-drift area {metrics.post_drift_regret_area(out['correct'], out['drift_times'], cfg.get('horizon', 100_000), w):.1f}  "
            f"{out['seconds_per_round'] * 1e6:.1f} us/round"
        )
    dest = ROOT / "results" / f"{cfg['name']}.parquet"
    pd.concat(frames).to_parquet(dest)
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1])
