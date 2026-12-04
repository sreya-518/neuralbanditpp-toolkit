"""Track 5 variants on the existing reproduction benchmarks."""

from copy import deepcopy

from configs.abrupt_drift import CONFIG as ABRUPT_DRIFT_CONFIG
from configs.stationary import CONFIG as STATIONARY_CONFIG
from neuralbandit.nonstationary.variants import NB2_MATRIX, NB3_TRANSFER, VARIANTS


REPRODUCTION_CONFIGS = {"stationary": STATIONARY_CONFIG, "abrupt_drift": ABRUPT_DRIFT_CONFIG}
VARIANT_NAMES = (*NB2_MATRIX[1:], *NB3_TRANSFER[1:])
OUTPUT_ROOT = "results/track5/final"
SETTINGS = {
    "replay": {
        "window_size": 2000, "frequency": 16, "batch_size": 4,
        "alpha": 0.2, "half_life": 500.0, "rng_stream_id": 510,
    },
    "detector": {},
    "metrics": {
        "post_window": 5000, "pre_window": 5000, "recovery_block": 500,
        "recovery_blocks": 3, "recovery_fraction": 0.95,
        "alarm_match_window": 5000, "plot_window": 500,
    },
}


def benchmark_config(mode):
    """Extend one reproduction config without changing its online protocol."""
    config = deepcopy(REPRODUCTION_CONFIGS[mode])
    config["experiment"]["algorithms"] = [
        name for name in VARIANT_NAMES
        if mode == "abrupt_drift" or VARIANTS[name].reset != "oracle"
    ]
    config["experiment"]["output_dir"] = f"{OUTPUT_ROOT}/{mode}"
    config["track5"] = deepcopy(SETTINGS)
    return config


CONFIG = benchmark_config("abrupt_drift")
