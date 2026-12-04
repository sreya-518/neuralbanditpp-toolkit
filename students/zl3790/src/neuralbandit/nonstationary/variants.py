"""Track 5 ablations share the initialization and online policy of their base."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    base: str
    replay: str = "none"
    reset: str = "none"

    @property
    def uses_detector(self):
        return self.replay == "alarm" or self.reset == "alarm"


VARIANTS = {
    f"{base}_{suffix}": Variant(base, replay, reset)
    for base in ("nb2", "nb3")
    for suffix, replay, reset in (
        ("full_replay", "full", "none"),
        ("window_replay", "window", "none"),
        ("decay_replay", "decay", "none"),
        ("lstm_replay", "alarm", "none"),
        ("lstm_reset", "none", "alarm"),
        ("lstm_replay_reset", "alarm", "alarm"),
        ("oracle_reset", "none", "oracle"),
        ("window_replay_reset", "window", "alarm"),
    )
}

NB2_MATRIX = (
    "nb2", "nb2_full_replay", "nb2_window_replay", "nb2_decay_replay",
    "nb2_lstm_replay", "nb2_lstm_reset", "nb2_lstm_replay_reset", "nb2_oracle_reset",
)
NB3_TRANSFER = ("nb3", "nb3_window_replay", "nb3_lstm_replay",
                "nb3_lstm_reset", "nb3_lstm_replay_reset")


def base_algorithm(name):
    return VARIANTS[name].base if name in VARIANTS else name


def selector_list(algorithm, name):
    if name == "nb2":
        return [algorithm.selector]
    if name == "nb3":
        return algorithm.selectors
    return []
