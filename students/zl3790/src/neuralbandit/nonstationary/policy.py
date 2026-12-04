"""Post-feedback adaptation using only the executed action and observed reward."""

from dataclasses import dataclass, replace
import math
from time import perf_counter

import numpy as np

from neuralbandit.nonstationary.drift_detector import OnlineDriftDetector, read_detector
from neuralbandit.nonstationary.replay_buffer import Experience, ReplayBuffer
from neuralbandit.nonstationary.variants import selector_list


@dataclass(frozen=True)
class RoundAdaptation:
    probability: float = -1.0
    alarm: bool = False
    reset_code: int = 0
    replay_rounds: tuple[int, ...] = ()


class AdaptiveBandit:
    def __init__(self, core, variant, settings):
        self.core = core
        self.variant = variant
        self.selectors = selector_list(core, variant.base)
        replay = settings["replay"]
        self.replay = replay
        self.buffer = None
        self.detector = None
        self.rounds = 0
        self.replay_records = 0
        self.latest = RoundAdaptation()
        self.alarm_rounds = []
        self.resets = []
        self.detector_seconds = 0.0
        self.replay_seconds = 0.0
        if variant.replay != "none":
            if any(not isinstance(replay[key], int) or isinstance(replay[key], bool) or replay[key] <= 0
                   for key in ("window_size", "frequency", "batch_size")):
                raise ValueError("Replay window, frequency and batch size must be positive integers")
            if not 0 < replay["alpha"] <= 1 or not math.isfinite(replay["half_life"]) or replay["half_life"] <= 0:
                raise ValueError("Replay alpha must be in (0, 1] and half-life must be positive and finite")
            stream = core.config["randomness"]["algorithm_stream_ids"][variant.base]
            rng = np.random.default_rng(np.random.SeedSequence([core.seed, stream, replay["rng_stream_id"]]))
            capacity = None if variant.replay == "full" else replay["window_size"]
            self.buffer = ReplayBuffer(core.input_dim, capacity, rng)
        if variant.uses_detector:
            detector = settings["detector"]
            bundle, digest = read_detector(detector["path"], detector.get("sha256"))
            self.detector = OnlineDriftDetector(
                bundle, digest, core.n_actions, detector.get("alarm", bundle["alarm"])
            )

    def select_action(self, context):
        return self.core.select_action(context)

    def update(self, context, decision, reward):
        """Settle the decision once, then detect, respond, replay and append."""
        losses = self.core.update(context, decision, reward)
        self.rounds += 1
        probability, alarm, reset_code = -1.0, False, 0
        if self.detector is not None:
            started = perf_counter()
            probability, alarm = self.detector.observe(
                self.rounds, decision.action, decision.scores[decision.action], reward
            )
            self.detector_seconds += perf_counter() - started
            if alarm:
                self.alarm_rounds.append(self.rounds)
                if self.variant.reset == "alarm":
                    reset_code = self._reset("lstm_alarm", 1)
        sampled = []
        if self.buffer is not None:
            started = perf_counter()
            if self.rounds % self.replay["frequency"] == 0:
                last_alarm = self.detector.alarm.last_alarm if self.detector is not None else None
                sampled = self.buffer.sample(
                    self.replay["batch_size"], round_=self.rounds, mode=self.variant.replay,
                    last_alarm=last_alarm, alpha=self.replay["alpha"], half_life=self.replay["half_life"],
                )
                for record in sampled:
                    self.core.train_observed_reward(
                        record.context, record.action, record.reward, record.action_probability
                    )
                self.replay_records += len(sampled)
            self.buffer.append(Experience(
                self.rounds, np.asarray(context), decision.action, int(reward), decision.action_probability
            ))
            self.replay_seconds += perf_counter() - started
        self.latest = RoundAdaptation(probability, alarm, reset_code, tuple(r.round for r in sampled))
        return losses

    def _reset(self, reason, code):
        for selector in self.selectors:
            selector.reset()
        self.resets.append({"round": self.rounds, "effective_round": self.rounds + 1, "reason": reason})
        return code

    def oracle_signal(self):
        """Receive an offline diagnostic signal after the first new-mapping reward."""
        if self.variant.reset != "oracle" or not self.rounds or self.core._pending_decision is not None:
            raise RuntimeError("Oracle reset is available only after a diagnostic interaction")
        self.latest = replace(self.latest, reset_code=self._reset("known_drift", 2))

    def state_dict(self):
        return {
            "rounds": self.rounds, "replay_records": self.replay_records,
            "alarms": list(self.alarm_rounds), "resets": [event.copy() for event in self.resets],
            "buffer": self.buffer.state_dict() if self.buffer is not None else None,
            "detector": self.detector.state_dict() if self.detector is not None else None,
        }

    def load_state_dict(self, state):
        self.rounds = state["rounds"]
        self.replay_records = state["replay_records"]
        self.alarm_rounds = list(state["alarms"])
        self.resets = [event.copy() for event in state["resets"]]
        for name in ("buffer", "detector"):
            component = getattr(self, name)
            if (component is None) != (state[name] is None):
                raise ValueError(f"Checkpoint {name} does not match the variant")
            if component is not None:
                component.load_state_dict(state[name])
        if self.buffer is not None and self.buffer.latest_round != self.rounds:
            raise ValueError("Checkpoint replay and interaction rounds disagree")
        if self.detector is not None and self.detector.alarm.round != self.rounds:
            raise ValueError("Checkpoint detector and interaction rounds disagree")
