"""Frozen, causal LSTM and a reusable alarm state machine."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch import nn


def feature_names(n_actions):
    return [*(f"action_{action}" for action in range(n_actions)),
            "predicted_reward", "reward", "reward_minus_prediction"]


def observation(n_actions, action, prediction, reward):
    features = np.zeros(n_actions + 3, dtype=np.float32)
    features[action] = 1
    features[-3:] = (prediction, reward, reward - prediction)
    return features


class DriftLSTM(nn.Module):
    def __init__(self, input_dim, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, sequence, state=None):
        outputs, state = self.lstm(sequence, state)
        return self.head(outputs).squeeze(-1), state


class Alarm:
    def __init__(self, *, threshold, consecutive, cooldown, rearm_below, rearm_rounds):
        if not 0 <= rearm_below < threshold <= 1:
            raise ValueError("Alarm requires 0 <= rearm_below < threshold <= 1")
        for name, value, minimum in (
            ("consecutive", consecutive, 1), ("cooldown", cooldown, 0), ("rearm_rounds", rearm_rounds, 1)
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"Invalid alarm setting: {name}")
        self.threshold = threshold
        self.consecutive = consecutive
        self.cooldown = cooldown
        self.rearm_below = rearm_below
        self.rearm_rounds = rearm_rounds
        self.armed = True
        self.high = 0
        self.low = 0
        self.round = 0
        self.last_alarm = None

    def observe(self, round_, probability):
        if round_ != self.round + 1 or not 0 <= probability <= 1:
            raise ValueError("Expected the next round and a finite drift probability in [0, 1]")
        self.round = round_
        if self.armed:
            self.high = self.high + 1 if probability > self.threshold else 0
            if self.high == self.consecutive:
                self.last_alarm = round_
                self.armed = False
                self.high = self.low = 0
                return True
        else:
            self.low = self.low + 1 if probability <= self.rearm_below else 0
            if self.low >= self.rearm_rounds and round_ - self.last_alarm >= self.cooldown:
                self.armed = True
                self.low = 0
        return False

    def state_dict(self):
        return {key: getattr(self, key) for key in ("round", "armed", "high", "low", "last_alarm")}

    def load_state_dict(self, state):
        round_, last = state["round"], state["last_alarm"]
        if round_ < 0 or (last is not None and not 1 <= last <= round_):
            raise ValueError("Invalid alarm checkpoint")
        for key in self.state_dict():
            setattr(self, key, state[key])


def read_detector(path, expected_sha256=None):
    payload = Path(path).read_bytes()
    digest = sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Frozen detector SHA-256 differs from the configured version")
    bundle = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if bundle.get("version") != 1 or bundle.get("normalization") != "identity":
        raise ValueError("Unsupported detector artifact")
    return bundle, digest


class OnlineDriftDetector:
    def __init__(self, bundle, digest, n_actions, alarm_settings):
        if bundle["features"] != feature_names(n_actions):
            raise ValueError("Detector feature order does not match the policy actions")
        self.n_actions = n_actions
        self.digest = digest
        self.alarm = Alarm(**alarm_settings)
        state = bundle["model_state"]
        hidden_size = bundle["hidden_size"]
        # LSTMCell uses the same gate layout as the training LSTM. It avoids
        # invoking a full sequence kernel for each single online observation.
        with torch.random.fork_rng(devices=[]):
            self.cell = nn.LSTMCell(n_actions + 3, hidden_size).eval().requires_grad_(False)
            self.head = nn.Linear(hidden_size, 1).eval().requires_grad_(False)
        self.cell.load_state_dict({
            key: state[f"lstm.{key}_l0"] for key in self.cell.state_dict()
        })
        self.head.load_state_dict({key: state[f"head.{key}"] for key in self.head.state_dict()})
        self.hidden = (torch.zeros(hidden_size), torch.zeros(hidden_size))

    @torch.inference_mode()
    def observe(self, round_, action, prediction, reward):
        features = observation(self.n_actions, action, prediction, reward)
        self.hidden = self.cell(torch.from_numpy(features), self.hidden)
        probability = float(self.head(self.hidden[0]).sigmoid().item())
        return probability, self.alarm.observe(round_, probability)

    def state_dict(self):
        return {
            "sha256": self.digest, "hidden": [state.clone() for state in self.hidden],
            "alarm": self.alarm.state_dict(), "settings": {
                key: getattr(self.alarm, key) for key in
                ("threshold", "consecutive", "cooldown", "rearm_below", "rearm_rounds")
            },
        }

    def load_state_dict(self, state):
        expected = self.state_dict()
        if state["sha256"] != self.digest or state["settings"] != expected["settings"]:
            raise ValueError("Checkpoint detector weights or alarm settings differ")
        if len(state["hidden"]) != 2 or any(
            saved.shape != current.shape or not torch.isfinite(saved).all()
            for saved, current in zip(state["hidden"], self.hidden)
        ):
            raise ValueError("Invalid LSTM hidden state")
        self.hidden = tuple(saved.clone() for saved in state["hidden"])
        self.alarm.load_state_dict(state["alarm"])
