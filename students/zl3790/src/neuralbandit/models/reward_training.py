"""Training on one observed (context, action, reward, propensity) record."""

import math
from numbers import Integral, Real

import torch


def validate_reward(reward):
    if not isinstance(reward, Real) or not math.isfinite(reward) or reward not in (0, 1):
        raise ValueError("Reward must be the observed binary value 0 or 1")


def validate_replay(algorithm, action, reward, probability):
    if algorithm._pending_decision is not None:
        raise RuntimeError("Complete the current online decision before replay")
    if not isinstance(action, Integral) or isinstance(action, bool) or not 0 <= action < algorithm.n_actions:
        raise ValueError("Observed action is out of range")
    validate_reward(reward)
    if not isinstance(probability, Real) or not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError("Observed action probability must lie in (0, 1]")


def train_reward_networks(context, reward, probability, networks):
    """Check all gradients before stepping the played-action optimizers."""
    losses = []
    optimizers = []
    for model, optimizer in networks:
        optimizer.zero_grad(set_to_none=True)
        prediction = model(context).squeeze()
        loss = .5 * (prediction - float(reward)).square() / probability
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Weighted loss is not finite")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all().item()
               for p in model.parameters()):
            raise FloatingPointError("Gradient is not finite")
        losses.append(float(loss.detach()))
        optimizers.append(optimizer)
    for optimizer in optimizers:
        optimizer.step()
    return tuple(losses)
