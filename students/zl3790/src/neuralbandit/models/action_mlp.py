"""A configurable, independent reward network for one bandit action.

This module defines architecture, initialization, and forward computation only.
Algorithms own action selection, feedback handling, loss, and SGD optimizers.
"""

from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import nn

from configs.stationary import CONFIG


class ActionMLP(nn.Module):
    """Single-hidden-layer sigmoid network: input_dim -> hidden_width -> 1.

    Every instance owns separate parameters. Candidate configurations can use
    different hidden widths while sharing this class definition. Learning rate
    belongs to the algorithm's optimizer and does not change this architecture.

    Defaults come from the shared configuration. Explicit arguments allow each
    algorithm to construct its own models without modifying global settings.
    """

    def __init__(
        self,
        input_dim: int = CONFIG["data"]["context_dim"],
        hidden_width: int = CONFIG["nb1"]["hidden_width"],
        *,
        bias: bool = CONFIG["neural"]["bias"],
        activation: str = CONFIG["neural"]["activation"],
        initialization: str = CONFIG["neural"]["initialization"]["distribution"],
        init_low: float = CONFIG["neural"]["initialization"]["low"],
        init_high: float = CONFIG["neural"]["initialization"]["high"],
    ) -> None:
        super().__init__()
        for name, value in (("input_dim", input_dim), ("hidden_width", hidden_width)):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(bias, bool):
            raise ValueError("bias must be a boolean")
        # Other activations and initializers are outside this reproduction.
        if activation != "sigmoid":
            raise ValueError("Only sigmoid activation is supported for this reproduction")
        if initialization != "uniform":
            raise ValueError("Only uniform initialization is supported for this reproduction")
        if not math.isfinite(init_low) or not math.isfinite(init_high) or init_low >= init_high:
            raise ValueError("Initialization bounds must be finite and satisfy low < high")

        self.input_dim = int(input_dim)
        self.hidden_width = int(hidden_width)
        self.init_low = float(init_low)
        self.init_high = float(init_high)
        self.hidden = nn.Linear(self.input_dim, self.hidden_width, bias=bias)
        self.output = nn.Linear(self.hidden_width, 1, bias=bias)
        self.activation = nn.Sigmoid()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize independent weights with the configured uniform bounds.

        Initialization uses PyTorch's RNG. The algorithm or runner will control
        its seed separately from the data stream's NumPy RNG.
        """
        for layer in (self.hidden, self.output):
            nn.init.uniform_(layer.weight, self.init_low, self.init_high)
            if layer.bias is not None:
                nn.init.uniform_(layer.bias, self.init_low, self.init_high)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """Return sigmoid reward scores while preserving the autograd graph.

        Input: a floating-point tensor of shape (input_dim,) or (batch, input_dim),
        on the same device and with the same dtype as the model parameters.
        Output: shape (1,) or (batch, 1), respectively. Online updates use one
        context at a time; batch support does not change the experiment protocol.
        """
        if context.ndim not in (1, 2) or context.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected context shape ({self.input_dim},) or (batch, {self.input_dim})"
            )
        hidden = self.activation(self.hidden(context))
        return self.activation(self.output(hidden))
