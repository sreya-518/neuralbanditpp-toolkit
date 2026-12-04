import torch
import torch.nn as nn


class RewardNetwork(nn.Module):
    """
    Single-hidden-layer neural network for
    estimating the reward of an arm.
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()

        self.hidden = nn.Linear(
            input_dim, hidden_dim, bias=False
        )

        self.output = nn.Linear(
            hidden_dim, 1, bias=False
        )

        self.initialize_weights()

    def initialize_weights(self):
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -0.5, 0.5)

    def forward(self, context):
        hidden = torch.sigmoid(self.hidden(context))
        reward = torch.sigmoid(self.output(hidden))

        return reward.squeeze(-1)
