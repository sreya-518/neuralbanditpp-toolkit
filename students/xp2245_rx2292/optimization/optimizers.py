"""Optimizers for the NeuralBandit2 networks (our Track 2 contribution).

Every optimizer gets the gradient of the played action's network in all committee members and
updates the weights in place. SGD with no clipping is exactly the paper's update.
"""
import numpy as np


class SGD:
    """Plain SGD: W <- W - lr * grad (the baseline update).

    clip_norm: optional gradient clipping. Each committee member's gradient (for the played
    action's network) is rescaled so its L2 norm is at most clip_norm. None = no clipping.
    """
    reset_on_restart = False

    def __init__(self, clip_norm=None):
        self.clip_norm = clip_norm

    def setup(self, agent):
        pass

    def reset(self):
        pass

    def step(self, agent, action, idx, W1a, grad_W1, grad_W2, lr):
        if self.clip_norm is not None:
            norm = np.sqrt((grad_W1 ** 2).sum(axis=(1, 2)) + (grad_W2 ** 2).sum(axis=1))   # (M,)
            scale = np.minimum(1.0, self.clip_norm / np.maximum(norm, 1e-12))
            grad_W1 = grad_W1 * scale[:, None, None]
            grad_W2 = grad_W2 * scale[:, None]
        agent.W1[:, action, idx, :] = W1a - lr[:, None, None] * grad_W1
        agent.W2[:, action] -= lr[:, None] * grad_W2


class AdamW:
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2019). weight_decay=0 gives Adam.

    Each committee member and each action network keeps its own first/second-moment estimates
    and step count, because only the played action's network is updated each round.
    The input layer uses a "lazy" update: only the rows of inputs that are active this round
    (12 of 94, inputs are binary) are updated, which is standard for sparse inputs.

    reset_on_restart: if True, the moment estimates are cleared when the schedule restarts.
    """
    def __init__(self, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8, reset_on_restart=False):
        self.weight_decay, self.eps = weight_decay, eps
        self.beta1, self.beta2 = betas
        self.reset_on_restart = reset_on_restart

    def setup(self, agent):
        self.agent = agent
        self.reset()

    def reset(self):
        a = self.agent
        self.m1, self.v1 = np.zeros_like(a.W1), np.zeros_like(a.W1)
        self.m2, self.v2 = np.zeros_like(a.W2), np.zeros_like(a.W2)
        self.steps = np.zeros(a.n_actions, dtype=np.int64)

    def step(self, agent, action, idx, W1a, grad_W1, grad_W2, lr):
        b1, b2, eps, wd = self.beta1, self.beta2, self.eps, self.weight_decay
        self.steps[action] += 1
        bc1, bc2 = 1 - b1 ** self.steps[action], 1 - b2 ** self.steps[action]

        # Input layer (active rows only).
        m = b1 * self.m1[:, action, idx, :] + (1 - b1) * grad_W1
        v = b2 * self.v1[:, action, idx, :] + (1 - b2) * grad_W1 ** 2
        new_W1 = W1a - lr[:, None, None] * (wd * W1a + (m / bc1) / (np.sqrt(v / bc2) + eps))
        self.m1[:, action, idx, :], self.v1[:, action, idx, :] = m, v
        agent.W1[:, action, idx, :] = new_W1 * agent.mask[:, None, :]

        # Output layer.
        W2a = agent.W2[:, action]
        m2 = b1 * self.m2[:, action] + (1 - b1) * grad_W2
        v2 = b2 * self.v2[:, action] + (1 - b2) * grad_W2 ** 2
        self.m2[:, action], self.v2[:, action] = m2, v2
        agent.W2[:, action] = (W2a - lr[:, None] * (wd * W2a + (m2 / bc1) / (np.sqrt(v2 / bc2) + eps))) * agent.mask
