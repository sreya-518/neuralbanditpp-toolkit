"""The neural-network committee used by NeuralBandit.

Each committee member m has one small network per action k:
    94 binary inputs -> sigmoid hidden layer (no bias) -> sigmoid output (no bias) = predicted reward.
The paper's committee has 15 members: hidden sizes {1, 5, 25, 50, 100} x learning rates {0.01, 0.1, 1}.

All 15 x 7 networks are stored in two arrays for speed:
    W1: (members, actions, inputs, hidden)    W2: (members, actions, hidden)
Smaller hidden layers are zero-padded to the largest width; `mask` keeps the padding at zero, so
every member behaves exactly like its own network.
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def paper_committee(learning_rates=(0.01, 0.1, 1.0), hidden_sizes=(1, 5, 25, 50, 100)):
    """The paper's 15 committee configurations (hidden size x learning rate)."""
    return [{"hidden_dim": h, "learning_rate": lr} for h in hidden_sizes for lr in learning_rates]


class MLPCommittee:
    def __init__(self, model_configs, input_dim=94, n_actions=7, seed=42):
        if len(model_configs) == 0:
            raise ValueError("At least one model is required.")
        self.configs = [dict(config) for config in model_configs]
        self.n_models = len(self.configs)
        self.n_actions = n_actions

        hidden = np.array([c["hidden_dim"] for c in self.configs])
        self.learning_rates = np.array([c["learning_rate"] for c in self.configs], dtype=np.float64)
        H = int(hidden.max())
        self.mask = (np.arange(H)[None, :] < hidden[:, None]).astype(np.float64)   # (M, H)

        # Each member has its own random generator (seed + 1 + m): used for its initial weights
        # and, later, for drawing actions when it acts.
        self.rngs = [np.random.default_rng(seed + 1 + m) for m in range(self.n_models)]
        self.W1 = np.zeros((self.n_models, n_actions, input_dim, H))
        self.W2 = np.zeros((self.n_models, n_actions, H))
        for m, h in enumerate(hidden):                       # uniform(-0.5, 0.5) init (Algorithm 1)
            self.W1[m, :, :, :h] = self.rngs[m].uniform(-0.5, 0.5, (n_actions, input_dim, h))
            self.W2[m, :, :h] = self.rngs[m].uniform(-0.5, 0.5, (n_actions, h))

    def predict(self, context, model_index):
        """Predicted reward of every action for one committee member."""
        idx = np.flatnonzero(context)                        # inputs are binary and sparse
        val = context[idx].astype(np.float64)
        hidden = sigmoid(np.einsum("i,kih->kh", val, self.W1[model_index][:, idx, :]))
        return sigmoid(np.einsum("kh,kh->k", hidden, self.W2[model_index]))

    def gradient(self, context, action, reward, p):
        """Importance-weighted loss and gradient (paper Eq. 1) for the played action's network, in every member.

        Loss: 0.5 * (prediction - reward)^2 / p, where p is the probability of the played action.
        Only the active input rows (idx) have a nonzero gradient, so only they are returned.
        """
        idx = np.flatnonzero(context)
        val = context[idx].astype(np.float64)
        W1a = self.W1[:, action, idx, :]                                     # (M, active, H)
        h = sigmoid(np.einsum("i,mih->mh", val, W1a))                        # (M, H)
        prediction = sigmoid(np.einsum("mh,mh->m", h, self.W2[:, action]))   # (M,)
        weighted_loss = 0.5 * (prediction - reward) ** 2 / p
        d_out = (prediction - reward) * prediction * (1 - prediction) / p    # (M,)
        grad_W2 = d_out[:, None] * h * self.mask                             # (M, H)
        d_hidden = d_out[:, None] * self.W2[:, action] * h * (1 - h)         # (M, H)
        grad_W1 = val[None, :, None] * d_hidden[:, None, :]                  # (M, active, H)
        return idx, W1a, grad_W1, grad_W2, weighted_loss
