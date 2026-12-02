"""NeuralBandit2 and NeuralBandit3 with any subset of the three improvements, for the ablation of issue #8.

    shared  one hidden layer shared by all actions   (improvement/shared_committee/shared_hidden.py, issue #2)
    bce     logit output, binary cross-entropy loss  (improvement/logit_bce/logit_bce.py, issue #3)
    adamw   AdamW instead of SGD                     (improvement/adamw/adamw_bandit.py, issue #4)

With every switch off this is reproduce/bandits.NeuralBandit, and with one switch on it is that improvement's own
class: the initial weights are drawn in the same order and every update is computed the same way, so a seed gives
the same weights, start position and results as those runs. Rows 1, 2, 3 and 8 of issue #8 therefore reuse their
existing results, and only the combinations need new runs.

Two cases are not covered by the single improvements:
- shared + adamw: the hidden layer W1 is shared by all actions and updated at every step, so it has one AdamW state;
  each action's output weights v[k] keep their own state, as in the AdamW-only version.
- bce + adamw: AdamW is applied to the binary cross-entropy gradient sigmoid(z) - r, with the same AdamW settings.
"""
import numpy as np

from improvement.adamw.adamw import AdamW
from improvement.adamw.adamw_bandit import ADAMW_LRS
from reproduce import bandits
from reproduce.bandits import EXP3, MODELS, SIZES, sigmoid

WEIGHT_DECAY = 1e-4  # AdamW weight decay, as in improvement/adamw


class AblationCommittee:
    """One MLP per action and model (shared=False, as in the paper) or one MLP per model whose K C hidden units
    feed all K outputs (shared=True). No biases, weights from U(-0.5, 0.5), sigmoid hidden units.
    The hidden units of all models sit side by side: W1 is (D, K, S), or (D, S) when shared, and v is (K, S)."""

    def __init__(self, K, D, rng, shared, bce, adamw):
        self.shared, self.bce, self.adamw = shared, bce, adamw
        sizes = np.array([c for c, _ in MODELS]) * (K if shared else 1)  # hidden units of each model
        self.start = np.concatenate([[0], np.cumsum(sizes)[:-1]])  # first hidden unit of each model
        self.unit_model = np.repeat(np.arange(len(MODELS)), sizes)  # model owning each hidden unit
        lrs = np.tile(ADAMW_LRS, len(SIZES)) if adamw else [lr for _, lr in MODELS]
        self.unit_lr = np.repeat(lrs, sizes)  # its learning rate
        self.W1 = rng.uniform(-0.5, 0.5, (D, sizes.sum()) if shared else (D, K, sizes.sum()))
        self.v = rng.uniform(-0.5, 0.5, (K, sizes.sum()))
        if adamw:
            self.v_opt = [AdamW(self.v[k], WEIGHT_DECAY) for k in range(K)]
            if shared:
                self.W1_opt = AdamW(self.W1, WEIGHT_DECAY)
                self.W1_grad = np.zeros_like(self.W1)
            else:
                self.W1_opt = [AdamW(self.W1[:, k], WEIGHT_DECAY) for k in range(K)]
                self.W1_grad = np.zeros_like(self.W1[:, 0])

    def forward(self, x):
        """Scores of all networks, shape (K, M): the logits z with bce, sigmoid(z) without."""
        self.h = sigmoid(self.W1[x].sum(0))  # (S,) when shared, else (K, S)
        self.z = np.add.reduceat(self.h * self.v, self.start, axis=1)
        return self.z if self.bce else sigmoid(self.z)

    def update(self, x, k, r, weight):
        """One step on action k's output in every model, with the loss gradient scaled by weight."""
        h = self.h if self.shared else self.h[k]
        if self.bce:
            g = sigmoid(self.z[k]) - r  # d/dz of the binary cross-entropy
        else:
            o = sigmoid(self.z[k])
            g = (o - r) * o * (1 - o)  # d/dz of (r - o)^2 / 2
        g = g[self.unit_model] * weight  # repeated for each hidden unit of the model
        g_hid = g * self.v[k] * h * (1 - h)  # gradient at the hidden units' inputs
        if not self.adamw:
            if self.shared:
                self.W1[x] -= self.unit_lr * g_hid
            else:
                self.W1[x, k] -= self.unit_lr * g_hid
            self.v[k] -= self.unit_lr * g * h
            return
        # As in improvement/adamw: inactive input rows get a zero gradient but still receive momentum and decay.
        self.W1_grad.fill(0)
        self.W1_grad[x] = g_hid
        if self.shared:
            self.W1_opt.step(self.W1, self.W1_grad, self.unit_lr)
        else:
            self.W1_opt[k].step(self.W1[:, k], self.W1_grad, self.unit_lr)
        self.v_opt[k].step(self.v[k], g * h, self.unit_lr)


class AblationNeuralBandit(bandits.NeuralBandit):
    """bandits.NeuralBandit (NB2 if per_action=False, NB3 if per_action=True) built on AblationCommittee."""

    def __init__(self, K, D, rng, per_action, shared, bce, adamw, gamma=0.005, gamma_model=0.1):
        self.K, self.rng, self.gamma = K, rng, gamma
        self.net = AblationCommittee(K, D, rng, shared, bce, adamw)
        self.exp3 = EXP3(K if per_action else 1, len(MODELS), gamma_model, rng)
