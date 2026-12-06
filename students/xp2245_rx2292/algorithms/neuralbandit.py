"""NeuralBandit1, 2 and 3 (Allesiardo, Feraud & Bouneffouf, ICONIP 2014).

NeuralBandit2 takes an `optimizer` and a learning-rate `schedule`:
    NeuralBandit2(configs)                                   -> the paper's method (plain SGD)
    NeuralBandit2(configs, optimizer=AdamW(weight_decay=0))  -> our extension (Adam)
Everything else (committee, exploration, importance-weighted loss and gradient, EXP3) is the same in both.
"""
import numpy as np

from exploration.exp3 import EXP3, exploration_probabilities
from models.mlp_committee import MLPCommittee, sigmoid
from optimization.optimizers import SGD
from optimization.schedules import ConstantLR


class NeuralBandit2(MLPCommittee):
    """Committee of NeuralBandit1 models; one EXP3 picks which member acts (Algorithm 2).

    Each round: EXP3 picks member m; m's networks score the 7 actions; the played action is drawn
    with gamma-greedy probabilities; then the played action's network is updated in EVERY member
    with the importance-weighted update, and EXP3 is updated with the reward.

    greedy_only=True is the "greedy-only update": the networks are updated only on rounds where the
    played action was the greedy one, and exploration rounds are skipped (no importance weighting).
    This is the literal reading of the paper's update equation (indicator on the greedy action k_hat).
    We use it as a diagnostic, not as our method (see notebooks/03_mechanism.ipynb).
    """

    def __init__(self, model_configs, input_dim=94, n_actions=7, gamma=0.005, gamma_model=0.1, seed=42,
                 optimizer=None, schedule=None, greedy_only=False):
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1].")
        super().__init__(model_configs, input_dim=input_dim, n_actions=n_actions, seed=seed)
        self.gamma = gamma
        self.selector = EXP3(n_models=self.n_models, gamma=gamma_model, seed=seed)
        self.optimizer = optimizer if optimizer is not None else SGD()
        self.schedule = schedule if schedule is not None else ConstantLR()
        self.optimizer.setup(self)
        self.greedy_only = greedy_only
        self.t = 0

    def select_action(self, context):
        model_index, model_probability = self.selector.select_model()
        greedy_action = int(np.argmax(self.predict(context, model_index)))
        probabilities = exploration_probabilities(greedy_action, self.n_actions, self.gamma)
        action = int(self.rngs[model_index].choice(self.n_actions, p=probabilities))
        info = {"model_index": model_index, "model_probability": model_probability,
                "action_probability": float(probabilities[action])}   # probabilities BEFORE any update
        return action, info

    def update(self, context, action, reward, info):
        p = info["action_probability"]
        if not 0 < p <= 1:
            raise ValueError("Action probability must be in (0, 1].")

        exploration_round = p < 0.5           # the played action was not the greedy one
        weighted_loss = 0.0
        if not (self.greedy_only and exploration_round):
            # Importance-weighted update: loss and gradient of the played action's network (in every member) ...
            idx, W1a, grad_W1, grad_W2, weighted_loss = self.gradient(context, action, reward, p)
            # ... then the optimizer step with the scheduled learning rate.
            lr = self.learning_rates * self.schedule.multiplier(self.t)
            self.optimizer.step(self, action, idx, W1a, grad_W1, grad_W2, lr)

        # Only the member that acted gets an EXP3 update (Eq. 3).
        self.selector.update(model_index=info["model_index"], reward=reward,
                             model_probability=info["model_probability"])
        if not (self.greedy_only and exploration_round):
            if self.schedule.observe(self.t, reward) and self.optimizer.reset_on_restart:
                self.optimizer.reset()
        self.t += 1
        return weighted_loss


class NeuralBandit3(NeuralBandit2):
    """Same committee and update, but one EXP3 per action (Algorithm 3).

    For each action k, EXP3_k picks the member that scores k. After the round, every EXP3 is
    updated with the observed reward ("update of each EXP3 weight vector", Eq. 3).
    """

    def __init__(self, model_configs, input_dim=94, n_actions=7, gamma=0.005, gamma_model=0.1, seed=42):
        super().__init__(model_configs, input_dim=input_dim, n_actions=n_actions,
                         gamma=gamma, gamma_model=gamma_model, seed=seed)
        self.selectors = [EXP3(n_models=self.n_models, gamma=gamma_model, seed=seed + 1000 + k)
                          for k in range(n_actions)]
        self.action_rng = np.random.default_rng(seed + 2000)

    def select_action(self, context):
        idx = np.flatnonzero(context)
        val = context[idx].astype(np.float64)
        models, model_probabilities, scores = [], [], np.zeros(self.n_actions)
        for k, selector in enumerate(self.selectors):            # EXP3_k chooses who scores action k
            m, p = selector.select_model()
            hidden = sigmoid(val @ self.W1[m, k, idx, :])
            scores[k] = sigmoid(hidden @ self.W2[m, k])           # s_t^k = N^{m_t^k, k}(x_t)
            models.append(m)
            model_probabilities.append(p)
        probabilities = exploration_probabilities(int(np.argmax(scores)), self.n_actions, self.gamma)
        action = int(self.action_rng.choice(self.n_actions, p=probabilities))
        return action, {"models": models, "model_probabilities": model_probabilities,
                        "action_probability": float(probabilities[action])}

    def update(self, context, action, reward, info):
        # NeuralBandit2's update: network update + the played action's EXP3 ...
        self.selector = self.selectors[action]
        weighted_loss = super().update(context, action, reward, {
            "model_index": info["models"][action],
            "model_probability": info["model_probabilities"][action],
            "action_probability": info["action_probability"]})
        # ... and every other EXP3 with the same reward.
        for k, selector in enumerate(self.selectors):
            if k != action:
                selector.update(model_index=info["models"][k], reward=reward,
                                model_probability=info["model_probabilities"][k])
        return weighted_loss


class NeuralBandit1Parallel(MLPCommittee):
    """NeuralBandit1 (Algorithm 1) is a single model. The paper reports no NeuralBandit1 results or
    configuration, so we run all 15 committee configurations as 15 independent NeuralBandit1 agents
    side by side on the same data stream (plain SGD, as in the paper)."""

    def __init__(self, model_configs, input_dim=94, n_actions=7, gamma=0.005, seed=42):
        super().__init__(model_configs, input_dim=input_dim, n_actions=n_actions, seed=seed)
        self.gamma = gamma

    def select_actions(self, context):
        idx = np.flatnonzero(context)
        val = context[idx].astype(np.float64)
        hidden = sigmoid(np.einsum("i,mkih->mkh", val, self.W1[:, :, idx, :]))
        predictions = sigmoid(np.einsum("mkh,mkh->mk", hidden, self.W2))       # (models, actions)
        greedy = predictions.argmax(axis=1)
        actions = np.zeros(self.n_models, dtype=np.int64)
        action_probabilities = np.zeros(self.n_models)
        for m in range(self.n_models):                                           # each agent explores on its own
            p = exploration_probabilities(greedy[m], self.n_actions, self.gamma)
            actions[m] = self.rngs[m].choice(self.n_actions, p=p)
            action_probabilities[m] = p[actions[m]]
        return actions, action_probabilities

    def update_all(self, context, actions, rewards, action_probabilities):
        """Importance-weighted update for each agent: its own played action's network, its own reward and probability."""
        idx = np.flatnonzero(context)
        val = context[idx].astype(np.float64)
        rows = np.arange(self.n_models)
        W1a = self.W1[rows[:, None], actions[:, None], idx[None, :], :]          # (models, active, hidden)
        W2a = self.W2[rows, actions]                                             # (models, hidden)
        h = sigmoid(np.einsum("i,mih->mh", val, W1a))
        prediction = sigmoid(np.einsum("mh,mh->m", h, W2a))
        d_out = (prediction - rewards) * prediction * (1 - prediction) / action_probabilities
        grad_W2 = d_out[:, None] * h * self.mask
        grad_W1 = val[None, :, None] * (d_out[:, None] * W2a * h * (1 - h))[:, None, :]
        lr = self.learning_rates
        self.W1[rows[:, None], actions[:, None], idx[None, :], :] = W1a - lr[:, None, None] * grad_W1
        self.W2[rows, actions] = W2a - lr[:, None] * grad_W2
