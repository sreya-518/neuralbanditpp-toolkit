"""Reusable adapter for the routing extension with one selected-feedback update."""
import numpy as np
from final_work.routing.common import CostAwareNB1, bounded_reward


class CostAwareRouter:
    """Train from context, then observe only the action taken and its measured cost."""

    def __init__(self, n_features, n_actions, *, cost_cap, penalty, seed=0,
                 hidden_size=25, learning_rate=.01, epsilon=.1,
                 beta=4., uniform_fraction=.25, prior_mean=.5, prior_count=1.):
        if not (np.isfinite(cost_cap) and cost_cap > 0 and np.isfinite(penalty) and penalty >= 0):
            raise ValueError("A positive cost cap and nonnegative penalty are required")
        if not (np.isfinite(beta) and beta >= 0 and 0 < uniform_fraction <= 1 and
                0 <= prior_mean <= 1 and np.isfinite(prior_count) and prior_count > 0 and 0 < epsilon <= 1):
            raise ValueError("Invalid exploration settings")
        self.cost_cap = float(cost_cap)
        self.penalty = float(penalty)
        self.policy = CostAwareNB1(
            n_features, n_actions, seed=seed, hidden_size=hidden_size,
            learning_rate=learning_rate, epsilon=epsilon,
            cost_settings=dict(beta=beta, uniform_fraction=uniform_fraction,
                               prior_mean_clipped_cost=prior_mean, prior_count=prior_count))
        self._pending = None

    def select(self, context):
        """Sample an action for online training and return its selection probability."""
        if self._pending is not None:
            raise RuntimeError("Observe the previous action before requesting another")
        x = np.asarray(context, dtype=float).copy()
        action, probability = self.policy.select(x)
        self._pending = (x, action, probability)
        return action, probability

    def observe(self, numeric_match, historical_cost_usd):
        """Consume a single action's observed outcome and return its bounded reward."""
        if self._pending is None:
            raise RuntimeError("Select an action before observing its feedback")
        if np.ndim(numeric_match) or np.ndim(historical_cost_usd):
            raise ValueError("Feedback must be scalar for the selected action")
        x, action, propensity = self._pending
        reward = float(bounded_reward(numeric_match, historical_cost_usd,
                                      self.penalty, self.cost_cap))
        self.policy.update(x, action, reward, propensity)
        self.policy.observe_selected_cost(action, min(historical_cost_usd / self.cost_cap, 1.))
        self._pending = None
        return reward

    def recommend(self, context):
        """Choose a frozen greedy action for a new context without updating state."""
        return int(np.argmax(self.policy.predict(context)))
