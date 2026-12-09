import unittest
import numpy as np
from neuralbandit_plus import CostAwareRouter
from final_work.routing.common import CostAwareNB1, bounded_reward, state_hash


class AdapterTests(unittest.TestCase):
    def test_identical_to_experiment_selected_updates(self):
        params = dict(cost_cap=.01, penalty=.25, seed=42)
        adapter = CostAwareRouter(3, 4, **params)
        reference = CostAwareNB1(3, 4, seed=42, hidden_size=25, learning_rate=.01, epsilon=.1,
                                  cost_settings=dict(beta=4., uniform_fraction=.25,
                                  prior_mean_clipped_cost=.5, prior_count=1.))
        for i, x in enumerate(np.random.default_rng(1).normal(size=(32, 3))):
            action, p = reference.select(x)
            self.assertEqual(adapter.select(x), (action, p))
            c = (i + 1) / 1000
            r = bounded_reward(i % 2, c, .25, .01)
            reference.update(x, action, r, p)
            reference.observe_selected_cost(action, min(c/.01, 1.))
            self.assertAlmostEqual(adapter.observe(i % 2, c), r)
        self.assertEqual(state_hash(adapter.policy), state_hash(reference))

    def test_failed_feedback_can_be_retried(self):
        adapter = CostAwareRouter(2, 2, cost_cap=1, penalty=.25)
        x = np.ones(2)
        adapter.select(x)
        with self.assertRaises(ValueError):
            adapter.observe(1, -1.)
        self.assertAlmostEqual(adapter.observe(1, 0.), 1)
        with self.assertRaises(RuntimeError):
            adapter.observe(1, 0.)
        first = state_hash(adapter.policy)
        adapter.recommend(x)
        self.assertEqual(state_hash(adapter.policy), first)


if __name__ == '__main__':
    unittest.main()
