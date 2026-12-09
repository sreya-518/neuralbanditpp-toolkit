"""Synthetic checks independent of all real held-out outcomes."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from common import (CostAwareNB1, NeuralBandit1, optimal_validation_mixture,
                    train_policy, state_hash)

SETTINGS = dict(beta=4., uniform_fraction=.25, prior_count=1., prior_mean_clipped_cost=.5)


def make(seed=0):
    return CostAwareNB1(3, 4, seed=seed, cost_settings=SETTINGS, epsilon=.1)


class Tests(unittest.TestCase):
    def test_compact_cache_fallback_and_id_guard(self):
        import evaluate
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            rows = [dict(sample_id='q1'), dict(sample_id='q2')]
            y = np.array([[1,0],[0,1]], dtype=np.uint8)
            c = np.array([[.1,.2],[.3,.4]])
            np.savez(directory/'test_scores_only.npz', ids=['q1','q2'], models=['a','b'],
                     matches=y, costs=c)
            with patch.object(evaluate, 'STAGE1', directory), patch.object(evaluate, 'RESULTS', directory):
                compact_y, compact_c = evaluate.load_scores(rows, ['a','b'])
                np.testing.assert_array_equal(compact_y, y)
                np.testing.assert_array_equal(compact_c, c)
                with self.assertRaises(ValueError):
                    evaluate.load_scores(rows[::-1], ['a','b'])

    def test_uniform_prior_floor_and_greedy_policy(self):
        agent, original = make(), NeuralBandit1(3,4,seed=0,epsilon=.1)
        x = np.array([.1,.2,1.])
        np.testing.assert_allclose(agent.probabilities(x), original.probabilities(x))
        before = agent.probabilities(x, explore=False)
        for _ in range(100):
            agent.observe_selected_cost(0,1.)
            agent.observe_selected_cost(1,0.)
        p = agent.probabilities(x)
        explore = (p - .9*before)/.1
        self.assertGreater(explore[1], explore[0])
        self.assertGreaterEqual(p.min(), .1*.25/4)
        self.assertAlmostEqual(p.sum(),1)
        np.testing.assert_equal(before,agent.probabilities(x, explore=False))

    def test_unchosen_costs_and_outcomes_cannot_affect_training(self):
        # Record a control run; for its unselected arms flip every outcome and
        # change every price. Under the same seed every interaction must repeat.
        class Recorder(CostAwareNB1):
            def update(self,x,action,reward,propensity):
                self.actions.append(action)
                super().update(x,action,reward,propensity)

        def new_agent():
            a = Recorder(3,4,seed=4,cost_settings=SETTINGS)
            a.actions = []
            return a
        n=70
        gen=np.random.default_rng(37)
        ds=dict(ids=[f'q{i}' for i in range(n)], X=gen.normal(size=(n,3)),
                matches=gen.integers(2,size=(n,4)),costs=gen.random((n,4)))
        a,b=new_agent(),new_agent()
        train_policy(a,ds,.25,1.,4)
        order=np.random.default_rng(10004).permutation(n)
        other=np.ones((n,4),dtype=bool)
        other[order,a.actions]=False
        ds['matches'][other] = 1-ds['matches'][other]
        ds['costs'][other] += 15
        train_policy(b,ds,.25,1.,4)
        self.assertEqual(a.actions,b.actions)
        self.assertEqual(state_hash(a),state_hash(b))

    def test_budget_mixtures(self):
        costs = [2,3,6,11]
        matches = [.1,.3,.3,.7]
        w,feasible = optimal_validation_mixture(costs, matches, 7)
        self.assertTrue(feasible)
        np.testing.assert_allclose(w,[0,.5,0,.5])
        w,feasible = optimal_validation_mixture(costs, matches, 1)
        self.assertFalse(feasible)
        np.testing.assert_equal(w,[1,0,0,0])


if __name__ == '__main__':
    unittest.main()
