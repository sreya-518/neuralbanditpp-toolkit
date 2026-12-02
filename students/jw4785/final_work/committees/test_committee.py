import unittest
import numpy as np
from committee import NeuralCommittee


class CommitteeTests(unittest.TestCase):
    def committee(self, family):
        return NeuralCommittee(family, 3, 3, [(2, .01), (3, .1)], .1, .05, 17)

    def test_selected_feedback_updates_only_the_played_action(self):
        x = np.array([1., .4, -.3])
        for family in ('NB2', 'NB3'):
            agent = self.committee(family)
            old = [m.W1.copy() for m in agent.networks]
            action, propensity = agent.select(x)
            self.assertTrue(np.isclose(propensity, .05/3) or np.isclose(propensity, 1-.05+.05/3))
            agent.update(x, action, 1., propensity)
            for member, previous in zip(agent.networks, old):
                others = np.arange(3) != action
                np.testing.assert_array_equal(member.W1[others], previous[others])
                self.assertFalse(np.array_equal(member.W1[action], previous[action]))
            self.assertTrue(np.all(np.count_nonzero(agent.log_weights, axis=1) == 1))

    def test_frozen_policy_has_no_sampling_or_updates(self):
        from copy import deepcopy
        for family in ('NB2', 'NB3'):
            agent = self.committee(family)
            xs = np.ones((6, 3))
            state = deepcopy(agent.rng.bit_generator.state)
            np.testing.assert_equal(agent.frozen_actions(xs), agent.frozen_actions(xs))
            self.assertEqual(state, agent.rng.bit_generator.state)
            self.assertTrue(np.all(agent.log_weights == 0))

    def test_feedback_requires_the_selected_action(self):
        x = np.ones(3)
        agent = self.committee('NB2')
        action, p = agent.select(x)
        with self.assertRaises(ValueError):
            agent.update(x, (action + 1) % 3, 1., p)
        with self.assertRaises(RuntimeError):
            agent.select(x)


if __name__ == '__main__':
    unittest.main()
