"""Implementation checks independent of RouterBench and held-out data."""

import unittest
import numpy as np

from neuralbandit.agents import NeuralBandit1, RandomPolicy, FixedPolicy, FixedMixture, LinUCB


class NeuralBanditTests(unittest.TestCase):
    def test_selected_gradient_matches_finite_difference(self):
        model = NeuralBandit1(3, 2, hidden_size=3, learning_rate=0.03, seed=17)
        x = np.array([0.3, -0.5, 0.8])
        action, reward, propensity = 1, 0.8, 0.25
        old = model.state_dict()
        numerical = {}
        h = 1e-6
        for name in ("W1", "W2"):
            weights = getattr(model, name)
            numerical[name] = np.empty_like(weights[action])
            for index in np.ndindex(weights[action].shape):
                full_index = (action,) + index
                value = weights[full_index]
                weights[full_index] = value + h
                plus = 0.5 * (model.predict(x)[action] - reward) ** 2
                weights[full_index] = value - h
                minus = 0.5 * (model.predict(x)[action] - reward) ** 2
                weights[full_index] = value
                numerical[name][index] = (plus - minus) / (2 * h)
        model.update(x, action, reward, propensity)
        for name in ("W1", "W2"):
            inferred_gradient = (old[name][action] - getattr(model, name)[action]) * propensity / model.learning_rate
            np.testing.assert_allclose(inferred_gradient, numerical[name], rtol=1e-5, atol=1e-9)

    def test_inverse_propensity_and_unselected_weights(self):
        first = NeuralBandit1(2, 3, hidden_size=4, seed=4)
        second = NeuralBandit1(2, 3, hidden_size=4, seed=4)
        old = first.state_dict()
        first.update([1, -0.2], 1, 1.0, 0.5)
        second.update([1, -0.2], 1, 1.0, 0.25)
        for name in ("W1", "W2"):
            np.testing.assert_allclose(
                getattr(second, name)[1] - old[name][1],
                2 * (getattr(first, name)[1] - old[name][1]), atol=1e-15,
            )
            np.testing.assert_array_equal(getattr(first, name)[[0, 2]], old[name][[0, 2]])
            np.testing.assert_array_equal(getattr(second, name)[[0, 2]], old[name][[0, 2]])

    def test_probability_floor_normalization_ties_and_selection(self):
        model = NeuralBandit1(2, 4, epsilon=0.2, seed=7)
        model.W1.fill(0)
        model.W2.fill(0)
        expected = np.array([0.85, 0.05, 0.05, 0.05])
        np.testing.assert_allclose(model.probabilities([0, 0]), expected)
        self.assertAlmostEqual(model.probabilities([0, 0]).sum(), 1)
        self.assertTrue(np.all(model.probabilities([0, 0]) >= 0.2 / 4))
        for _ in range(100):
            action, propensity = model.select([0, 0])
            self.assertAlmostEqual(propensity, expected[action])
        np.testing.assert_array_equal(model.probabilities([0, 0], explore=False), [1, 0, 0, 0])
        self.assertEqual(model.select([0, 0], explore=False), (0, 1.0))

    def test_contextual_reward_learnability_fixed_seeds(self):
        # Distinct contexts have opposite optimal arms; a fixed policy is 50%.
        contexts = np.array([[1.0, -1.0], [-1.0, 1.0]])
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                model = NeuralBandit1(2, 2, hidden_size=5, learning_rate=0.1, epsilon=0.1, seed=seed)
                for step in range(5000):
                    target = step % 2
                    x = contexts[target]
                    action, propensity = model.select(x)
                    model.update(x, action, float(action == target), propensity)
                predictions = [model.select(x, explore=False)[0] for x in contexts]
                self.assertEqual(predictions, [0, 1])
                self.assertTrue(np.isfinite(model.W1).all())
                self.assertTrue(np.isfinite(model.W2).all())

    def test_state_is_detached_and_invalid_feedback_rejected(self):
        model = NeuralBandit1(2, 2)
        old_value = model.W1[0, 0, 0]
        state = model.state_dict()
        state["W1"][0, 0, 0] = 999
        self.assertEqual(model.W1[0, 0, 0], old_value)
        with self.assertRaises(ValueError):
            model.update([1, 0], 0, 1, 0)
        with self.assertRaises(ValueError):
            model.update([1, 0], 0, 1.01, 0.5)
        with self.assertRaises(ValueError):
            model.predict([np.nan, 0])


class BaselineTests(unittest.TestCase):
    def test_baseline_probabilities_and_selected_propensity(self):
        policies = [RandomPolicy(3, seed=2), FixedPolicy(3, 1), FixedMixture([0.2, 0.3, 0.5], seed=2)]
        expectations = [np.full(3, 1 / 3), np.array([0, 1, 0]), np.array([0.2, 0.3, 0.5])]
        for policy, expected in zip(policies, expectations):
            for explore in (True, False):
                np.testing.assert_allclose(policy.probabilities(None, explore=explore), expected)
                for _ in range(20):
                    action, propensity = policy.select(None, explore=explore)
                    self.assertAlmostEqual(propensity, expected[action])

    def test_linucb_matches_batch_ridge_and_updates_only_selected_action(self):
        model = LinUCB(3, 2, alpha=0.5)
        observations = [(np.array([1.0, 0, 0.2]), 1.0), (np.array([0.5, -1, 0]), 0.0), (np.array([0, 0.3, 1]), 0.7)]
        A = np.eye(3)
        b = np.zeros(3)
        for x, reward in observations:
            model.update(x, 1, reward, 1.0)
            A += np.outer(x, x)
            b += reward * x
        np.testing.assert_allclose(model.A_inv[1], np.linalg.inv(A), atol=1e-14)
        np.testing.assert_array_equal(model.A_inv[0], np.eye(3))
        np.testing.assert_array_equal(model.b[0], np.zeros(3))
        x = np.array([0.1, 0.2, 0.3])
        self.assertAlmostEqual(model.predict(x)[1], x @ np.linalg.solve(A, b))
        expected = np.array([0.0, x @ np.linalg.solve(A, b)]) + 0.5 * np.sqrt([x @ x, x @ np.linalg.solve(A, x)])
        self.assertEqual(model.select(x)[0], int(np.argmax(expected)))
        self.assertEqual(model.select(x)[1], 1.0)


if __name__ == "__main__":
    unittest.main()
