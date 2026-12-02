"""Protocol checks with synthetic data, including unseen-feedback poisoning.

No RouterBench records or held-out outcomes are loaded by these tests.
"""

import tempfile
import unittest
import gzip
import json
from pathlib import Path

import numpy as np

from neuralbandit.agents import NeuralBandit1
from neuralbandit.agents import FixedMixture
from neuralbandit.data import load_router_data
from neuralbandit.environment import CachedBanditEnvironment, bounded_reward
from neuralbandit.experiment import train_one_pass, evaluate_frozen, state_hash
from neuralbandit.features import QuestionFeatures


class EnvironmentTests(unittest.TestCase):
    def make_env(self, **overrides):
        args = dict(X=np.array([[1., 0.], [0., 1.]]), ids=['q0', 'q1'],
                    matches=np.array([[1, 0], [0, 1]]),
                    costs=np.array([[0.1, 0.2], [0.3, 0.4]]),
                    penalty=1., cost_cap=0.4)
        args.update(overrides)
        return CachedBanditEnvironment(**args)

    def test_one_selected_feedback_per_unique_question(self):
        env = self.make_env(order=[1, 0])
        with self.assertRaises(RuntimeError):
            env.step(0)
        observation = env.next_context()
        self.assertEqual(observation.sample_id, 'q1')
        self.assertEqual(set(vars(observation)), {'sample_id', 'x'})
        with self.assertRaises(ValueError):
            observation.x[0] = 10
        with self.assertRaises(RuntimeError):
            env.next_context()
        with self.assertRaises(ValueError):
            env.step(2)
        feedback = env.step(1)
        self.assertEqual(feedback.sample_id, 'q1')
        self.assertEqual(feedback.numeric_match, 1)
        self.assertAlmostEqual(feedback.historical_cost_usd, 0.4)
        self.assertAlmostEqual(feedback.reward, 0.5)
        with self.assertRaises(RuntimeError):
            env.step(0)
        self.assertEqual(env.next_context().sample_id, 'q0')
        env.step(0)
        self.assertEqual(env.interactions, 2)
        with self.assertRaises(StopIteration):
            env.next_context()

    def test_invalid_alignment_order_and_feedback_rejected(self):
        bad_cases = [dict(ids=['same', 'same']), dict(order=[0, 0]),
                     dict(matches=np.array([[0, 2], [0, 1]])),
                     dict(costs=np.array([[0, -1], [0, 0]])),
                     dict(costs=np.array([[0, np.inf], [0, 0]])),
                     dict(X=np.array([[np.nan, 0], [0, 0]])),
                     dict(penalty=-1), dict(cost_cap=0)]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    self.make_env(**kwargs)

    def test_environment_owns_a_consistent_snapshot(self):
        X = np.array([[1., 0.], [0., 1.]])
        labels = np.array([[1, 0], [0, 1]])
        costs = np.array([[0.1, 0.2], [0.3, 0.4]])
        order = np.array([1, 0])
        env = self.make_env(X=X, matches=labels, costs=costs, order=order)
        X.fill(999)
        labels.fill(0)
        costs.fill(999)
        order[:] = [0, 1]
        obs = env.next_context()
        self.assertEqual(obs.sample_id, 'q1')
        np.testing.assert_array_equal(obs.x, [0., 1.])
        feedback = env.step(1)
        self.assertEqual(feedback.numeric_match, 1)
        self.assertAlmostEqual(feedback.historical_cost_usd, 0.4)
        self.assertAlmostEqual(feedback.reward, 0.5)

    def test_reward_bounds_clipping_and_penalty_zero(self):
        matches = np.array([[0, 1], [1, 0]])
        costs = np.array([[0., 0.1], [1., 5.]])
        np.testing.assert_array_equal(bounded_reward(matches, costs, 0, 1), matches)
        for penalty in [0.1, 1., 10., 1e6]:
            reward = bounded_reward(matches, costs, penalty, 1.)
            self.assertTrue(np.isfinite(reward).all())
            self.assertTrue(((reward >= 0) & (reward <= 1)).all())
            self.assertAlmostEqual(reward[1, 1], 0.)
            self.assertAlmostEqual(reward[1, 0], 1. / (1. + penalty))

    def test_poisoning_unselected_feedback_preserves_entire_learning_run(self):
        """Changes to every unseen outcome must not affect future decisions.

        First obtain one trajectory. Then invert labels and change costs for
        all actions not selected on that row. An identical seeded policy
        must reproduce its actions, propensities, received feedback, and
        final parameters despite the changed private evaluator cache.
        """
        rng = np.random.default_rng(89)
        X = rng.normal(size=(60, 4))
        ids = [f'q{i}' for i in range(len(X))]
        labels = rng.integers(0, 2, size=(len(X), 3))
        costs = rng.uniform(0.01, 1., size=(len(X), 3))
        def run(y, c):
            policy = NeuralBandit1(4, 3, hidden_size=5, learning_rate=0.1,
                                   epsilon=0.2, seed=29)
            _, _, trace = train_one_pass(policy, X, ids, y, c, penalty=0.25,
                                          cap=1., seed=29, keep_log=True)
            return trace, policy.state_dict()

        original_trace, original_state = run(labels, costs)
        poisoned_labels, poisoned_costs = labels.copy(), costs.copy()
        changed = 0
        for entry in original_trace:
            row_index = ids.index(entry['sample_id'])
            chosen = entry['action']
            for action in range(3):
                if action != chosen:
                    poisoned_labels[row_index, action] = 1 - labels[row_index, action]
                    poisoned_costs[row_index, action] = costs[row_index, action] + 5.
                    changed += 1
        self.assertEqual(changed, len(X) * 2)
        poisoned_trace, poisoned_state = run(poisoned_labels, poisoned_costs)
        self.assertEqual(original_trace, poisoned_trace)
        for name in ('W1', 'W2'):
            np.testing.assert_array_equal(original_state[name], poisoned_state[name])
        self.assertEqual(original_state['rng_state_json'], poisoned_state['rng_state_json'])


class EvaluatorTests(unittest.TestCase):
    def test_exact_mixture_scoring_and_frozen_state(self):
        policy = FixedMixture([0.25, 0.75], seed=8)
        before = state_hash(policy)
        X = np.array([[1., 0.], [0., 1.]])
        labels = np.array([[1, 0], [0, 1]])
        costs = np.array([[0.1, 0.2], [0.3, 0.4]])
        metrics = evaluate_frozen(policy, X, labels, costs, penalty=1., cap=0.4)
        self.assertEqual(state_hash(policy), before)
        self.assertAlmostEqual(metrics['match_rate'], 0.5)
        self.assertAlmostEqual(metrics['cost_per_1000'], 275.)
        self.assertAlmostEqual(metrics['reward'], (0.5 + (1. - 0.275/0.4))/2)
        np.testing.assert_allclose(metrics['action_fractions'], [0.25, 0.75])

    def test_evaluation_rejects_a_policy_that_updates_during_prediction(self):
        class MutatingPolicy(NeuralBandit1):
            def probabilities(self, x, explore=True):
                result = super().probabilities(x, explore=explore)
                self.W1[0, 0, 0] += 0.01
                return result
        with self.assertRaisesRegex(RuntimeError, 'validation changed learner state'):
            evaluate_frozen(MutatingPolicy(2, 2), np.ones((2, 2)),
                            np.ones((2, 2)), np.ones((2, 2)), penalty=0., cap=1.)


class LoaderTests(unittest.TestCase):
    def test_malformed_labels_rejected_before_integer_conversion(self):
        contexts = [dict(sample_id='q0', split='train', question='Train question',
                         question_sha256='trainhash'),
                    dict(sample_id='q1', split='validation', question='Validation question',
                         question_sha256='valhash')]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'router_config.json').write_text(json.dumps({'models': ['model']}))
            (root/'router_contexts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in contexts))
            for label, cost in [(0.9, 0.1), (256, 0.1), (float('nan'), 0.1),
                                (1, float('inf')), (1, -0.1)]:
                with self.subTest(label=label, cost=cost):
                    with gzip.open(root/'router_feedback.jsonl.gz', 'wt') as f:
                        for q in contexts:
                            f.write(json.dumps(dict(sample_id=q['sample_id'], split=q['split'],
                                                    model='model', numeric_match=label,
                                                    historical_cost_usd=cost))+'\n')
                    with self.assertRaises(ValueError):
                        load_router_data(root)


class FeatureTests(unittest.TestCase):
    def test_transform_does_not_fit_validation_and_serializes_exactly(self):
        train = ['apples cost 2 dollars and apples cost 3 dollars',
                 'oranges cost 4 dollars and oranges cost 5 dollars',
                 'apples plus oranges cost 9 dollars',
                 'oranges plus apples cost 7 dollars']
        validation = ['unseenword 999999999 apples cost 1 dollar',
                      'oranges cost 5 dollars']
        encoder = QuestionFeatures(components=2, max_features=100, seed=3).fit(train)
        vocabulary = encoder.vectorizer.vocabulary_.copy()
        idf = encoder.vectorizer.idf_.copy()
        svd = encoder.svd.components_.copy()
        scales = encoder.scales.copy()
        transformed = encoder.transform(validation)
        self.assertNotIn('unseenword', encoder.vectorizer.vocabulary_)
        self.assertEqual(vocabulary, encoder.vectorizer.vocabulary_)
        np.testing.assert_array_equal(idf, encoder.vectorizer.idf_)
        np.testing.assert_array_equal(svd, encoder.svd.components_)
        np.testing.assert_array_equal(scales, encoder.scales)
        self.assertEqual(transformed.shape, (2, 9))
        self.assertTrue(np.isfinite(transformed).all())
        with tempfile.TemporaryDirectory() as directory:
            encoder.save(directory)
            restored = QuestionFeatures.load(directory)
            np.testing.assert_allclose(restored.transform(validation), transformed,
                                       rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
