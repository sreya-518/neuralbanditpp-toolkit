# Stage 2 independent protocol review

Reviewed `environment.py`, `data.py`, `features.py`, `experiment.py`,
`prepare_router.py`, and `run_router.py` on 2026-10-06. Review and synthetic
tests did not load or aggregate held-out test outcomes.

## Findings and fixes

- The environment requires one action between context requests and consumes
  each question once. Repeated feedback queries for a question are rejected.
  The learner receives question features, its selected action, the selected
  scalar reward, and that action's selection propensity. Responses, gold
  answers, unselected outcomes, and per-action cost vectors are not passed
  to learner methods.
- Fixed an input-validation weakness: raw match labels are now checked as
  binary numbers before conversion to `int8`. Fractional or out-of-range
  labels cannot silently become valid-looking labels. Historical costs must
  be finite and nonnegative.
- Fixed array aliasing: the environment owns snapshots of its feature,
  feedback, and question-order arrays. Later edits to caller-owned arrays
  cannot make returned labels or costs disagree with precomputed rewards.
- The vocabulary, IDF weights, SVD, and structural-feature scales fit only
  training questions. Transforming validation text does not change them;
  parameter serialization reproduces transformed features.
- Frozen evaluation queries policy probabilities before multiplying them
  by evaluator-owned cached outcomes. This is exact expected scoring for
  the specified frozen policy on the cached validation questions. It does
  not provide full-information feedback during training. A parameter and
  RNG-state hash rejects accidental learner mutation during evaluation.
- Training permutations are shared by seed across algorithm configurations.
  Feature-array IDs are checked against the loaded question order. The
  exported data loader permits training and validation splits only.

## Meaningful synthetic verification

`python3 -m unittest discover -s tests -p test_environment.py -v`

Nine tests pass. They cover protocol enforcement, malformed input,
defensive snapshots, bounded/clipped rewards, frozen-policy scoring,
mutation detection, train-only feature behavior, serialization, and a
metamorphic test through the actual `train_one_pass` runner. The latter
changes every unselected action's label and cost for a 60-question stream;
the same seeded learner reproduces the complete interaction log and final
parameters exactly. These checks use synthetic inputs only.

## Interpretation limits

Hyperparameters are selected by mean validation utility, so the selected
validation results are development estimates and can be optimistic.
Variation over seeds measures training randomness on the same questions;
it is not a confidence interval from independent datasets. The fixed
mixture baselines are scored in exact expectation rather than by a noisy
single draw, consistent with evaluation of the learned policy.

The software boundary separates orchestration from learner APIs; it is
not an adversarial security sandbox. The Forest experiment in this stage
is a stationary pilot and does not establish reproduction of the complete
paper, repeated streams, nonstationarity, NeuralBandit2, or NeuralBandit3.
The RouterBench metric remains numerical answer matching conditional on
the Stage 1 parseable common subset, with historical cached cost estimates.
