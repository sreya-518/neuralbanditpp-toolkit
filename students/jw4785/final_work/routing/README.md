# Mathematical question routing

This experiment asks whether cheaper exploratory requests help a neural contextual bandit learn a better cost–match trade-off. It routes a question to one of four cached models. Every learner sees one question at a time and receives feedback for its chosen model only. The evaluator has the four scores for each retained question and can therefore score a frozen routing policy directly.

## Run

Use Python 3.12 and the packages pinned in `original/NeuralBandit_Final_Project/02_Stage2_Baselines/requirements.txt`. From the deliverable root, run:

```bash
python final_work/routing/test_protocol.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python final_work/routing/freeze.py
python final_work/routing/evaluate.py
python final_work/routing/plot_results.py
```

All experimental inputs are bundled. Training and evaluation require no GPU, API key, model deployment or network call. To inspect existing results, open `results/test_summary.csv`, `results/contrasts.csv` or `results/routing_test.png`. To rerun the final evaluation only, run `evaluate.py` with the shipped freeze files. It checks the protocol, training code, original selection file and prediction archive before opening the score cache.

## Data and methods

The Stage 1 filter retains 4,028 of 7,450 RouterBench questions originating from the GSM8K training split. All four cached model outputs satisfy the predefined format rule on each retained question. Hash-based question-disjoint splits yield 2,417 training, 798 validation and 813 internal test questions. The underlying benchmark's official test split does not enter the experiment. Models are Mistral-7B-Chat, WizardLM-13B-V1.2, Claude Instant v1 and Claude v2. The scorer compares extracted numerical final answers with the official numerical references. Costs are historical cached estimates in USD.

Each question has 71 features. TF-IDF, the 64-dimensional SVD transform and six feature scales were fitted on training text. A constant intercept completes the vector. `freeze.py` loads the Stage 2 transforms, verifies validation reproduction, runs five matched seeds and records predictions for unlabelled test contexts. Each seed uses one permutation of the training questions across the methods.

With match indicator $y$ and archived cost $c$, reward is $[y+\lambda(1-\min(c/C,1))]/(1+\lambda)$, where $C=0.013768$ is the pre-fixed training cap. NB1 uses one sigmoid hidden layer per arm and updates only the selected network by inverse-propensity SGD. The cost-aware variant keeps the selected action's historical cost in addition to the scalar reward. Let $m_a$ be the cumulative mean of the selected arm's clipped scaled costs, starting with one pseudo-observation at 0.5. Its exploratory distribution is $q_a=0.25/4+0.75\exp(-4m_a)/\sum_j\exp(-4m_j)$. Behaviour is $(1-\epsilon)$ greedy plus $\epsilon q$. Each arm thus receives probability at least $\epsilon\times0.25/4$. At test time both neural policies act greedily, so the effect of exploration on the final model is assessed independently of test-time sampling. Neither the cost for a new request nor prices for unselected actions enter the learner.

Penalties are 0, 0.1, 0.25 and 1. NB1's hidden width was fixed at 25. Stage 2 mean validation utility selected learning rate 0.01 and exploration 0.1 at all penalties except 0.1, where exploration is 0.05. Its cost-aware counterpart shares these settings. Disjoint LinUCB uses validation-selected alpha 1. Fixed, uniform, and three fixed Instant/V2 mixtures are scored in expectation. The strongest budget-matched baseline maximizes validation match over mixtures of the four arms, subject to the cost-aware policy's validation mean cost. Its weights are fixed before test scoring. The separate Instant/V2 interpolation in `matched_cost.csv` uses observed test costs and is a descriptive reference.

## Results

At the primary penalty of 0.25, the cost-aware policy achieved 87.50% numeric match at an estimated $3.669 per 1,000 questions. Uniform-exploration NB1 achieved 85.31% at $2.468. Their utility difference was +0.000066 with a 95% paired percentile interval of [−0.00590, +0.00621]. At almost the same test cost, the validation-selected constant mixture achieved 87.38% at $3.670. Its 56.84% probability of choosing Claude v2 is close to the learned policy's 56.97% realized V2 share. Fixed Claude Instant had the highest observed test utility among these baseline and NB1 policies at this penalty, despite the validation-based fixed-arm selection having chosen Claude v2.

In the four-cell ablation, all policies use identical network hyperparameters and are evaluated at 0.25. With cost-aware exploration, adding the cost term to training reward moved utility from 0.83970 to 0.84673 and historical cost from $5.643 to $3.669 per 1,000. In the cost-penalized pair, modifying exploration increased match and cost together, leaving utility almost identical. All contrasts condition on the five trained policies and use 2,000 paired question bootstraps. The primary interval addresses question variability on the retained subset. Per-seed standard deviations in the summary address training variability separately. The other contrasts are descriptive.

## Artifacts and boundaries

| File | Contents |
|---|---|
| `protocol.json` | Primary contrast, ablations, mixture rule, bootstrap and deterministic example selection |
| `results/freeze.json`, `results/frozen_actions.npz` | Validation-selected parameters, weights, hashes and held-out predictions fixed before opening test scores |
| `results/primary_seed0.npz` | Trained primary cost-aware NB1 network and exploration state |
| `results/test_scores_only.npz` | Evaluator-only compact cache of held-out IDs, arm names, binary matches and historical costs |
| `results/validation_runs.csv`, `results/test_runs.csv` | Per-seed online/validation and held-out measurements |
| `results/test_summary.csv`, `results/action_shares.csv` | Held-out policy metrics and action shares |
| `results/contrasts.csv`, `results/factorial.csv`, `results/matched_cost.csv` | Paired intervals, reward–exploration ablation and descriptive matched-cost curve |
| `results/cases.json` | First eligible test example in each prespecified outcome category with seed zero |
| `test_protocol.py`, `export_scores.py` | Synthetic selected-feedback, propensity and budget tests; score-only cache export and equality verification |

The original feedback file contains cached model answer texts. In a source checkout without that file, `evaluate.py` automatically uses the compact score-only test cache; the learner and freeze phase do not open either test-score source. Private course releases with the full cache can run `python final_work/routing/export_scores.py` to rebuild the compact file and verify all 3,252 match/cost pairs exactly. The compact cache does not contain generated answer text or reference answers.

The common-format filter can depend on all models' outputs and cannot be applied prospectively. Numerical matching does not assess reasoning and misses some equivalent answers with different units. The historical model set, common-format filter, single internal split and five seeds limit generalization. Full-cache final scoring is possible because all model predictions are cached for each retained question. This is a simulated online-learning experiment, not a logged-propensity off-policy estimator.
