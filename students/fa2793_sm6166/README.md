# Neural Contextual Bandits under Concept Drift:
# Probabilistic Regime Inference and Reward-Only Meta-Learning

**Students:** Astha Dahiya (fa2793), Shachi Maurya (sm6166)

**Course:** COMS W4726 — Deep Learning for Data Science,
Columbia University

**Base paper:** A Neural Networks Committee for the
Contextual Bandit Problem
(Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary

We reproduce the original NeuralBandit algorithms and
investigate their limitations under non-stationary reward
distributions.

We introduce probabilistic regime inference to improve
adaptation to concept drift, extending a known-regime
model into RegimeLibrary, which discovers and maintains
previously unknown reward mappings from bandit feedback.

We additionally investigate reward-only recurrent
meta-learning as a learned alternative to explicit
probabilistic regime inference.

## 2. What we changed vs. NeuralBandit

- Reproduced NeuralBandit1, NeuralBandit2 and NeuralBandit3.
- Investigated Reptile meta-learning and drift-aware
  neural bandit architectures.
- Developed RegimeAware-NB, combining a frozen canonical
  neural encoder with Bayesian inference over known
  cyclic reward mappings.
- Developed RegimeLibrary to discover new reward regimes
  and maintain a library of learned mappings without
  requiring a predefined cyclic drift family.
- Implemented reward-only LSTM meta-learning with
  curriculum training and robust fine-tuning.
- Evaluated classical, neural and encoder-matched
  baselines, ablations and sensitivity analyses.

### Implementation files

| File | Description |
|---|---|
| `Notebooks/01_NeuralBandit_Reproduction.ipynb` | Original reproduction, Reptile experiments and RegimeAware-NB |
| `Notebooks/02_RegimeLibrary.ipynb` | Main extension, baselines, statistical tests, ablations and Digits experiments |
| `Notebooks/03_Recurrent_MetaLearning_ipynb.ipynb` | Reward-only recurrent meta-learning |
| `reproduce_results.py` | Recalculates headline metrics from saved experimental CSV files |
| `requirements.txt` | Python dependencies |

## 3. Why we expected it to help

The original NeuralBandit adapts to changing rewards
through online gradient updates and committee selection.
This can lead to slow recovery following concept drift.

Separating stable contextual representations from
changing reward mappings allows the agent to adapt
without relearning its entire representation.

Probabilistic regime inference provides a mechanism
for tracking changes using observed rewards.
RegimeLibrary extends this approach to previously
unknown mappings through online regime discovery.

Recurrent meta-learning investigates whether similar
adaptation behavior can be learned from sequences of
bandit interactions using a reward-only objective.

## 4. Setup and how to run our code

The experiments were developed using Python 3 and
Google Colab.

### Installation

From the repository root:

    cd students/fa2793_sm6166
    pip install -r requirements.txt

### One-command saved-results verification

    python reproduce_results.py

This command recalculates mean accuracy, standard
deviation across seeds, aggregate accuracy and selected
regret comparisons from the included experimental CSVs.

It uses only the Python standard library and completes
within seconds. It does not retrain models or generate
new experimental trajectories.

### Running the actual experiments

The implementation notebooks were developed in Google
Colab with Google Drive mounted. Their original
execution environments and cache paths must be
configured before running them.

1. Open the relevant notebook in Google Colab.
2. Install the required dependencies.
3. Mount Google Drive and configure the output/cache
   directories to match the notebook settings.
4. Use the real Covertype dataset, not the synthetic
   fallback.
5. Execute the notebook cells in order.

| Notebook | Configuration | Approximate runtime |
|---|---|---|
| 01 | RUN_TRAINING = True for fresh original reproduction | Many hours |
| 02 | MODE = "FAST" for smoke testing | Minutes |
| 02 | MODE = "PAPER_LITE" for reported experiments | Several hours |
| 03 | Curriculum and robust training/evaluation | Several hours, hardware dependent |

Notebook 01 defaults to cached execution. Some original
raw traces are not included in this repository.

The main RegimeLibrary comparison took approximately
80 minutes in the original Colab environment.

Fresh end-to-end execution from a clean clone has not
been independently verified. The saved-results command
is a numerical verification utility rather than a
replacement for experimental execution.

### Experimental configurations

- Original full-scale reproduction: one seed,
  2.5 million interactions per run.
- RegimeAware-NB: five seeds (101–105),
  50,000 interactions per run.
- RegimeLibrary: ten seeds, 30,000 interactions per
  run, drift interval of 6,000 interactions.
- Recurrent meta-learning: five seeds (101–105),
  50,000 interactions per run.

## 5. Data

The primary dataset is UCI Covertype, transformed into
a contextual bandit problem with 94 binary contextual
features and seven possible actions.

The agent selects an action and receives binary reward
feedback based on the current hidden reward mapping.

We simulate stationary, abrupt, gradual, recurring,
random-permutation and partial-swap reward regimes
across the different experimental protocols.

We also evaluate RegimeLibrary on the scikit-learn
Digits dataset with ten actions.

Covertype is downloaded through ucimlrepo or
scikit-learn. Synthetic fallback results must not
be treated as reported Covertype results.

## 6. Results

### 6.1 Original NeuralBandit reproduction

Accuracy (%) at 2.5 million interactions per run:

| Method | Stationary | Non-stationary |
|---|---:|---:|
| NB1 | 75.612 | 61.710 |
| NB2 | 78.762 | 69.388 |
| NB3 | 77.516 | 71.124 |

The reproduction qualitatively confirms the original
paper's conclusions: NB2 performs best in stationary
conditions, while NB3 is more robust under drift.

### 6.2 RegimeAware-NB

Accuracy (%), mean ± standard deviation over five seeds.

| Environment | NB3 | RegimeAware-NB |
|---|---:|---:|
| Stationary | 65.74 ± 0.57 | 85.16 ± 0.21 |
| Abrupt | 57.45 ± 0.74 | 85.12 ± 0.20 |
| Gradual | 56.09 ± 0.89 | 80.58 ± 0.23 |
| Recurring | 60.48 ± 0.72 | 85.12 ± 0.21 |
| Mean | 59.94 | 84.00 |

RegimeAware-NB improves mean accuracy by 24.06
percentage points and reduces mean oracle regret
by approximately 60.1% relative to NB3.

![Final accuracy comparison](04_Final_Evaluation/Paper_Final_Accuracy.png)

![Cumulative regret comparison](04_Final_Evaluation/Paper_Final_Regret_Curves.png)

The results demonstrate improved accuracy and lower
cumulative regret under the evaluated cyclic reward
drift conditions.

### 6.3 RegimeLibrary

Accuracy (%), mean ± standard deviation over ten seeds.

| Environment | NB3 | RegimeKnown | RegimeLibrary |
|---|---:|---:|---:|
| Stationary | 57.07 ± 2.79 | 74.79 ± 0.26 | 74.85 ± 0.22 |
| Cyclic abrupt | 40.31 ± 2.84 | 74.69 ± 0.25 | 72.13 ± 2.89 |
| Random abrupt | 43.23 ± 4.22 | 45.84 ± 5.81 | 69.78 ± 4.93 |
| Random recurring | 45.75 ± 4.24 | 53.73 ± 7.52 | 71.16 ± 4.52 |
| Partial swap | 48.48 ± 6.04 | 50.31 ± 7.31 | 67.13 ± 5.54 |
| Mean | 46.97 | 59.88 | 71.01 |

Additional mean accuracies:

- Discounted LinUCB: 61.90%.
- Encoder-matched PreNB-Full: 67.15%.
- RegimeLibrary: 71.01%.

RegimeLibrary improves over the encoder-matched
baseline by approximately 3.86 percentage points.

It is particularly effective when reward mappings
are not restricted to known cyclic shifts.

On Digits, RegimeLibrary achieves approximately
93.7% mean accuracy across four evaluated streams.

[RegimeLibrary cumulative regret plot](08_RegimeLibrary/figs/expB_cum_regret.pdf)

### 6.4 Reward-only recurrent meta-learning

Accuracy (%), mean ± standard deviation over five seeds.

| Environment | Curriculum | Robust |
|---|---:|---:|
| Stationary | 84.56 ± 0.07 | 84.80 ± 0.12 |
| Cyclic abrupt | 73.64 ± 0.16 | 77.75 ± 0.10 |
| Cyclic gradual | 67.82 ± 0.06 | 71.27 ± 0.33 |
| Cyclic recurring | 81.82 ± 0.10 | 84.10 ± 0.08 |
| Partial swap | 70.96 ± 7.97 | 65.36 ± 8.72 |
| Random abrupt | 55.23 ± 2.59 | 55.26 ± 2.13 |
| Random gradual | 53.24 ± 3.06 | 53.15 ± 3.20 |
| Random recurring | 61.96 ± 5.50 | 62.00 ± 5.88 |
| Overall mean | 68.65 | 69.21 |
| Structured subset mean | 76.96 | 79.48 |

The structured subset consists of stationary and
three cyclic drift environments.

Robust fine-tuning improves structured adaptation,
but improvements across arbitrary reward mappings
remain limited.

![Recurrent meta-learning results](09_Recurrent_MetaLearning/final_reward_only_results/final_accuracy.png)

Results across the three notebooks should not be
directly ranked because their encoders and evaluation
protocols differ.

## 7. Limitations

- The full-scale original reproduction uses one seed
  and is qualitative rather than an exact replication.
- RegimeAware-NB assumes a known family of cyclic
  reward mappings.
- RegimeLibrary assumes a global class-to-action
  mapping within each regime.
- Context-dependent reward changes and shifts in
  contextual distributions are not comprehensively
  evaluated.
- Encoder quality influences downstream performance.
- Reptile meta-learning does not consistently improve
  performance over conventional pretraining.
- The recurrent model struggles with arbitrary
  random-permutation drift.
- Recurrent training includes the evaluated drift
  families, so it is not a held-out-drift-family test.
- Statistical power is limited by the number of seeds.
  The broader family of 45 paired comparisons does
  not reach significance after Holm correction.
- Some test partitions were examined during earlier
  development phases; these results should be
  interpreted as exploratory.
- The saved-results verification command does not
  constitute fresh experimental reproduction.
- Full notebook execution requires Colab environment
  and cache-path configuration.

## 8. References

[1] Robin Allesiardo, Raphaël Féraud, and Djallel Bouneffouf. 2014. A Neural Net-
works Committee for the Contextual Bandit Problem. In Neural Information
Processing. Springer.

[2] Yikun Ban, Yuchen Yan, Arindam Banerjee, and Jingrui He. 2026. Neural Ex-
ploitation and Exploration of Contextual Bandits. Journal of Machine Learning
Research 27, 55 (2026), 1–38.

[3] Dongruo Zhou, Lihong Li, and Quanquan Gu. 2020. Neural Contextual Bandits
with UCB-based Exploration. In Proceedings of the 37th International Conference
on Machine Learning, Vol. 119. PMLR, 11492–11502.

[4] Qingyun Wu, Naveen Iyer, and Hongning Wang. 2018. Learning Contextual
Bandits in a Non-stationary Environment. In Proceedings of the 41st International
ACM SIGIR Conference on Research and Development in Information Retrieval.
495–504.

[5] Haipeng Luo, Chen-Yu Wei, Alekh Agarwal, and John Langford. 2018. Efficient
Contextual Bandits in Non-stationary Worlds. In Proceedings of the 31st Conference
on Learning Theory, Vol. 75. PMLR, 1739–1776.

[6] Yifang Chen, Chung-Wei Lee, Haipeng Luo, and Chen-Yu Wei. 2019. A New Algo-
rithm for Non-stationary Contextual Bandits: Efficient, Optimal and Parameter-
free. In Proceedings of the 32nd Conference on Learning Theory, Vol. 99. PMLR,
696–726.

[7] Aditya Ramesh, Paulo Rauber, Michelangelo Conserva, and Jürgen Schmidhuber.
2023. Recurrent Neural-Linear Posterior Sampling for Nonstationary Contextual
Bandits. Neural Computation 34(11),2022, 2232-72.

[8] Amr Sharaf and Hal Daumé III. 2019. Meta-Learning Contextual Bandit Explo-
ration. In NeurIPS 2019 Workshop on Meta-Learning.

[9] Chelsea Finn, Pieter Abbeel, and Sergey Levine. 2017. Model-Agnostic Meta-
Learning for Fast Adaptation of Deep Networks. In Proceedings of the 34th
International Conference on Machine Learning, Vol. 70. PMLR, 1126–1135.

[10] Yan Duan, John Schulman, Xi Chen, Peter L. Bartlett, Ilya Sutskever, and Pieter
Abbeel. 2016. RL2: Fast Reinforcement Learning via Slow Reinforcement Learning.
arXiv:1611.02779 [cs.AI].

[11] João Gama, Indr˙ e Žliobait˙ e, Albert Bifet, Mykola Pechenizkiy, and Abdelhamid
Bouchachia. 2014. A Survey on Concept Drift Adaptation. ACM Computing
Surveys 46, 4 (2014), Article 44, 1–37.

[12] Albert Bifet and Ricard Gavaldà. 2007. Learning from Time-Changing Data with
Adaptive Windowing. In Proceedings of the 2007 SIAM International Conference
on Data Mining. SIAM, 443–448.

[13] Roberto Souto Maior de Barros and Silas Garrido T. de Carvalho Santos. 2018.
A Large-Scale Comparison of Concept Drift Detectors. Information Sciences
451–452 (2018), 348–370.

[14] Lucas Baier, Tim Schlör, Jakob Schöffer, and Niklas Kühl. 2023. Detecting Concept
Drift with Neural Network Model Uncertainty. In Proceedings of the 56th Hawaii
International Conference on System Sciences.

[15] Sreeja Ashok, Sangeetha Ezhumalai, and Tanvi Patwa. 2023. Remediating Data
Drifts and Re-establishing ML Models. Procedia Computer Science 218 (2023),
799–809.

[16] Ignacio Cabrera Martin, Subhaditya Mukherjee, Almas Baimagambetov, Joaquin
Vanschoren, and Nikolaos Polatidis. 2026. Evolving Machine Learning in Non-
Stationary Environments: A Unified Survey of Drift, Forgetting, and Adaptation.
Applied Artificial Intelligence 40, 1 (2026), Article 2707047.

### Research paper

[Neural Contextual Bandits under Concept Drift:
Probabilistic Regime Inference and Reward-Only
Meta-Learning](Research_paper/Neural_Context_Bandits_under_Concept_Drift.pdf)

### Original project repository

https://github.com/Astha2004-a/NeuralBandit-MetaLearning


## Main experiment execution

From the group submission directory, after installing
the dependencies:

    python run_experiment.py --mode PAPER_LITE

For a reduced-scale smoke test:

    python run_experiment.py --mode FAST

The runner executes the main RegimeLibrary experiment
and writes new outputs to generated_results/.
The original experimental CSV files remain unchanged.

The portable runner has not been tested end-to-end.
Fresh execution requires access to the real Covertype
dataset and may take several hours.
