# Angela Marpaung & Nattanan Areerak: Adaptive Weighted NeuralBandit (AW-NB)

**UNIs:** am7112, na3294
**Course:** COMS4726W — Deep Learning for Data Science, Columbia University  
**Base paper:** A Neural Networks Committee for the Contextual Bandit Problem (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Research paper:** [Adaptive Weighted NeuralBandit](paper.pdf)

## 1. Summary

We reproduce and extend the original NeuralBandit framework by introducing reliability-weighted committee aggregation and drift-aware adaptation. Instead of selecting a single model configuration through EXP3, our weighted approach aggregates predictions from all committee members based on their recent prediction errors. We further incorporate Page–Hinkley drift detection and selective network resetting to improve adaptation in non-stationary environments.

## 2. What We Changed vs. NeuralBandit

We introduce two main methodological contributions and evaluate their combination:

### Reliability-weighted committee aggregation (W-NB)

- Replace EXP3-based model selection in NeuralBandit2 with reliability-weighted aggregation of committee predictions.
- Maintain an exponential moving average (EMA) of squared prediction errors for each model configuration.
- Assign higher weights to models with lower recent prediction errors using temperature-scaled exponential weighting.
- Select the action with the highest aggregated predicted reward.

### Drift-aware adaptation (NB2 + PH)

- Introduce Page–Hinkley monitoring of observed rewards to detect potential environmental changes.
- Reset EXP3 weights and reinitialize network output layers when a drift alarm is triggered.
- Retain hidden-layer parameters to preserve previously learned representations.

### Combined method (AW-NB)

- Integrate reliability-weighted aggregation with Page–Hinkley drift detection.
- Reinitialize network output layers upon detection while retaining hidden-layer parameters and reliability estimates.

### Implementation files

| File or directory | Description |
|---|---|
| `adaptive_weighted_neuralbandit.py` | Main executable implementation and experimental evaluation |
| `adaptive_weighted_neuralbandit.ipynb` | Research notebook with methodology, experiments, and visualizations |
| `reproduction/` | Stationary reproduction of the original NeuralBandit baselines |
| `tests/` | Numerical stability diagnostics |
| `t5_runs/S1_paper_final_v1/` | Final experimental caches, results, and figures |
| `requirements.txt` | Python dependencies |
| `environment.txt` | Recorded experimental environment |
| `paper.pdf` | Final research paper |

## 3. Why We Expected It to Help

The original NeuralBandit2 algorithm uses EXP3 to select a model configuration from a committee. Although this allows the algorithm to adapt its model selection, the final decision does not directly aggregate predictions from all committee members.

We hypothesized that combining predictions based on recent model reliability could make action selection more effective by utilizing information from the entire committee. This approach is motivated by weighted ensemble methods and the Weighted Majority algorithm (Littlestone & Warmuth, 1994).

Additionally, continuous online learning does not explicitly detect environmental changes. When the context-to-reward relationship changes, previously learned output parameters may become less useful.

We therefore introduce Page–Hinkley drift detection to identify potential changes in observed rewards and selectively reset network parameters. Retaining hidden-layer parameters is intended to preserve useful representations while allowing the output layers to adapt to the changed reward structure.

## 4. Setup and How to Run Our Code

### Environment and dependencies

The experiments were conducted using Python 3.9.6 and NumPy 2.0.2. Additional environment information is provided in `environment.txt`.

Run the following commands from this group's submission directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce the main results

```bash
python adaptive_weighted_neuralbandit.py --scenario S1 --run-tag paper_final_v1
```

This command reuses the completed experimental caches provided in `t5_runs/S1_paper_final_v1/` and regenerates the corresponding result tables and figures. Missing method/seed caches are trained automatically.

### Full independent reproduction

To train the models from scratch without overwriting the original experimental caches, use a new, previously unused run tag:

```bash
python adaptive_weighted_neuralbandit.py --scenario S1 --run-tag fresh_reproduction_v1
```

### Smoke test

For a smaller functionality test:

```bash
python adaptive_weighted_neuralbandit.py --smoke --run-tag submission_check_v1
```

Smoke test results are stored in a separate directory and do not overwrite the original paper results.

### Experiment configuration

| Parameter | Value |
|---|---|
| Scenario | S1: abrupt label-rotation drift |
| Total rounds per run | 1,500,000 |
| Drift interval | 500,000 rounds |
| Random seeds | 0, 1, 2, 3, 4 |
| Number of methods | 7 |
| Total method/seed runs | 35 |
| Final accuracy window | Last 100,000 rounds |
| Dataset shuffle seed | 0 |

**Approximate runtime:** Cache loading for all 35 method/seed runs took approximately 0.4 seconds on an Apple Silicon Mac with 10 parallel workers, excluding dataset acquisition, preprocessing, metric calculation, and figure generation. Full independent training requires several hours or longer, depending on hardware.

### Additional experiments

The stationary reproduction and numerical diagnostics are provided as separate notebooks in `reproduction/` and `tests/`.

To execute the notebooks, install the additional Jupyter dependencies:

```bash
pip install jupyter ipykernel
```

The stationary reproduction evaluates the original NeuralBandit variants, Banditron, and LinUCB over 300,000 rounds without drift, using seeds 0 and 1.

## 5. Data

We use the [UCI Forest Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype), which contains 581,012 observations, 54 original features, and seven forest cover classes.

The dataset is converted into a contextual bandit problem as follows:

- **Context:** Binary feature representation of each observation.
- **Actions:** Seven possible forest cover classes.
- **Reward:** A binary reward of 1 if the selected action matches the current class label, and 0 otherwise.
- **Feedback:** Only the reward corresponding to the selected action is provided to the learning algorithm.

Following the original NeuralBandit preprocessing approach, the 10 continuous features are discretized into five approximately equal-frequency bins each. Together with the 44 original binary features, this produces 94 binary features.

The dataset is shuffled once using seed 0 and repeatedly traversed to construct the experimental stream.

For non-stationary evaluation, the mapping between class labels and actions is rotated every 500,000 rounds to simulate abrupt environmental changes.

### Dataset acquisition

The code downloads Covertype through `ucimlrepo` (dataset ID 31). An internet connection is required for this approach.

Alternatively, download `covtype.data.gz` from the UCI dataset page and place it in this submission directory. The code uses this file as a fallback if the online fetch fails.

## 6. Results

### Main non-stationary experiment

The following results are reported over five random seeds. Values are mean ± sample standard deviation. Accuracy values are expressed as percentages.

| Method | Overall accuracy (%) | Final accuracy (%) |
|---|---:|---:|
| NB1 | 63.12 ± 6.05 | 60.52 ± 16.90 |
| NB2 | 71.17 ± 0.40 | 72.86 ± 0.66 |
| NB3 | 72.16 ± 0.42 | 75.22 ± 0.53 |
| LinUCB | 46.46 ± 3.16 | 52.69 ± 11.20 |
| W-NB | 75.91 ± 0.25 | 78.53 ± 0.14 |
| NB2 + PH | 72.83 ± 0.26 | 75.06 ± 0.48 |
| **AW-NB** | **76.72 ± 0.07** | **79.62 ± 0.21** |

AW-NB achieves the highest overall and final accuracy among the evaluated methods in this experimental setting.

### Cumulative regret

| Method | Cumulative regret (mean ± SD) |
|---|---:|
| NB2 | 432,491 ± 5,979 |
| W-NB | 361,398 ± 3,715 |
| NB2 + PH | 407,510 ± 3,920 |
| **AW-NB** | **349,154 ± 1,094** |

AW-NB reduces cumulative regret by 19.27% relative to NB2.

![Cumulative regret comparison](t5_runs/S1_paper_final_v1/paper_cumulative_regret.png)

The cumulative regret curves illustrate the performance of the evaluated methods throughout the non-stationary experiment. AW-NB achieves the lowest final cumulative regret in this setting.

### Drift adaptation

| Method | Early post-drift accuracy (%) | Recovery rounds |
|---|---:|---:|
| NB2 | 52.63 ± 4.99 | 204,002 ± 59,866 |
| NB2 + PH | 64.78 ± 0.25 | 102,348 ± 23,594 |
| W-NB | 62.67 ± 5.63 | 184,935 ± 25,853 |
| AW-NB | 68.04 ± 0.29 | 175,954 ± 20,693 |

Early post-drift accuracy is measured over the first 25,000 rounds following a drift event. Recovery is measured relative to each method's own pre-drift performance.

Adding drift adaptation to NB2 reduces its mean recovery time by approximately 49.8%. AW-NB achieves the highest early post-drift accuracy among the four methods shown.

![Accuracy over time](t5_runs/S1_paper_final_v1/paper_accuracy.png)

### Component comparisons

The following paired comparisons measure improvements in percentage points across the same five seeds.

| Comparison | Overall accuracy improvement (pp) | Final accuracy improvement (pp) |
|---|---:|---:|
| W-NB vs. NB2 | 4.74 ± 0.50 | 5.67 ± 0.58 |
| NB2 + PH vs. NB2 | 1.67 ± 0.29 | 2.20 ± 0.28 |
| AW-NB vs. W-NB | 0.82 ± 0.22 | 1.09 ± 0.08 |
| AW-NB vs. NB2 + PH | 3.89 ± 0.31 | 4.56 ± 0.42 |

These comparisons evaluate the contributions at the policy level rather than isolating every individual design choice.

### Stationary reproduction

The stationary reproduction uses 300,000 rounds, two random seeds, and no environmental drift. Accuracy is measured over the final 50,000 rounds.

| Method | Accuracy (%) |
|---|---:|
| Banditron | 57.61 ± 0.54 |
| LinUCB | 71.79 ± 0.26 |
| NB1 | 71.28 ± 0.22 |
| NB2 | 73.04 ± 0.81 |
| NB3 | 72.89 ± 0.61 |

This experiment reproduces the main methodological components of the original NeuralBandit baselines under a shorter evaluation protocol. It is not intended as an exact numerical replication of the original paper.

### Numerical diagnostics

Six neural policies completed the 5,000-round numerical diagnostic under strict floating-point checks. LinUCB encountered a floating-point exception during its first attempted round.

The recorded LinUCB experimental results are retained, but the diagnostic exception should be considered when interpreting this baseline. The underlying cause was not conclusively established.

### Generated outputs

The main experiment generates:

- `*_s{seed}.npz`: per-method reward and alarm traces.
- `per_seed.csv` and `summary.csv`: experimental summaries.
- `paper_table1_performance.csv`: main performance results.
- `paper_table2_drift.csv`: drift adaptation results.
- `paper_table3_ablation.csv`: paired component comparisons.
- `paper_accuracy.{pdf,png}`: accuracy curves.
- `paper_drift_recovery.{pdf,png}`: post-drift recovery curves.
- `paper_cumulative_regret.{pdf,png}`: cumulative regret curves.

## 7. Limitations

- Evaluation is limited to a single dataset with simulated abrupt label-rotation drift. Gradual drift and other real-world non-stationary environments were not evaluated.
- Deterministic greedy action selection does not guarantee sufficient exploration.
- Reliability estimates are based only on feedback from played actions and may not reflect model accuracy for unselected actions.
- Importance-weight clipping improves numerical stability but introduces bias.
- The Page–Hinkley detector monitors observed rewards, which are influenced by both environmental changes and the learning policy.
- The component comparisons evaluate complete policies. They do not independently isolate reliability weighting, exploration, propensity scaling, or individual reset mechanisms.
- The usefulness of retained hidden-layer representations was not independently measured.
- Results are descriptive statistics over a limited number of random seeds and do not establish general statistical superiority across other datasets or settings.
- LinUCB encountered an unresolved floating-point exception during strict numerical diagnostics.

## 8. References

1. Allesiardo, R., Féraud, R., & Bouneffouf, D. (2014). *A Neural Networks Committee for the Contextual Bandit Problem*. ICONIP.
2. Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). *The Nonstochastic Multiarmed Bandit Problem*. SIAM