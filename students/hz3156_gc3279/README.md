# Drift-Aware Neural Network Committees for Contextual Bandits

**Authors:** Honggu Zhou (hz3156) and Geping Cai (gc3279)  
**Course:** COMS 4726 — Deep Learning for Data Science  
**Institution:** Columbia University  
**Semester:** Fall 2026  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

[Final Project Paper](COMS4726_Deep_Learning_for_DS_Final_Project.pdf)

## 1. Summary

This project reproduces and extends the NeuralBandit framework for contextual bandit problems using the Forest Cover Type dataset. We investigate instability in importance-weighted neural network updates, feedback-selection bias in NeuralBandit3, and slow adaptation to concept drift.

We propose Drift-Aware NeuralBandit (DA-NB), which combines Page–Hinkley drift detection, adaptive exploration, and EXP3 model-selection resetting while retaining trained neural network weights.

## 2. What We Changed vs. NeuralBandit

Our main modifications are:

- **Importance-weight capping:** We introduce NB2-capped, which limits importance weights to 10 to improve training stability.
- **Drift detection:** We use Page–Hinkley detection to identify changes in the reward environment.
- **Adaptive exploration:** After detecting drift, DA-NB temporarily increases the exploration rate and gradually returns it to its original value.
- **EXP3 resetting:** We reset model-selection weights after detecting drift while preserving the trained neural network weights.
- **Ablation experiments:** We evaluate adaptive exploration and EXP3 resetting separately, together, and with an oracle that knows the true drift times.

### Implementation Files

| File or Directory | Description |
|---|---|
| `neuralbandit_extended.py` | Main implementation, reproduction, extension, and ablation experiments |
| `make_paper_figures.py` | Generates the figures used in the paper |
| `results_extension_full/` | Original experimental results used in the paper |
| `results_rerun_full/` | Independent full experimental rerun on a second machine |
| `fig_reproduction.pdf` | Reproduction results |
| `fig_extension.pdf` | Extension and ablation results |
| `requirements.txt` | Python dependencies |
| `COMS4726_Deep_Learning_for_DS_Final_Project.pdf` | Final research paper |
| `.gitignore` | Git exclusion rules |
| `LICENSE` | MIT License |

### Algorithms

| Algorithm | Description |
|---|---|
| Banditron | Online multiclass bandit baseline |
| LinUCB | Linear upper confidence bound baseline |
| CTS | Contextual Thompson Sampling |
| NB2 | NeuralBandit2 with uncapped importance weights |
| NB3 | NeuralBandit3 with per-action model selection |
| NB2-capped | NeuralBandit2 with capped importance weights |
| DA-NB | Drift detection, adaptive exploration, and EXP3 resetting |
| DA-NB-explore | Adaptive exploration only |
| DA-NB-reset | EXP3 resetting only |
| DA-NB-oracle | Diagnostic variant with known drift times |

### Hyperparameters

| Parameter | Value |
|---|---:|
| Base exploration rate | 0.005 |
| EXP3 exploration rate | 0.1 |
| Maximum adaptive exploration rate | 0.05 |
| Exploration decay constant | 20,000 |
| Page–Hinkley tolerance | 0.005 |
| Page–Hinkley threshold | 50 |
| EXP3 reset factor | 0 |
| Importance-weight cap | 10 |
| Reference accuracy for regret | 0.93 |

The neural network committee evaluates 15 configurations, combining hidden layer sizes of 1, 5, 25, 50, and 100 with learning rates of 0.01, 0.1, and 1.0.

Importance-weight capping is a deliberate stabilization modification. The NB3 implementation uses prediction accuracy as the EXP3 feedback signal.

## 3. Why We Expected It to Help

The original NeuralBandit framework uses neural network committees to learn nonlinear reward functions and EXP3 to select among model configurations.

However, large importance weights can produce unstable neural network updates when action-selection probabilities are small. Capping these weights is intended to improve numerical and training stability.

In non-stationary environments, model-selection weights accumulated before concept drift may no longer reflect the relative performance of different neural networks. Temporarily increasing exploration can help collect new feedback, while resetting EXP3 weights allows the committee to reconsider previously underweighted configurations.

Retaining the trained neural network weights avoids discarding all previously learned information. We therefore expect DA-NB to reduce cumulative reference regret and improve adaptation following concept drift without substantially sacrificing stationary performance.

## 4. Setup and How to Run Our Code

### Environment

The original experiments reported in the paper were conducted using Python 3.10.9.

| Package | Version |
|---|---|
| NumPy | 1.23.5 |
| pandas | 1.5.3 |
| scikit-learn | 1.2.1 |
| Matplotlib | 3.7.0 |
| SciPy | 1.10.0 |

### Installation

From the root of the course repository, navigate to our submission folder:

```bash
cd students/hz3156_gc3279
```

Create and activate a virtual environment using Python 3.10:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

All remaining commands should be executed from this submission folder.

### Main Reproduction Command

```bash
python neuralbandit_extended.py
```

The full experimental configuration uses:

- Three random seeds: 0, 1, and 2.
- 1,000,000 stationary iterations per run.
- 1,500,000 non-stationary iterations per run.
- Abrupt concept drift every 500,000 iterations.
- Ten algorithms across both environments.

A full experiment from scratch takes approximately two hours on our original computing environment. Runtime may vary depending on hardware.

Results are saved in `results_extension_full/`.

### Option A: Generate Paper Figures from Saved Results

The original saved experimental runs are included in `results_extension_full/`.

```bash
python make_paper_figures.py
```

This generates the following figures in the submission folder:

- `fig_reproduction.pdf`
- `fig_extension.pdf`

The original experimental summary is available in [summary.csv](results_extension_full/summary.csv).

### Option B: Quick Functionality Test

```bash
python neuralbandit_extended.py --quick
```

The quick configuration uses:

- One random seed.
- 20,000 stationary iterations.
- 30,000 non-stationary iterations.
- A drift interval of 10,000 iterations.

Results are saved in `results_extension_quick/`.

This configuration verifies functionality and does not reproduce the numerical results reported in the paper.

### Option C: Full Experiments

```bash
python neuralbandit_extended.py
```

The implementation automatically reuses compatible cached results. If compatible results are present, the script may finish within seconds without rerunning the full experiments.

To run the experiments entirely from scratch, first ensure that `results_extension_full_backup/` does not already exist, then execute:

```bash
mv results_extension_full results_extension_full_backup
python neuralbandit_extended.py
python make_paper_figures.py
```

Keep the backup folder to preserve the original experimental results.

The fresh run generates new results in `results_extension_full/`. Regenerating the figures afterward may overwrite the existing figure files.

Each experimental run is cached using a fingerprint of the experimental configuration and source code. Changing the main Python script may invalidate existing cached results.

Exact numerical agreement across computing environments is not guaranteed. An independent full rerun is separately archived in `results_rerun_full/`.

## 5. Data

We use the Forest Cover Type dataset, which contains 581,012 observations, 54 original features, and seven classes.

The dataset is automatically downloaded using `sklearn.datasets.fetch_covtype`. Following the original study, the continuous features are discretized, resulting in 94 binary input features.

The classification dataset is converted into a contextual bandit problem:

- **Context:** The 94-dimensional binary feature vector of an observation.
- **Action:** Selecting one of the seven forest cover types.
- **Reward:** A binary reward of 1 for a correct prediction and 0 otherwise.
- **Feedback:** The agent receives the reward associated with its selected action.

We evaluate the algorithms in both stationary and non-stationary environments. The non-stationary environment introduces two abrupt concept drifts during each full run.

No manual dataset download is required. An internet connection is needed for the initial dataset download.

## 6. Results

The following results correspond to the original archived experimental runs used in the paper.

### Final Accuracy

Accuracy is reported as mean ± standard deviation across three random seeds. All values are expressed as percentages.

| Algorithm | Original Paper (Stationary) | Our Stationary Accuracy | Our Non-Stationary Accuracy |
|---|---:|---:|---:|
| Banditron | 57.0 | 58.69 ± 0.49 | 57.99 ± 0.46 |
| LinUCB | 72.0 | 72.17 ± 0.23 | 60.03 ± 5.49 |
| CTS | 73.0 | 72.11 ± 0.21 | 52.27 ± 17.78 |
| NB2 | 76.0 | 61.65 ± 1.98 | 56.45 ± 1.32 |
| NB3 | 73.0 | 42.08 ± 9.76 | 27.56 ± 17.76 |
| NB2-capped | — | 76.71 ± 0.44 | 73.07 ± 0.53 |
| DA-NB | — | 76.58 ± 0.61 | 73.68 ± 0.97 |
| DA-NB-explore | — | 76.51 ± 0.72 | 73.82 ± 0.86 |
| DA-NB-reset | — | 76.89 ± 0.34 | 74.83 ± 1.10 |
| DA-NB-oracle | — | 76.71 ± 0.44 | 74.24 ± 0.81 |

The conventional baselines achieve stationary accuracies close to those reported in the original paper. The uncapped neural committee variants perform worse, while importance-weight capping substantially improves NB2 performance.

### Non-Stationary Performance and Ablation Study

| Algorithm | Mean Cumulative Reference Regret | Mean Dip Accuracy (%) | Mean Recovery Steps |
|---|---:|---:|---:|
| NB2-capped | 343,922 | 34.79 | 221,174 |
| DA-NB | 318,238 | 45.57 | 205,460 |
| DA-NB-explore | 326,748 | 37.07 | 190,131 |
| DA-NB-reset | 311,913 | 40.54 | 170,070 |
| DA-NB-oracle | 313,292 | 46.97 | 188,011 |

Compared with NB2-capped, DA-NB achieves:

- A 7.5% reduction in cumulative reference regret.
- Approximately 7.1% shorter recovery time after concept drift.
- An improvement of approximately 10.8 percentage points in mean post-drift dip accuracy.
- Comparable stationary accuracy (76.58% versus 76.71%).

In the original ablation study, EXP3 resetting alone achieves the largest reduction in cumulative reference regret (9.3%) and recovery time (23.1%) among the evaluated non-oracle variants.

### Figures

- [Reproduction Results](fig_reproduction.pdf)
- [DA-NB Extension Results](fig_extension.pdf)

The reproduction figure compares the performance of the original baselines and neural committee variants. The extension figure illustrates the effects of drift-aware adaptation and the contributions of adaptive exploration and EXP3 resetting.

Both figures can be regenerated using:

```bash
python make_paper_figures.py
```

### Evaluation Metrics

The experiments report:

- Final accuracy: mean reward over the last 100,000 iterations in the full configuration.
- Standard deviation of final accuracy across random seeds.
- Cumulative reference regret relative to a fixed 93% reference accuracy, rather than an established optimal policy.
- Non-greedy action rate.
- Computational runtime.
- Pre-drift accuracy: mean reward over the 100,000 iterations preceding each drift.
- Dip accuracy: minimum 10,000-iteration rolling accuracy over windows entirely within the post-drift segment.
- Recovery time: the number of iterations from the drift to the end of the first 10,000-iteration rolling window whose accuracy is at least the pre-drift accuracy minus 0.02.
- Number of unrecovered drift events. For capped mean recovery time, events without recovery are assigned 500,000 iterations.
- Drift detection delay, false alarms, and missed detections.

Pre-drift accuracy, dip accuracy, and capped recovery time are averaged over six drift events (three random seeds and two drifts per seed) in the full configuration.

### Independent Reproduction

An independent full rerun on a second machine reproduced the main qualitative findings. The three conventional baselines produced identical reported accuracy and regret values, while some neural committee variants exhibited numerical differences, particularly NB3 in the non-stationary setting.

| Metric (DA-NB vs. NB2-capped) | Original Runs | Independent Rerun |
|---|---:|---:|
| Cumulative reference regret reduction | 7.5% | 12.44% |
| Post-drift dip accuracy improvement | +10.8 pp | +9.17 pp |
| Recovery time reduction | 7.1% | 25.55% |
| Stationary accuracy difference | -0.13 pp | -0.09 pp |

*pp denotes percentage points.*

Both runs show that DA-NB reduces cumulative reference regret, improves post-drift dip accuracy, and shortens recovery time while maintaining comparable stationary accuracy.

The reset-only variant achieves the lowest cumulative reference regret among the evaluated non-oracle variants in both runs, although the recovery-time ranking differs.

### Archived Results

Both sets of experimental results are preserved separately:

- [`results_extension_full/`](results_extension_full/): Original experimental runs used in the paper.
- [`results_rerun_full/`](results_rerun_full/): Independent full experimental rerun on a second machine.

Summary files:

- [Original experimental summary](results_extension_full/summary.csv)
- [Independent rerun summary](results_rerun_full/summary.csv)

The original results remain the reference for the reported paper values and figures. The independent rerun provides additional reproducibility evidence.

## 7. Limitations

- **Limited random seeds:** We use three random seeds rather than the original paper's ten due to computational constraints.
- **Single dataset:** The experiments are conducted on the Forest Cover Type dataset, limiting conclusions about generalization to other contextual bandit problems.
- **Synthetic concept drift:** We evaluate abrupt concept drift rather than a wider range of gradual, recurring, or real-world distribution changes.
- **Hyperparameter sensitivity:** We do not conduct an exhaustive sensitivity analysis of the drift detector, exploration schedule, or importance-weight cap.
- **Reference regret:** Cumulative reference regret is measured relative to a fixed 93% reference accuracy rather than an established optimal policy.
- **Adaptation trade-offs:** Adaptive exploration and resetting may introduce unnecessary changes when false alarms occur. The combined DA-NB method does not outperform every individual ablation on every metric.
- **Numerical reproducibility:** Despite fixed random seeds, exact numerical results may vary across computing environments.

One possible explanation for numerical variability is that small floating-point differences affect discrete action selection and EXP3 model selection, leading to different subsequent updates and learning trajectories. The exact cause has not been conclusively established.

The independent rerun supports the main qualitative findings, but exact numerical reproducibility and the relative ranking of ablation variants remain limitations.

## 8. References

Allesiardo, R., Féraud, R., and Bouneffouf, D. (2014). A Neural Networks Committee for the Contextual Bandit Problem. In Neural Information Processing (ICONIP 2014), Lecture Notes in Computer Science, Vol. 8834, pp. 374–381. Springer.

Additional methodological references are provided in our [Final Project Paper](COMS4726_Deep_Learning_for_DS_Final_Project.pdf).

### License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.