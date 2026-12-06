# Nick Pan Zhao (xp2245) and Ruhan Xia (rx2292): Neural Bandit++ extension

**Course:** Deep Learning for Data Science
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)
**Track:** 2, Modern Deep Learning Optimization
**Paper:** [`paper.pdf`](paper.pdf) · **Full repository:** https://github.com/xiaruh/NeuralBanditOptimization

## 1. Summary
We reproduce NeuralBandit on Forest CoverType and find that our NeuralBandit2 reaches 64.0%, below the reported 76%. Our extension keeps the committee, the exploration policy and EXP3 unchanged and changes only how the networks are updated: gradient clipping, Adam/AdamW and learning-rate restarts. Clipping and Adam raise NeuralBandit2 to 80.8% and 78.8%, and to 74.6% and 72.0% when the class labels rotate.

## 2. What we changed vs. NeuralBandit
- **Update rule (main change).** The paper trains each network with plain SGD on an importance-weighted loss. We add SGD with per-member gradient clipping (norm ≤ 1), Adam and AdamW, passed to `NeuralBandit2` as an `optimizer` argument. Files: `optimization/optimizers.py`, `algorithms/neuralbandit.py`.
- **Learning-rate schedules.** Cosine warm restarts, and a reward-triggered restart that resets the schedule when the moving-average reward drops (called `DriftTriggeredRestarts` in the code). File: `optimization/schedules.py`.
- **Diagnostics.** A greedy-only update that skips exploration rounds, and instrumentation that records gradient and step sizes. Files: `algorithms/neuralbandit.py` (`greedy_only=True`), `evaluation/runs.py` (`record_step_sizes`).
- **Reproduction.** NeuralBandit1/2/3 and the paper's baselines (Banditron, LinUCB, CTS), with and without concept drift. Files: `models/`, `exploration/`, `algorithms/`, `data/`, `nonstationary/`.

The baseline and our method differ in one argument:
```python
NeuralBandit2(paper_committee())                                                     # paper: plain SGD
NeuralBandit2(paper_committee([1e-4, 1e-3, 1e-2]), optimizer=AdamW(weight_decay=0))  # extension: Adam
```

## 3. Why we expected it to help
NeuralBandit divides the loss of the played action by its probability. On exploration rounds that probability is γ/K ≈ 0.0007, so the loss is weighted by about 1,400. We expected these rare, very large SGD steps to destabilize the sigmoid networks, and expected methods that bound the size of a single update to help: gradient clipping (Pascanu et al., 2013) and adaptive step sizes (Adam, Kingma & Ba, 2015; AdamW, Loshchilov & Hutter, 2019). Learning-rate restarts (SGDR, Loshchilov & Hutter, 2017) were expected to help the model re-adapt after concept drift.

The measurements support this as a contributing factor. Exploration rounds are 0.4% of rounds but cause 57% of all weight movement under SGD, and about 67% of late-training gradients on normal rounds are near zero, consistent with saturated sigmoids. Clipping and Adam bring that share to 0% (paper, Section 5.4).

## 4. Setup and how to run our code
- Python 3.10+ and dependencies: see `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces our main results):
  ```bash
  python reproduce.py
  ```
  This downloads our saved runs (per-round rewards of every run, about 100 MB) from the
  [v1.0 release](https://github.com/xiaruh/NeuralBanditOptimization/releases/tag/v1.0),
  rebuilds every table and figure in the paper into `results/runs/analysis/`, and checks the tables against the copies in `results/`. It should end with
  `12 of 12 tables identical to the paper's tables in results/.`
- To retrain every run from scratch instead: `python reproduce.py --retrain`
- The notebooks in `notebooks/` run the same experiments step by step, locally or on Google Colab:
  `01_reproduction`, `02_optimization`, `03_mechanism` (diagnostics), `04_analysis` (tables and figures).
- Random seeds: 0, 1 and 2 for every method. The mechanism measurements use seed 0.
- Approximate run time: about 2 minutes for `python reproduce.py`, mostly the download. Retraining takes about 35 hours on one CPU
  (01: 13 h, 02: 20 h, 03: 1.5 h).

## 5. Data
**Forest CoverType** (UCI; loaded with `sklearn.datasets.fetch_covtype`): 581,012 rows, 54 features, 7 classes.
- **Contexts:** following the original paper, each of the 10 continuous features is split into 5 equal-frequency bins and combined with the 44 binary features, giving 94 binary inputs.
- **Actions:** the 7 classes.
- **Reward:** 1 if the chosen action is the true class, otherwise 0. Only the chosen action's reward is observed.
- **Stream:** rows are shuffled per seed and played in a loop, for 2.5M rounds (reproduction and stationary optimization) or 1.5M rounds (optimization under drift).
- **Concept drift:** in the drift setting, the class labels rotate every 500,000 rounds.

## 6. Results
NeuralBandit2, accuracy over the last 100k rounds (the paper's metric). Mean ± population std over seeds 0–2.

| Method | Stationary, 2.5M rounds | Label drift, 1.5M rounds |
|---|---|---|
| NeuralBandit2 (baseline, plain SGD) | 64.0 ± 1.5% | 57.4 ± 0.8% |
| + gradient clipping | **80.8 ± 0.6%** | **74.6 ± 0.2%** |
| Adam | 78.8 ± 0.1% | 72.0 ± 2.0% |
| AdamW | 70.4 ± 0.2% | 69.9 ± 0.3% |
| SGD + warm restarts | 63.2 ± 0.8% | 57.8 ± 0.6% |
| AdamW + reward-triggered restarts | — | 69.8 ± 0.7% |
| Greedy-only update (diagnostic) | 80.7 ± 0.4% | 75.6 ± 0.7% |

For reference, the paper reports 76% for NeuralBandit2. Our reproduced LinUCB and CTS reach 72.0%, in line with the paper (72% and 73%). Under drift, clipping and Adam improve both final accuracy and cumulative reward on all three seeds. Recovery time after each change is mixed: AdamW with reward-triggered restarts recovers fastest (about 111k rounds against 224k for SGD), while clipping and Adam recover more slowly than SGD. The full tables, with cumulative reward gap, learning speed and recovery time, are in `results/` and in the paper.

![Stationary optimization](results/fig_optimization_stationary.png)

Over 2.5M stationary rounds, clipping, Adam and the greedy-only update learn quickly and stay near 80%, while plain SGD and SGD with restarts level off near 63–64% (left). The cumulative reward gap to a fixed 93% reference grows about half as fast for clipping and Adam as for SGD (right).

## 7. Limitations
- **Reproduction gap.** Our NeuralBandit2 (64.0%) does not reach the published 76%, so our gains are measured against our own baseline, not the authors' implementation.
- **Three seeds**, and the optimizers use fixed learning-rate grids, not a matched tuning budget. Adam and AdamW use a different learning-rate grid from SGD, so each gain belongs to the optimizer's full configuration.
- **One dataset and one kind of drift.** The label rotations are abrupt and happen at fixed times, and the 500k restart schedule lines up with them by construction. We did not test gradual drift, delayed rewards or real recommendation logs.
- **The mechanism evidence comes from one instrumented seed**, and near-zero gradients can have causes other than saturation.
- **Recovery time** after a change is measured as a first threshold crossing, which can favour some methods. We report unrecovered changes separately.
- **We did not test** normalization layers, dropout or forgetting-aware versions of LinUCB and CTS.

## 8. References
1. E. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014, LNCS 8834, 374–381.
2. L. Li, W. Chu, J. Langford, R. E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010.
3. D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. ICLR 2015.
4. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019.
5. I. Loshchilov, F. Hutter. SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR 2017.
6. S. M. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction. ICML 2008.
7. S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013.
8. P. Auer, N. Cesa-Bianchi, Y. Freund, R. E. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Computing 32(1), 2002.
9. R. Pascanu, T. Mikolov, Y. Bengio. On the Difficulty of Training Recurrent Neural Networks. ICML 2013.
10. Forest CoverType dataset, UCI Machine Learning Repository, 1998.

Our code: https://github.com/xiaruh/NeuralBanditOptimization (commit `7769b2f`, the version described in the paper).
