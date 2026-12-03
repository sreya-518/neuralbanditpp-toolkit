# Rachel Wong (rw3024): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [`paper.pdf`](paper.pdf), *Uncertainty-Aware Exploration and Shifting-Expert Selection for NeuralBandit under Concept Drift*  
**Full project repository:** https://github.com/rchelwng/neuralbandit-plus

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rchelwng/neuralbandit-plus/blob/main/neuralbandit_drift_demo.ipynb)

## 1. Summary
I reproduced NeuralBandit's two committee versions (NB2, NB3) on Forest Cover Type with the paper's concept drift, and
then tested two changes meant to help them adapt after a drift: Thompson-style exploration using Monte-Carlo (MC)
dropout (H1), and EXP3.S instead of EXP3 for choosing between the committee's networks (H2). The reproduction is
within 1.1 accuracy points of the paper; EXP3.S lowered NB2's regret by 3.9% on Covertype (the lowest of any method)
and up to 38.5% on Shuttle, while MC dropout did not reliably help.

## 2. What I changed vs. NeuralBandit
- **Exploration (H1):** the paper explores with a fixed ε-greedy rate (γ = 0.005). I added MC-dropout Thompson
  sampling: for networks with ≥ 25 hidden units, each decision samples a dropout mask (p = 0.1) and plays the arm with
  the highest sampled score; the play probability needed by the paper's importance-weighted update (Eq. 1) is
  estimated from S = 4 extra dropout passes. Training also uses dropout.
- **Model selection (H2):** the paper's EXP3 over the 15 networks is replaced by EXP3.S, which adds a share
  α·e/M of the total weight to every model after each update (α = 1/T, fixed before the experiments), so a model
  that becomes good after a drift can regain probability quickly. In NB3 the same update is applied to every per-arm
  selector.
- **Reproduction detail:** the paper's Algorithm 3 does not say which of NB3's per-arm selectors learn each round.
  Updating only the played arm's selector collapses to 3.7% accuracy under drift; updating every selector (our
  reading of "update of each EXP3 weight vectors") gives 61.1% on the same runs and 73.0% without drift (paper: 73%).
- **Files:** `nbplus/committee.py` (NB1/NB2/NB3, EXP3/EXP3.S, MC dropout, the NB3 update rule),
  `nbplus/algos.py` (settings and defaults), `nbplus/baselines.py` (Banditron, LinUCB, CTS),
  `configs/extensions.json` (the 2×2 design).

## 3. Why I expected it to help
- **H1:** a fixed random exploration rate ignores how unsure each network is. Thompson sampling explores where the
  model is uncertain, and MC dropout is a cheap way to get uncertainty from a neural network (Gal & Ghahramani, 2016;
  compared for bandits by Riquelme et al., 2018). Expected: lower cumulative regret.
- **H2:** EXP3 competes with the best *fixed* model, but after a drift the best model can change. EXP3.S (Auer et
  al., 2002) is designed to track a best model that shifts over time. Expected: faster recovery after a drift.

## 4. Setup and how to run my code
- Python version and dependencies: Python 3.10+; see `requirements.txt` (NumPy, Numba, SciPy, scikit-learn,
  pandas, matplotlib, pytest).
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces the main results: tuning, reproduction, extensions, then all tables and figures):
  ```bash
  python scripts/run_all.py --workers 4
  ```
  Optional: `--ablations` for the ablations, `--extra pendigits shuttle` for the two extra datasets. Quick check
  first: `python -m pytest tests -q` (9 tests, about 1.5 minutes) and `python scripts/run_all.py --quick`
  (5-minute smoke test on synthetic data). Results go to `results/REPORT.md` and the figures and tables to `paper/`.
- Random seed(s) used: 0-9 for all reported results (10 runs; ablations use 0-4); 100-101 for tuning the baselines.
- Approximate run time: one 2.5M-round committee run takes 9.3-13.7 minutes on one laptop CPU core, a linear
  baseline about 0.6 minutes. Reproduction + extensions take about 12 core-hours (about 3 hours with 4 workers).

## 5. Data
- **Forest Cover Type** (UCI; 581,012 rows, 7 classes), as in the paper: each of the 10 continuous variables is
  recoded into 5 equal-frequency yes/no variables, plus the 4 wilderness and 40 soil indicators (94 binary features).
  **Pendigits** (10,992 rows, 10 classes) and **Shuttle** (58,000 rows, 7 classes) are prepared the same way.
- **Bandit problem:** each round one row is the context, the actions are the classes, and the reward is 1 if the
  chosen class is correct, 0 otherwise; only the chosen action's reward is observed. The shuffled data are replayed in
  a loop. **Concept drift:** the correct class shifts by one every 500,000 rounds on Covertype (T = 2.5M rounds) and
  every 200,000 rounds on Pendigits and Shuttle (T = 1M).
- **Regret** is measured against a reference network trained offline on the same features (86% accuracy on
  Covertype; the paper used a 93% classifier). Data are downloaded by `python scripts/prepare_data.py covtype`.

## 6. Results
Covertype with drift, final cumulative regret in thousands (lower is better), mean [95% bootstrap CI] over 10 seeds.
Full tables, recovery times and paired tests: `results/REPORT.md` and Section 6 of `paper.pdf`.

| Method | Final cumulative regret (×10³) | Accuracy, last 100k rounds (%) |
|---|---|---|
| NeuralBandit2 (baseline) | 510.6 [495.0, 533.4] | 68.3 [67.3, 69.2] |
| NeuralBandit3 (baseline) | 559.3 [536.9, 581.2] | 61.6 [60.6, 62.7] |
| LinUCB | 899.6 [884.8, 914.3] | 67.8 [66.9, 68.6] |
| **NB2 + EXP3.S (H2)** | **490.8 [484.9, 497.2]** | 68.3 [67.0, 69.4] |
| NB2 + MC dropout (H1) | 542.2 [533.4, 551.4] | 66.2 [65.0, 67.3] |
| NB2 + both | 523.7 [514.4, 533.6] | 66.6 [65.3, 67.7] |
| NB3 + EXP3.S (H2) | 576.3 [556.5, 598.4] | 61.1 [59.9, 62.4] |
| NB3 + MC dropout (H1) | 556.4 [534.4, 579.4] | 62.2 [60.7, 63.8] |

- **H1 not supported:** MC dropout raised NB2's regret by 6.2% and its mean recovery time by 51%; no clear effect on NB3.
- **H2 partly supported:** EXP3.S lowered NB2's regret by 3.9% (p = 0.020) and shortened NB3's recovery by 29%
  (240k → 170k rounds, p = 0.010). On Pendigits and Shuttle it lowered NB2's regret by 7.8% and 38.5%.
- All eight committee versions have 36-45% lower regret than LinUCB under drift (p = 0.002 each).

![Cumulative regret of the NB2 variants and LinUCB under drift](figures/fig_ext_nb2.png)

All four NB2 versions stay far below LinUCB, which jumps at every drift; NB2 + EXP3.S ends lowest. The paper's
Figure 1 counterpart (all baselines, with and without drift) is in [`figures/fig1_reproduction.png`](figures/fig1_reproduction.png).

## 7. Limitations
- The drift is a synthetic relabelling of the classes, not a change in the data itself.
- On the nearly separable Pendigits the committees mostly fail to recover after drifts (26 of 40 drifts not
  recovered for NB2) and Banditron is best; our likely explanation is the paper's quadratic loss with sigmoid outputs,
  whose gradient vanishes for confident outputs. A cross-entropy loss was not tested.
- Where the paper is silent (importance-weight clip at 100, NB3 selector feedback, baseline settings) we made choices
  that affect results; they are listed in the paper's appendix.
- The extra datasets are small and replayed about 91 times; MC dropout is only a rough estimate of uncertainty;
  NeuralUCB and NeuralTS were not run; comparisons are not corrected for multiplicity.
- A diagnostic shows the best single network also drops at every drift, so most of the recovery time comes from the
  networks relearning, which limits what any model-selection change can achieve.

## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. E. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Comput. 2002 (EXP3, EXP3.S).
- Y. Gal, Z. Ghahramani. Dropout as a Bayesian Approximation. ICML 2016 (MC dropout).
- C. Riquelme, G. Tucker, J. Snoek. Deep Bayesian Bandits Showdown. ICLR 2018.
- L. Li, W. Chu, J. Langford, R. E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010 (LinUCB).
- S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013 (CTS).
- S. M. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction. ICML 2008 (Banditron).
- Full reference list in `paper.pdf`.
