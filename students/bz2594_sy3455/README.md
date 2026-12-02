# Bowen Zhao (bz2594) and Shijun Yu (sy3455): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
We keep the NeuralBandit committee (NB2 and NB3, EXP3 selection over 15 candidate networks) and modernize only its neural learner, with three changes: a hidden layer shared by all actions, a logit output trained with binary cross-entropy (BCE), and AdamW instead of SGD.

## 2. What I changed vs. NeuralBandit
- **Architecture (shared hidden layer).** In the baseline each candidate model has one sigmoid MLP per action. In our version each model has one MLP whose hidden layer is shared by all 7 output heads (hidden width = 7 × the baseline per-action width, about 6.3% more weights). Only the played action's head is updated, but its gradient also updates the shared layer.
- **Loss (logit + BCE).** The baseline minimizes the squared error of a sigmoid output. We train the output logit with binary cross-entropy, which removes the `o(1-o)` factor from the output gradient. Actions are ranked by their logits.
- **Optimizer (AdamW).** The baseline uses plain SGD with learning rates {0.01, 0.1, 1}. We use AdamW (β1 = 0.9, β2 = 0.999, ε = 1e-8, weight decay 1e-4) with learning rates {1e-3, 3e-3, 1e-2}.

| Change | Files |
|---|---|
| Baseline (reproduction of NB2, NB3, LinUCB, Random) | `reproduce/bandits.py`, `reproduce/run.py` |
| Shared hidden layer | `improvement/shared_committee/shared_hidden.py` |
| Logit + BCE | `improvement/logit_bce/logit_bce.py` |
| AdamW | `improvement/adamw/adamw.py`, `improvement/adamw/adamw_bandit.py` |
| Any combination of the three (ablation) | `ablation/ablation_bandit.py`, `ablation/run.py` |

## 3. Why I expected it to help
Each change targets one weakness of the baseline learner:
- **Sharing.** Independent per-action networks only learn from rounds in which their action is played, so rarely played actions get little feedback. A shared hidden layer is updated every round, whichever action is played, so features learned from any action are available to every head. Under a label permutation the useful input features stay the same, so a shared representation should also help after a shift. This is the idea behind multitask learning (Caruana, 1997).
- **BCE.** With a sigmoid output and squared error, a confident wrong prediction (output near 1, reward 0) gets almost no gradient because of the `o(1-o)` factor. Cross-entropy removes this factor (Golik et al., 2013), so predictions that become wrong after a label shift are corrected faster.
- **AdamW.** Fixed-step SGD is sensitive to the scale of the learning-rate grid. Adam's per-parameter step sizes (Kingma & Ba, 2015) reduce that sensitivity, and AdamW decouples weight decay from the adaptive step (Loshchilov & Hutter, 2019).

## 4. Setup and how to run my code
- Python version and dependencies: see `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run the commands below from the ablation directory **in our repo (not this submission repo)**. The main result (the ablation table and figures) is drawn from the per-seed regret curves stored in the `results/` folders, so it does not require rerunning the experiments:
  ```bash
  python ablation/plot.py
  ```
- Random seed(s) used: Random seed(s) used: seeds 0–9 for every configuration. The data order is fixed by a single shuffle with seed 0; each seed sets the network initialization and the random start position in the stream.
- Approximate run time: plotting from the stored results takes seconds. One 2.5M-round NB2 or NB3 run took about 0.3–3.8 hours on CPU in our AdamW experiment (4 runs in parallel), so a full rerun of all experiments takes many hours and should be parallelized with `--jobs`.

## 5. Data
- **Dataset:** UCI Forest Cover Type (Covertype), 581,012 rows, 54 attributes, 7 classes. `reproduce/data.py` downloads and preprocesses it automatically on the first run (stored in `reproduce/data/`).
- **Contexts:** each of the 10 continuous attributes is split into 5 equal-frequency bins and one-hot encoded; the 4 wilderness and 40 soil indicators are added, giving 94 binary features (12 active per row), as in Sec. 5 of the paper.
- **Actions:** the 7 cover-type classes.
- **Rewards:** 1 if the chosen action equals the true class, 0 otherwise. The learner only sees the reward of the action it played.
- **Stream:** the rows are shuffled once (seed 0), each run starts at a random position, and the data is replayed cyclically for T = 2.5M rounds.
- **Non-stationary stream:** the label at round t is replaced by `(y + floor(t / 500,000)) mod 7`, i.e. the classes shift circularly every 500,000 rounds (4 shifts). The learner gets no signal when a shift happens.
- **Metric:** regret against a fixed 93%-accuracy reference policy, `R_t = 0.93 t − (sum of rewards up to t)`, as in the paper. Online accuracy over the whole stream is `0.93 − R_T / T`.

## 6. Results
| Method | Stream | Final regret (mean ± std) | Online accuracy (mean ± std) | Reduction |
|---|---|---|---|---|
| NB2 (baseline) | stationary | 360,753 ± 6,511 | 78.6% ± 0.3 | – |
| NB2++ (Shared + BCE + AdamW) | stationary | **298,933 ± 2,646** | **81.0% ± 0.1** | 17.1% [16.2, 18.1] |
| NB3 (baseline) | stationary | 370,826 ± 5,439 | 78.2% ± 0.2 | – |
| NB3++ (Shared + BCE + AdamW) | stationary | **309,104 ± 3,106** | **80.6% ± 0.1** | 16.6% [15.8, 17.5] |
| NB2 (baseline) | non-stationary | 575,266 ± 43,244 | 70.0% ± 1.7 | – |
| NB2++ (Shared + BCE + AdamW) | non-stationary | **356,008 ± 5,096** | **78.8% ± 0.2** | 38.1% [35.3, 40.8] |
| NB3 (baseline) | non-stationary | 525,585 ± 8,324 | 72.0% ± 0.3 | – |
| NB3++ (Shared + BCE + AdamW) | non-stationary | **362,013 ± 6,896** | **78.5% ± 0.3** | 31.1% [30.1, 32.1] |

Add a plot (for example a regret curve) and say in one or two sentences what it shows.

## 7. Limitations
- **One benchmark.** All results come from one dataset (Covertype) with one deterministic drift process (label permutation). Relabeling keeps the input distribution fixed, which favors reusing a learned representation. Context drift, gradual or stochastic reward changes, delayed feedback and changing action sets were not tested. The finite dataset is replayed several times, so generalization to unseen contexts is not measured.
- **Attribution.** The shared model has 6.3% more weights and a wider hidden layer per head, so the sharing effect is not separated from the extra capacity. The AdamW switch changes the adaptive moments, the weight decay and the learning-rate grid at once; we did not test Adam without weight decay or a matched learning-rate study. The proposed mechanisms (representation reuse, less gradient saturation) are not measured directly.
- **Tuning.** We did not hold out a separate stream for tuning, so the reported settings do not come from an unbiased model-selection protocol.
- **Statistics.** Intervals reflect variation over 10 seeds on one fixed data order. Initialization and start position share one random generator, and the shared model draws more initial random numbers, so seeds are not paired across architectures.
- **Cost.** AdamW keeps moment estimates for every weight and updates inactive input rows too, so it is slower than the sparse SGD update.


## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- R. Allesiardo. NeuralBandit (Python package, version 0.1.2). https://github.com/rallesiardo/NeuralBandit
- L. Li, W. Chu, J. Langford, R. E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010. (LinUCB)
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. E. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM Journal on Computing, 2002. (EXP3)
- R. Caruana. Multitask Learning. Machine Learning, 1997.
- P. Golik, P. Doetsch, H. Ney. Cross-Entropy vs. Squared Error Training: A Theoretical and Experimental Comparison. Interspeech 2013.
- D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. ICLR 2015.
- I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019.
- J. Blackard. Covertype. UCI Machine Learning Repository, 1998.
- S. Yu, B. Zhao. COMS 4726 Neural Bandit Project (code). https://github.com/Bowen-Zhao9/COMS-4726-Neural-Bandit-Project

The full reference list is in the paper.
