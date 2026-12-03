# Shiven Samant (ss7480): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
NeuralBandit never forgets. After a concept drift its EXP3 model-selection weights and its
networks still describe the old data, and the original paper reports 75,000 to 350,000
rounds to recover. I add two ways of forgetting on purpose to NeuralBandit3, discounted
EXP3 weights and a change-point reset triggered by a Page-Hinkley test on the rewards, and
measure on four kinds of drift when each one helps and what it costs when nothing drifts.
The reset cuts the rewards lost after an abrupt drift by 17% at no cost on stationary
data. It does not help with noisy rewards or gradual drift, and discounting costs more
than it gives.

The paper is [paper.pdf](paper.pdf). The same code with its commit history is at
https://github.com/shiven-samant/neuralbandit-pp.

## 2. What I changed vs. NeuralBandit
The project starts with a reproduction written from the paper (NeuralBandit1, 2 and 3 and
LinUCB), then adds two mechanisms. Both act on the model-selection layer of NeuralBandit3.

| change | what it does | files |
|---|---|---|
| Discounted EXP3 | Before each update every EXP3 weight is raised to a power rho < 1. Credit earned n rounds ago counts rho^n, so the weights remember about 1/(1 - rho) rounds. Tested with rho = 0.9999 and 0.999. | `nbpp/nonstationary/exp3.py` (`update`), the `rho` argument of `nbpp/algorithms/nb3.py` |
| Change-point reset | A Page-Hinkley test watches the observed rewards for a drop in their mean. On an alarm all EXP3 weights return to uniform and, for each action, the third of the models with the lowest weight is re-initialized. | `nbpp/nonstationary/page_hinkley.py`, `NeuralBandit3._forget` in `nbpp/algorithms/nb3.py` |

The two halves of the reset can be switched off one at a time (`reinit_frac=0`,
`reset_weights=False`), which is how the ablation is run.

Not changed: the networks (one hidden sigmoid layer, one network per action and model),
the exploration rule (gamma = 0.005), the committee of 15 models, and the compute per round
(every NeuralBandit3 variant evaluates 22 networks and updates 15).

The rest of the code is the reproduction and the evaluation harness:
`nbpp/models/committee.py` (the 15 x 7 networks, batched in numpy),
`nbpp/algorithms/nb2.py` (NeuralBandit1 and 2), `nbpp/algorithms/linucb.py`,
`nbpp/evaluation/streams.py` (the drift streams) and `nbpp/evaluation/metrics.py`.

One deviation from the paper's text. The paper divides each network step by the probability
of the played action. Implemented literally, NeuralBandit3 reaches 55.5% after 1M stationary
rounds, against 77.6% without the division: the large steps on exploration rounds saturate
the sigmoid outputs (`results/saturation.md`). The default here is the unweighted step
(`importance_weighted=False`). The literal update is kept as a switch and has its own row in
`results/table.md`.

## 3. Why I expected it to help
EXP3 weights accumulate over the whole history, so a model that was good before a drift
keeps being selected after it, and every network keeps the old mapping until gradient steps
overwrite it. Nothing in the method forgets.

The non-stationary bandit literature has three families of remedies: discounting old
observations, sliding windows (both analysed by Garivier and Moulines, 2011), and detecting
the change and restarting (Page, 1954; Gama et al., 2014). Forgetting has also been built
into EXP3 itself: EXP3.S (Auer et al., 2002), Rexp3 (Besbes et al., 2014) and EXP3.R
(Allesiardo and Féraud, 2015), which restarts EXP3 when a drift detector fires. My two
mechanisms are the first and third families applied to the model-selection layer of a
neural committee. The reset is closest to EXP3.R; because it sits on top of networks that
keep learning, it can also re-initialize some of them.

Three hypotheses were written down before the contribution runs:

| | hypothesis | outcome |
|---|---|---|
| H1 | Discounting alone shortens recovery on gradual (R2) and partial (R3) drift, most on R3 | Refuted on regret area, which rises on both |
| H2 | A reset shortens recovery on R0 and R2, at a cost in stationary regret from false alarms | Half confirmed: yes on R0 and R3, worse on R2, no false alarm and no stationary cost |
| H3 | Reset plus discount beats either alone | Refuted |

## 4. Setup and how to run my code
- Python version and dependencies: Python 3.11 or later, see `requirements.txt`. Tested with
  Python 3.12.2, numpy 2.5.5, scikit-learn 1.9.1, pandas 3.1.1, pyarrow 26.0.1,
  matplotlib 3.11.2, pyyaml 6.0.4, tabulate 0.10.0 and pytest 9.2.0.
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces the main result), from this folder:
  ```bash
  python reproduce.py
  ```
  This reruns NeuralBandit3 with and without the reset on R0 (10 runs of 1.5 million
  rounds) and prints the post-drift regret area and the adaptation time next to the
  reported values. The first call downloads Forest Cover Type through scikit-learn and
  encodes it into `data/`. `python reproduce.py 4` uses 4 worker processes (default 8).
- Other commands:
  ```bash
  python reproduce.py tables    # every table and figure of the paper from the tracked results/, seconds
  python reproduce.py all       # all 340 runs from scratch, then the tables and figures, several hours on 8 cores
  python -m pytest -q           # 12 harness tests, no download
  ```
- Random seed(s) used: 0, 1, 2, 3, 4 for every row of the main table and the ablation;
  0, 1, 2 for the NeuralBandit1 grid and the detector threshold sweep. The seed fixes the
  policy and the stream, so two policies run with the same seed see the same contexts,
  drift times and reward noise.
- Approximate run time: about 15 minutes for `python reproduce.py` on 8 cores of a 10-core
  Apple-silicon laptop (10 runs of about 6 minutes each). Seconds for `tables`, several
  hours for `all`.

## 5. Data
Forest Cover Type (UCI): 581,012 rows, 54 features, 7 classes, the benchmark of the
original paper.

- **Contexts.** As in the paper, each of the 10 continuous features is recoded into 5
  equal-frequency one-hot bins, which with the 44 binary features gives a 94-dimensional
  binary context.
- **Actions.** The 7 cover types.
- **Rewards.** 1 if the played action is the current label of the row, 0 otherwise. Only
  the reward of the played action is observed.
- **Stream.** The rows are shuffled once per seed and played in a loop.

| stream | rounds | drift |
|---|---|---|
| stationary | 1,000,000 | none |
| R0 (the paper's protocol) | 1,500,000 | every 500,000 rounds all labels shift circularly |
| R3 (partial) | 1,500,000 | every 300,000 rounds the labels of lodgepole pine and ponderosa pine (55% of rows) are swapped, then swapped back |
| R1 (noisy) | 1,500,000 | R0, with each observed reward flipped with probability 0.1 |
| R2 (gradual) | 1,500,000 | R0, with each relabelling phased in over 100,000 rounds |

## 6. Results
Mean ± sample standard deviation over 5 seeds. Regret area is the number of lost rewards
in the 100,000 rounds after a drift, in thousands, and is the primary metric. Adaptation
time is the number of rounds until accuracy is back within 2 points of its level before the
drift, in thousands. Lower is better for both.

| Method | Stationary accuracy % (last 100k rounds) | R0 post-drift regret area (k) | R0 adaptation time (k rounds) |
|---|---|---|---|
| LinUCB | 72.0 ± 0.2 | 85.9 ± 1.7 | 428.3 ± 37.0 |
| NeuralBandit1, best single network | 79.2 ± 0.3 | 51.4 ± 2.2 | 493.1 ± 15.4 |
| NeuralBandit2 | 78.3 ± 0.3 | 45.8 ± 5.0 | 257.1 ± 34.3 |
| NeuralBandit3 (baseline) | 77.6 ± 0.4 | 39.3 ± 3.5 | 241.5 ± 61.0 |
| NeuralBandit3 + discount 0.9999 | 75.0 ± 0.3 | 34.3 ± 0.3 | 151.4 ± 17.9 |
| NeuralBandit3 + reset (my Neural Bandit++) | 77.6 ± 0.4 | 32.8 ± 0.4 | 173.1 ± 19.1 |

Regret area on the other three streams:

| Method | R3 partial | R1 noisy | R2 gradual |
|---|---|---|---|
| NeuralBandit3 (baseline) | 28.4 ± 0.8 | 34.2 ± 0.4 | 44.9 ± 0.2 |
| NeuralBandit3 + discount 0.9999 | 28.8 ± 0.3 | 35.2 ± 0.2 | 45.8 ± 0.1 |
| NeuralBandit3 + reset | 27.6 ± 0.3 | 34.0 ± 0.3 | 46.3 ± 0.3 |

The full table is in `results/table.md`, with every run in `results/summary.csv`.

![Accuracy on R0](paper/figures/fig_r0.png)

Accuracy over the trailing 10,000 rounds on R0, mean over 5 seeds with a band of one
standard deviation; the dotted lines are the two drifts. Every policy drops when the labels
shift. NeuralBandit3 with the reset (orange) climbs back fastest among the policies that
keep their stationary accuracy, LinUCB (grey) needs several hundred thousand rounds, and
the best single network (brown) stays near 48% after the second drift.

What the runs show:

- **The reset helps on abrupt, noise-free drift only.** On R0 the regret area falls from
  39.3k to 32.8k (17%), and 10,000 rounds after a drift the policy is 23.5 points below its
  earlier accuracy where the baseline is 45.7 points below (`results/table_recovery.md`).
  The detector raised no false alarm in 5 million stationary rounds, so the stationary
  accuracy is unchanged.
- **The gain comes from the EXP3 weights.** Resetting the weights alone gives 33.0k on R0
  and 27.1k on R3, against 32.8k and 27.6k for the full reset. Re-initializing networks
  alone gives 36.3k and 28.2k (`results/table_ablation.md`).
- **Discounting costs more than it gives.** It lowers the loss a drift causes but raises
  the error rate in every round: 2.6 points of stationary accuracy at rho = 0.9999 and 3.9
  points at rho = 0.999.
- **The committee is what survives a drift.** The best single network beats both
  committees by 1 to 2 points on the stationary stream and does not recover from 9 of the
  10 full relabellings on R0 (61.6% overall accuracy, against 71.5% for NeuralBandit3).
- **Reproduction.** LinUCB reaches 72.0% (paper 72%), NeuralBandit2 78.3% (paper 76%) and
  NeuralBandit3 77.6% (paper 73%). NeuralBandit3 recovers from an R0 drift in 241,000
  rounds on average by the 2-point criterion, inside the published range.

## 7. Limitations
- **Where the method fails.** With 10% reward noise (R1) the reset makes no difference
  (34.0k against 34.2k). On gradual drift (R2) it raises 6.6 alarms per run for 2 drifts
  and is slightly worse than not forgetting (46.3k against 44.9k, in all 5 seeds), at every
  detector threshold from 25 to 400.
- **The extension is not in the networks.** Both mechanisms act on the EXP3 layer and on
  which networks are re-initialized. The architecture, the loss and the training step are
  the original ones.
- **No drift-aware competitor was run.** The baselines are the original paper's algorithms
  and an untuned LinUCB. EXP3.R, a sliding-window LinUCB and modern neural bandits such as
  NeuralUCB were not run, and Contextual Thompson Sampling and the Banditron from the
  original comparison were not reproduced.
- **One dataset, simulated drift.** The drift is a relabelling of Forest Cover Type, with
  one noise level, one ramp length and one swapped pair. Five seeds per row (three for the
  NeuralBandit1 grid and the threshold sweep), so differences of one or two standard
  deviations are suggestive only.
- **Detector settings.** The Page-Hinkley slack and the minimum gap between alarms were
  fixed before any run and never varied. Only the threshold was swept.
- **The reproduction is not exact.** NeuralBandit3 is 4.6 points above the published
  accuracy. The paper does not state its horizon or several implementation details, and I
  could not separate the effect of the horizon from the effect of my pinned choices
  (listed in section 5 of the paper).
- The forgetting mechanisms were added to NeuralBandit3 only, the reset ablation covers R0
  and R3 only, and the method has no regret bound, as in the original.

## 8. References
- Allesiardo, Féraud and Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014. arXiv:1409.8191.
- Allesiardo and Féraud. EXP3 with Drift Detection for the Switching Bandit Problem. IEEE DSAA 2015.
- Auer, Cesa-Bianchi, Freund and Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM Journal on Computing 32(1), 2002.
- Besbes, Gur and Zeevi. Stochastic Multi-Armed-Bandit Problem with Non-Stationary Rewards. NeurIPS 2014.
- Garivier and Moulines. On Upper-Confidence Bound Policies for Switching Bandit Problems. ALT 2011.
- Page. Continuous Inspection Schemes. Biometrika 41, 1954.
- Gama, Žliobaitė, Bifet, Pechenizkiy and Bouchachia. A Survey on Concept Drift Adaptation. ACM Computing Surveys 46(4), 2014.
- Li, Chu, Langford and Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010.
- Zhou, Li and Gu. Neural Contextual Bandits with UCB-based Exploration. ICML 2020.
- Blackard and Dean. Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types from Cartographic Variables. Computers and Electronics in Agriculture 24(3), 1999.
- Code: numpy, pandas, scikit-learn (`fetch_covtype` for the dataset), matplotlib. No NeuralBandit code was reused. The first author's 2020 PyTorch reimplementation of the base algorithm (github.com/TheAmazingElys/NeuralBandit) was read to check the update rule.
