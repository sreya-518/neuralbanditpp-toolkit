# Kush Momaya (kkm2164): Neural Bandit++ extension

**Course:** Deep Learning for Data Science
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)
**Paper:** `Deep_Learning_Final_Project.pdf` (ACM sigconf, 8 pages)

## 1. Summary
NeuralBandit adapts when the environment changes, but it keeps no memory, so it relearns a regime from scratch every time
the regime returns. My extension adds a CUSUM change detector, a small library of past models, and a probing step that
recalls a stored model only if it plays well on live data. If no stored model fits, the agent starts a new one. On a
Forest Cover stream whose label mapping recurs, it saves 10.2% of cumulative regret compared to NB2 (14.2% with a fresh
spawn), and on a regime-switching game it saves 76.5%.

## 2. What I changed vs. NeuralBandit
- **Added:** a one-sided CUSUM detector on a loss signal (reward by default; reward-model error and opponent surprise as options), a bounded LRU model library that snapshots the whole NB2 committee at each alarm, on-policy probing (play each stored model for 100 rounds and recall it if its hit rate recovers 60% of the skill above chance it had when stored), and a spawn rule (continue from the old weights, or reset to initial weights with `F1`).
- **Left unchanged:** NB1, NB2, NB3 and EXP3 (`algorithms/bandits.py`). The extension wraps NB2.
- **Files:** `nonstationarity/extension.py` (detector, library, probing, agent factory), `nonstationarity/envs.py` (regime-switching game).
  Experiments and analysis: `evaluation/` (`run.py`, `run_game.py`, `analysis.py`, `stats.py`), figures: `visualizations/`.

## 3. Why I expected it to help
When a regime recurs, NB2 first has to unlearn the previous mapping and then relearn the returning one (about 10k steps on a revisit and 17k on a new mapping in my runs). A stored model has already paid that cost. Scoring stored models on logged data does not work, because right after a change the logged data is mostly failures of the old policy, so every model looks alike. Probing on live data measures how each model plays now. CUSUM is the classical sequential change test (Page, 1954); related work on detection-based restarts is cited in the paper.

## 4. Setup and how to run my code
- Python 3 with the dependencies in `requirements.txt` (PyTorch, NumPy, Matplotlib; no scikit-learn).
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces the game result, tables and figure):
  ```bash
  bash reproduce.sh
  ```
- Random seeds: 0, 1, 2 for `reproduce.sh`. The paper uses seeds 0 to 9 for the game, 0 to 4 for the extension on Forest Cover (0 to 2 for the library-size and probe-length ablations) and 0 to 9 for NB2.
- Approximate run time: Running reproduce.sh takes about 7 minutes to reproduce the main results of the CUSUM method with variations and base nb2 in the game setting. One 2.25M-step Forest Cover run takes about 8 minutes on a single thread.
- Full Forest Cover reproduction (optional, hours): see the commands in the paper's reproducibility section and below.
  ```bash
  source env.sh
  python evaluation/run.py --algo random,banditron,linucb,cts,nb1,nb2,nb3 --steps 2250000 --runs 10
  python evaluation/run.py --algo nb2,nb2_reset,nb2_cpm,nb2_cpm_F1,nb2_oracle_cpm --steps 2250000 --runs 5 --drift_every 250000 --shifts 0,1,2
  python evaluation/analysis.py --steps 2250000 --drift_every 250000 --shifts 0,1,2
  ```

## 5. Data
- **Forest Cover (UCI covertype):** downloaded automatically on first run. The 10 continuous features are discretised into 5 equal-frequency bins and combined with the 44 binary features, giving 94 binary inputs; the 7 classes are the arms. Reward is 1 if the chosen arm is the true class. Drift rotates the labels (class swap every 500k steps in the original paper's setting; shifts 0, 1, 2 every 250k steps in my recurring schedule).
- **Regime-switching game (`nonstationarity/envs.py`):** K = 4 actions against an oblivious opponent with Markov regimes. The context is the opponent's previous action (one-hot), the best response pays 0.9 and other arms 0.1, and the regime changes every 25k steps. Regret is the exact pseudo-regret.

## 6. Results
Game, T = 300k, 10 seeds (cumulative pseudo-regret, mean ± std over seeds; lower is better):

| Method | Cumulative pseudo-regret | Saving vs NB2 |
|---|---|---|
| NeuralBandit (NB2, baseline) | 22,046 ± 3,283 | -- |
| NB2 + reset on alarm | 9,105 ± 345 | 58.7% |
| NB2 + memory | 10,996 ± 1,205 | 50.1% |
| **My Neural Bandit++ (memory + fresh spawn)** | **5,184 ± 135** | **76.5%** |
| Oracle change points (ceiling) | 4,836 ± 179 | -- |

Forest Cover, recurring schedule (paired regret saving vs NB2, 5 seeds; NB2 has about 430k regret):

| Method | Saving vs NB2 |
|---|---|
| NB2 + reset on alarm | 3,669 (0.9%, not significant) |
| NB2 + memory | 43,850 (10.2%, significant) |
| **My Neural Bandit++ (memory + fresh spawn)** | **61,284 (14.2%, significant)** |

On the original non-recurring class-swap drift (6 seeds) the extension is indistinguishable from NB2 (-548, standard error 7,220).

![Game regret](figures/game_regret.png)

Left: cumulative pseudo-regret. Right: rate of playing the best arm. Memory with a fresh spawn follows the oracle closely and recovers fastest after each change.

![Recurring Forest Cover](figures/recur_overview.png)

Once a mapping has been seen, the memory agents recover almost at once while NB2 relearns it.

## 7. Limitations
- The opponent is oblivious (it does not react to the agent), so the results do not cover adaptive adversaries.
- One recurring structure (three regimes in a fixed cycle) and one dataset.
- Few seeds on Forest Cover (5, and 3 for the ablations), so the paired tests have few degrees of freedom.
- NB2 already recovers fast, which bounds the gain (about 3.6k reward per change for memory).
- The library must hold at least as many entries as there are recurring regimes (S = 1 and 2 recall nothing on a 3-regime cycle).
- The reproduction is partial: Banditron, LinUCB, CTS and NB2 match the original paper, but NB3 is best in my runs where the paper has NB2.
- The extension is applied to NB2 only.

## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. Schapire. The nonstochastic multiarmed bandit problem. SIAM J. Comput. 2002.
- E. S. Page. Continuous inspection schemes. Biometrika 1954.
- UCI Machine Learning Repository, Covertype dataset.