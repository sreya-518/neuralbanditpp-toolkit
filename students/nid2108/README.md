# Nicole Donzella (nid2108): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [`paper.pdf`](paper.pdf), "Adapting NeuralBandit to Respond More Quickly to Environmental Change with
Drift-Triggered Re-learning"  
**Standalone repository:** https://github.com/nicoledonzella/neural-bandit-environmental-relearning

## 1. Summary
I reproduced NeuralBandit1/2/3 and the paper's three baselines, then added a **drift-triggered re-learning** add-on.
A drift detector watches how far the model's reward predictions are from the rewards it actually receives. When they
diverge, the model resets its output layers and briefly retrains on recent data. On the paper's drift experiment,
this cuts NB2's cost of drift by 69% and its final cumulative regret by 24%. Without drift, results are unchanged.

## 2. What I changed vs. NeuralBandit
- **Reproduction:** NB1, NB2 and NB3, plus Banditron, LinUCB and CTS, written from the paper as numba kernels.
  - **One deviation:** the network update is not divided by the probability of the played action (the paper's
    Eq. 1). With γ = 0.005, that factor makes exploratory updates about 1,400× larger. The sigmoid units then
    saturate and the policy collapses (NB2 63.8%, NB3 31.8%). Evidence: `docs/baselines.md` §4.
- **Extension, the add-on** (off by default; works with NB1, NB2 and NB3):
  1. **Detect:** two Page-Hinkley tests run on the residual (predicted reward for the played action − observed
     reward). A fast test (δ = 0.2, λ = 10) catches sudden changes. A slow test catches gradual ones (δ = 0.01,
     λ = 50; for NB3, whose residual is noisier, δ = 0.02, λ = 200).
  2. **Re-learn:** on an alarm, re-initialize every network's output layer. Then, for 50,000 steps, make 4 extra
     SGD updates per step on samples replayed from a 20,000-sample buffer of post-alarm data (experience replay).
- **Files:**
  - `src/nbandit/algos/neural.py`: the NeuralBandit kernel, detector, reset and replay.
  - `src/nbandit/detectors.py`: an offline Page-Hinkley implementation and alarm scoring.
  - `src/nbandit/env.py`: the drift streams.
  - `src/nbandit/metrics.py`: the metrics.
  - `run_main_result.py`: the one-command reproduction.

## 3. Why I expected it to help
- **The gap is in the paper's own results.** NB2 and NB3 need 75,000–350,000 steps to recover after each drift,
  while the much simpler Banditron recovers almost at once. In advertising, that lag means serving yesterday's
  winning ad and burning budget.
- **My diagnosis traced the lag to the output layers.** Testing resets at the true drift times on validation seeds
  showed that the slow recovery comes mainly from stale, overconfident output layers. The output weights keep
  growing over the run. This is a form of loss of plasticity (Dohare et al., 2024).
- **The committee is a secondary cause.** EXP3's lock-in on one model matters less, and extra exploration doesn't
  help.
- **So the add-on targets the cause directly:**
  - A change detector (Page, 1954) decides *when* to act, so nothing changes while the stream is stable.
  - An output-layer reset removes the stale confidence.
  - Experience replay (Lin, 1992) makes the most of the few post-drift samples.

## 4. Setup and how to run my code
- **Python version and dependencies:** Python ≥ 3.11 (developed on 3.14.0, macOS on Apple Silicon). Exact versions
  are pinned in `requirements.txt`.
- **Install:**
  ```bash
  cd students/nid2108
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Run** (one command that reproduces the main result):
  ```bash
  python run_main_result.py
  ```
  It downloads the dataset (with a checksum check) and runs NB2 with and without the add-on on the paper's drift
  stream and on the no-drift stream. It then prints the results table and writes:
  - `results/summary/main_result.md`
  - `results/figures/main_result_regret.png`

  Add `--models NB1 NB2 NB3` for all three variants. Finished runs are skipped on a re-run.
- **Random seeds:**
  - Test seeds 0–19 for all reported results. Each seed sets the network initialization, exploration, and the
    stream's random start position.
  - The data shuffle uses seed 0.
  - The add-on was designed and tuned only on validation seeds 100–104.
- **Approximate run time:** about 10 minutes for the default command (80 runs of 2.5M steps, about 100 s each, on
  14 parallel workers on an Apple M5 Pro). With `--models NB1 NB2 NB3` it takes about 20 minutes. Use `--workers N`
  to set the number of processes.
- **Full evaluation** (all streams, baselines and ablations; 1,060 runs, about 75 minutes):
  ```bash
  pip install -e .
  for s in stationary abrupt gradual partial recurring; do python scripts/run_experiment.py experiments/test_$s.yaml; done
  python scripts/final_report.py
  ```
  This writes `results/summary/final_report.md`. The reproduction of the original paper (`experiments/stationary.yaml`
  and `nonstationary.yaml`, then `scripts/analyze.py`) is described in `docs/baselines.md`.
- **Tests:** `pytest`, about 4 s. They include step-by-step equivalence checks of every kernel against a plain
  NumPy implementation of the paper's equations.

## 5. Data
**Dataset.** UCI Forest Cover Type: 581,012 rows, 7 cover-type classes. It is downloaded automatically and is not
committed.

**Contexts.**
- Each of the 10 continuous variables is split into 5 equal-frequency bins and one-hot encoded.
- The 4 wilderness-area and 40 soil-type indicators are kept as they are.
- That gives 94 binary features, as in the paper.

**Bandit problem.**
- **Actions:** the 7 classes.
- **Reward:** 1 if the chosen class is correct, else 0. Only the played action's reward is revealed.
- **Stream:** the data is shuffled once and played in a loop for 2.5M steps, starting at a random position per seed.

**Drift.** The paper's setting swaps the classes in a circular cycle (1→2, …, 7→1) every 500,000 steps, which gives
4 drifts. I also tested three harder variants:
- **gradual:** each swap phased in over 100k steps.
- **partial:** only 3 classes change.
- **recurring:** A → B → A.

**Regret.** Measured against a constant 93% reference accuracy, as in the paper. A random forest fit on the full data
reaches 93.4%.

## 6. Results
**Main result:** the paper's drift stream (circular class swap every 500k steps), 2.5M steps, mean ± std over 20 test
seeds.

| Method | Final cumulative regret | Cost of drift | Recovery time (steps) | Final accuracy |
|---|---|---|---|---|
| NeuralBandit2 (baseline) | 554,600 ± 30,500 | 196,300 ± 28,100 | 241,700 ± 64,300 | 71.7 ± 1.1% |
| **NB2 + re-learning (mine)** | **419,900 ± 4,800** | **61,500 ± 5,000** | **75,600 ± 14,500** | **78.6 ± 0.4%** |
| NeuralBandit1 (baseline) | 882,200 ± 114,200 | 453,100 ± 114,500 | 220,200 ± 112,800 | 64.1 ± 9.2% |
| NB1 + re-learning | 478,900 ± 4,300 | 49,900 ± 5,300 | 71,100 ± 17,200 | 75.9 ± 0.6% |
| NeuralBandit3 (baseline) | 774,500 ± 42,400 | 197,600 ± 43,900 | 231,100 ± 55,400 | 68.2 ± 1.5% |
| NB3 + re-learning | 622,900 ± 6,600 | 46,000 ± 14,500 | 41,200 ± 9,600 | 69.9 ± 1.1% |

**How to read the metrics:**
- **Cost of drift:** a model's regret on the drift stream minus its regret on the same seed without drift. It
  isolates the damage caused by drift.
- **Recovery time:** the median over the 4 drifts of the steps until the trailing 10k-step accuracy is back within
  2 points of its pre-drift level.
- **Final accuracy:** accuracy over the last 100k steps.
- **Significance:** every add-on vs baseline difference above is significant (paired t-test over the 20 seeds,
  p < 0.001).

**Without drift, nothing changes.** NB2's final regret is 358,400 vs 358,500, and accuracy is 81.4% for both. The
add-on raised 2 false alarms in 60 no-drift runs.

![Cumulative regret, NB1/NB2/NB3 with and without re-learning](results/figures/main_result_regret.png)

**What the plot shows.** The curves coincide until the first drift. After each drift, the original models' regret
bends sharply upward and stays steeper for hundreds of thousands of steps. With re-learning, the curves barely bend,
so the gap widens at every drift. The add-on also makes results far more consistent across seeds: the std of final
regret shrinks about 6× for NB2.

**More results:**
- **Other drift types:** the add-on also lowers the cost of drift on the gradual, partial and recurring streams.
- **Ablations:** without replay, the cost of drift is 47% higher; with the detector replaced by the true drift times,
  results are the same.
- **Comparison with the original Figure 1:** `results/figures/regret_vs_paper.png`.
- **Where to find them:** `results/summary/final_report.md` and `docs/extension.md`.

**Reproduction check** (accuracy on the last 100k predictions, no drift, 10 seeds):

| | NB1 | NB2 | NB3 | Banditron | LinUCB | CTS |
|---|---|---|---|---|---|---|
| Mine | 78.5% | 81.4% | 73.4% | 58.6% | 72.0% | 72.0% |
| Paper | – | 76% | 73% | 57% | 72% | 73% |

The committee models need 60k–436k steps to recover after a drift, which matches the paper's 75k–350k.

## 7. Limitations
- **Gradual drift is only partly handled.** NB2's cost of drift falls by just 12%. The fast test never fires on a
  slow change, and the slow test fires late. With the detector replaced by the true drift times, a single reset at
  the start of the transition helps even less (−6%).
- **The detector needs per-model calibration.** NB3's residual is about twice as noisy as NB2's. NB2's thresholds
  gave NB3 37 false alarms on no-drift data, so NB3 needed its own slow-test setting.
- **Small drifts are often missed.** On the partial stream, 22 of the 80 drifts go undetected for NB2.
- **The thresholds sit close to a false-alarm cliff.** The chosen fast-test setting had 0 false alarms on validation,
  but more sensitive settings start producing them.
- **NB3 still recovers slowly.** Even after a reset, its final accuracy gain is small (68.2% → 69.9%).
- **Scope:**
  - The evaluation uses one dataset.
  - The drift is simulated by relabeling classes, so it is concept drift in the reward rules, not a change in the
    contexts.
  - I didn't compare against newer neural bandits (NeuralUCB, NeuralTS) or always-on forgetting methods (for example
    discounted or sliding-window bandits).
- **The reproduction has some differences.** Its NB2 reaches higher accuracy than the paper's (81.4% vs 76%), and
  under drift NB2 beats NB3, while the paper reports the reverse. The paper doesn't give its stream length, baseline
  hyperparameters or several update details. I fixed these choices before running the extension (see
  `docs/baselines.md`).

## 8. References
- Allesiardo, Féraud, Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
  arXiv:1409.8191.
- Auer, Cesa-Bianchi, Freund, Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Computing, 2002 (EXP3).
- Kakade, Shalev-Shwartz, Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction. ICML 2008 (Banditron).
- Li, Chu, Langford, Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010
  (LinUCB).
- Agrawal, Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013 (CTS).
- Page. Continuous Inspection Schemes. Biometrika, 1954 (Page-Hinkley / CUSUM test).
- Lin. Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching. Machine Learning, 1992
  (experience replay).
- Dohare et al. Loss of Plasticity in Deep Continual Learning. Nature, 2024.
- Blackard, Dean. Covertype dataset, UCI Machine Learning Repository.
- The first author's partial, unofficial code (github.com/TheAmazingElys/NeuralBandit) was used only to cross-check
  preprocessing; this implementation is written from the paper.
