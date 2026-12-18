# Mutian Li (ml5308) and Chenchen Ma (cm4671): Neural Bandit++ extension

**Course:** Deep Learning for Data Science

**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary

We reproduce NeuralBandit on Forest Covertype and propose LLM + LinUCB for news topic selection under bandit feedback. The extension starts with topic scores from a frozen language model and uses feedback to learn when to adjust those scores and which topics to explore. On AG News, it outperforms LinUCB and the NeuralBandit2 baseline, while the frozen LLM-only policy achieves the highest accuracy.

## 2. What I changed vs. NeuralBandit

The four neural methods use the NB2 committee and retain EXP3 for selecting a committee member. The modifications affect how that member scores and selects actions and how its neural scores are trained.

| Method | Action score and selection |
|---|---|
| NB2 | Neural score with epsilon-greedy selection. |
| NB2-UCB | Neural score plus a count-based UCB bonus. Select the action with the highest combined score. |
| LLM-NB2 | Frozen Qwen score plus a learned neural correction, with epsilon-greedy selection. |
| LLM-NB2-UCB | Frozen Qwen score plus a learned neural correction and a count-based UCB bonus. Select the action with the highest combined score. |
| LLM-only | Select the action with the highest frozen Qwen score. |

For each context, Qwen2.5-0.5B-Instruct scores the seven cover types using one Yes/No question per type. The hybrid methods add a neural correction to each frozen score. After observing reward for the chosen action, they train the correction toward the observed reward minus the frozen Qwen score. EXP3 receives the observed binary reward.

The UCB bonus depends on how often an action has been selected. The UCB variants use deterministic action selection conditional on the chosen committee member, so the conditional action probability used in the neural update is one.

The [extension implementation](extension/) contains the C++ bandit policies and Python scripts for data preparation, Qwen scoring, evaluation, and plotting. The [reproduction implementation](reproduction/) contains the independent paper-scale experiments and diagnostics.

## 3. Why I expected it to help

Frozen Qwen scores give the learner a starting estimate before receiving online rewards. The neural correction can adjust that estimate when observed rewards disagree with Qwen. The count-based bonus encourages the learner to try less-selected actions. The five-method comparison lets us see how each addition affects reward with and without a change in the reward mapping.

## 4. Setup and how to run my code

### Covertype extension using the included Qwen cache

Use Python 3.10 or newer and a C++17 compiler. Run the following commands from the repository root. The prepared input `fresh_10000.bin` and its matching cache `fresh_10000_qwen.sqlite` are included. Both experiments reuse the cache and can skip Qwen inference.

```bash
cd extension
python -m pip install -r requirements.txt matplotlib

# Stationary control
python run.py fresh_10000.bin --cache fresh_10000_qwen.sqlite \
  --rounds 10000 --drift-interval 0 \
  --seeds 101 102 103 104 105 106 107 108 109 110 \
  --output rerun_stationary
python plot_results.py rerun_stationary

# Drift experiment
python run.py fresh_10000.bin --cache fresh_10000_qwen.sqlite \
  --rounds 10000 --drift-interval 5000 \
  --seeds 101 102 103 104 105 106 107 108 109 110 \
  --output rerun_drift
python plot_results.py rerun_drift
```

### Optional Qwen rescoring

From `extension/`, install the LLM dependencies and write scores to a new cache. To evaluate those scores, pass the new filename to `--cache` in the commands above.

```bash
python -m pip install -r requirements-llm.txt
python score.py fresh_10000.bin rescored_qwen.sqlite
```

### Forest Covertype paper-scale reproduction

From the repository root, run these commands in Bash.

```bash
python -m pip install -r requirements.txt
cd reproduction
ROUNDS=2500000 SEED_COUNT=10 WORKERS=32 python neuralbandit_gcp.py
ROUNDS=2500000 SEED_COUNT=10 python neuralbandit_baselines.py
ROUNDS=100000 SEED_COUNT=3 python neuralbandit_diagnostics.py
python plot_reproduction.py
```

The main experiments use seeds 42–51, and the diagnostics use seeds 42–44. We used Google Cloud machines with 32 vCPUs for the neural runs and 64 vCPUs for the baselines and diagnostics. On PowerShell, set each environment variable separately, for example `$env:ROUNDS = "2500000"`.

## 5. Data and evaluation

Each context describes a forest plot. The seven actions correspond to the seven cover types. The learner receives a reward of one if its chosen action matches the currently rewarded class and zero otherwise. It observes only the reward for its chosen action.

The extension uses 10,000 rows from a deterministic Covertype shuffle with seed `20261126`, after skipping the first 4,000 rows used in earlier experiments. For each evaluation seed, all five methods encounter the same row order in both conditions. The stationary control uses a fixed reward mapping throughout. The drift experiment uses that same mapping for rounds 1–5,000 and switches it at round 5,001. The separate paper-scale reproduction uses its own protocol.

## 6. Results

### Covertype extension

Reward rates are percentages averaged across ten seeds. The final window covers rounds 9,001–10,000.

| Method | Stationary overall | Drift overall | Stationary final 1,000 | Drift final 1,000 |
|---|---:|---:|---:|---:|
| NB2 | 46.44% | 38.94% | 48.02% | 35.50% |
| NB2-UCB | **59.92%** | 55.04% | **66.77%** | **63.55%** |
| LLM-NB2 | 40.15% | 34.84% | 43.11% | 32.40% |
| LLM-NB2-UCB | 59.43% | **55.52%** | 65.34% | 63.26% |
| LLM-only | 24.22% | 20.02% | 24.30% | 16.31% |

The UCB variants had the two highest mean reward rates in both conditions. Relative to NB2-UCB, LLM-NB2-UCB gained 3.73 percentage points in the shared first 1,000 rounds. Across the full run, it trailed NB2-UCB by 0.49 points in the stationary control and led by 0.48 points with drift. Both UCB variants recovered to about 63% reward in the final 1,000 rounds of the drift experiment.

- [10,000-round stationary results](extension/results/10000_results/)
- [10,000-round drift results](extension/results/10000_drift_results/)
- [3,000-round pilot results](extension/results/3000_results/)

![Rolling reward rates by method in the 10,000-round Covertype drift experiment](extension/results/10000_drift_results/rolling_reward.png)

### Paper-scale reproduction

The stationary late-window accuracies for Banditron, CTS, and LinUCB were 56.33%, 71.87%, and 72.04%. Our NB2 and NB3 reached 63.57% and 39.98%, compared with the published 76% and 73%. See the [reproduction summary](reproduction/reproduction_figures/reproduction_summary.csv) and [regret curves](reproduction/reproduction_figures/reproduction_regret.png).

## 7. Limitations

- The extension uses one dataset, one frozen language model, and one reward switch. Results may vary with other datasets, models, or drift schedules.
- The ten seeds reuse the same 10,000-row pool. The means describe this experiment, and the small differences between the two UCB variants warrant further evaluation.
- The UCB comparison changes both action selection and the conditional action probability used in the neural update. Its measured effect reflects both changes.
- The paper-scale reproduction is partial. The reasons for the NB2 and NB3 performance gaps remain unresolved.

## 8. References

- Allesiardo, Féraud & Bouneffouf (2014). *A Neural Networks Committee for the Contextual Bandit Problem*. [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [UCI Forest Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype)
