# Beau Lin (bl3225): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
This project compares epsilon-greedy exploration with a Thompson sampling
variant in the NeuralBandit2 and NeuralBandit3 committees. The variant
combines neural reward predictions with an approximate residual model and uses
sampled scores to guide action selection.

## 2. What I changed vs. NeuralBandit
I reimplemented the committee methods and added an alternative action-selection
rule. Each candidate maintains a diagonal linear-Gaussian residual model for
each action, based on the context and an intercept. Its estimated residual mean
adjusts the neural prediction, and its estimated variance controls the sampled
scores. Repeated samples produce vote-based action probabilities, which are
mixed with a small uniform exploration probability.

## 3. Why I expected it to help
Epsilon-greedy explores uniformly rather than choosing which actions to explore
based on their estimated uncertainty. Thompson sampling uses sampled plausible
values to balance exploration and exploitation. This may focus
exploration on uncertain actions, although the residual adjustment also changes
the estimated rewards. The approach is inspired by contextual Thompson
sampling [2].

## 4. Setup and how to run my code
Run the following commands from this student directory for the main evaluation:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

By default, `main.py` runs the **non-stationary** experiment. To run the
stationary experiment, set `DRIFT_EVERY = 0` near the top of `main.py` before
running the same command.


Run the following commands for the ablations: 
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ablations.py
```

## 5. Data
I use the [UCI Forest Cover Type dataset](https://archive.ics.uci.edu/dataset/31/covertype). Each example's features are the context, and its seven possible labels
are the actions. The selected action receives reward 1 if it matches the label
and 0 otherwise. Only the selected action's reward is used for learning.

Each run begins at a random row and proceeds through the existing dataset
order, wrapping around if needed. The first ten continuous features are
standardized online using the current and previous observations, with the
standard-deviation denominator floored at 1, and the binary features remain
unchanged. The non-stationary experiment rotates the class labels every
25,000 rounds.

## 6. Results

| Method | Stationary regret | Non-stationary regret |
|---|---:|---:|
| Random | 85,717 ± 42 | 85,752 ± 77 |
| NeuralBandit2, epsilon-greedy | 34,063 ± 2,431 | 42,307 ± 5,165 |
| NeuralBandit2, Thompson variant | 25,655 ± 1,215 | 30,924 ± 1,711 |
| NeuralBandit3, epsilon-greedy | 57,098 ± 9,246 | 77,704 ± 8,134 |
| NeuralBandit3, Thompson variant | 29,564 ± 241 | 34,861 ± 2,456 |

![Stationary cumulative regret](cumulative_regret_stationary.png)
The stationary plot shows mean cumulative regret over time. In the saved
results, both Thompson variants have lower final mean regret than their
epsilon-greedy counterparts. The
[non-stationary plot](cumulative_regret_nonstationary.png) shows the same
ordering in the label-rotation experiment.

## 7. Limitations
- Results cover one dataset and five runs. The non-stationarity is simulated
  by label rotation. Other datasets, drift patterns, and more runs are needed
  to assess generality and variability.
- The residual model is only an approximate uncertainty model. The experiments
  do not isolate the effect of the residual mean adjustment from the effect of
  uncertainty-based action selection.
- This is not an exact reproduction of the original paper: preprocessing,
  evaluation settings, and the regret reference differ.

## 8. References
1. Allesiardo, R., Féraud, R., and Bouneffouf, D.
   [A Neural Networks Committee for the Contextual Bandit Problem](https://arxiv.org/abs/1409.8191).
   ICONIP, 2014.
2. Agrawal, S. and Goyal, N. Thompson Sampling for Contextual Bandits with
   Linear Payoffs, 2012.
3. [UCI Machine Learning Repository: Forest Cover Type](https://archive.ics.uci.edu/dataset/31/covertype).
