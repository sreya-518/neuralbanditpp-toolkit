# Han Lyu (hl4067): Selector Forgetting in NeuralBandit2

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
Two or three sentences: what is your extension, in plain words? This project reproduces NeuralBandit2 and evaluates whether discounting
past selector scores helps a neural committee adapt to changing rewards.
Experiments compare the original selector with discounting, periodic
resets, EXP3.S, and a supplementary NeuralBandit3 implementation.


## 2. What I changed vs. NeuralBandit
- What part of NeuralBandit did you modify or add (architecture, exploration, update rule, features, etc.)?
I discount the selector's accumulated log-weights before incorporating
new reward feedback. Within each comparison, the neural architecture,
neural update rule, and exploration parameters remain unchanged.

- `nb2_experiments.py`: neural committee and discounted selector.
- `run_project.py`: primary reproduction and result verification.
- `selector_*.py`: tuning, controlled experiments, and evaluation.
- `nb3_comparison.py`: supplementary NB3 comparison.

## 3. Why I expected it to help
After rewards change, a previously successful configuration may no longer be the best choice. Accumulated historical scores can delay
switching. Discounting reduces the influence of older evidence, potentially helping the selector adapt faster.

This follows the idea of forgetting older observations in online
prediction, including discounted expert advice.

## 4. Setup and how to run my code

- Python version and dependencies: Python 3.9.6

- Install:
  Run the following command from the `students/hl4067/` directory:
  ```bash
  pip install -r requirements.txt
  ```

- Run (one command that reproduces your main result):
  ```bash
  python run_project.py
  ```
  This reproduces the primary comparison between original and discounted NeuralBandit2 under abrupt reward change, using IPW neural updates. Each method runs for 1,000,000 rounds per seed, with the change occurring after round 500,000. The dataset is downloaded automatically if needed, and outputs are saved in `results/primary_reproduction/`. This command covers the primary comparison rather than every supplementary experiment.

- Random seed(s) used: 100–109 for evaluation, giving 10 runs per method. Hyperparameters were selected separately using development seeds 10–12 and remain fixed during evaluation.

- Approximate run time: About 1 hour for all 20 runs on the original machine; runtime varies by hardware. Completed compatible runs are reused when the command is run again.


## 5. Data
The experiments use the Forest Cover Type dataset.

- Contexts: environmental features, encoded into 94 binary features.
- Actions: the seven cover-type classes.
- Reward: 1 for a correct prediction and 0 otherwise.
- Feedback: the learner receives only the selected action's reward.

Stationary, abrupt-change, and gradual-change environments are constructed using label remapping. Raw data and large per-round caches
are excluded from this submission; summary tables and lightweight plotting inputs are included.

## 6. Results
Primary metric: mean reward over rounds 500,001–600,000 after the abrupt
change. Values below are mean ± sample standard deviation across 10 evaluation seeds.

|         Method           | Post-change mean reward |
| ------------------------ | ----------------------- |
| Original NeuralBandit2   |    0.4174 ± 0.0411      |
| Discounted NeuralBandit2 |    0.4275 ± 0.0184      |

The paired improvement is 0.0101, with a 95% bootstrap confidence
interval of [-0.0150, 0.0332]. The interval includes zero, so this
experiment does not establish a reliable improvement.

Discounting improves tracking in the controlled frozen-predictor
experiment, but its benefit is less clear when the neural predictors
also continue learning.

![Online reward curves](figures/online_curves.png)

The figure compares selectors across stationary, abrupt, and gradual
environments under two neural update rules. Shaded bands show one
across-seed sample standard deviation.

Complete tables are in `reported_results/`; methods and supplementary
results are described in the project paper.

## 7. Limitations
- Evaluation uses one dataset with constructed reward drift.
- Preprocessing uses the full dataset, and streams revisit observations.
- The initial reproduction does not exactly match the original paper's numerical results.
- The primary online comparison does not establish a consistent benefit from discounting.
- NB3 uses a documented interpretation of the paper's selector update.
- Modern neural baselines such as NeuralUCB are not evaluated.
- Numerical results and runtime may vary across platforms.


## 8. References
- Allesiardo, Féraud, and Bouneffouf. 2014.
  *A Neural Networks Committee for the Contextual Bandit Problem.*
  https://arxiv.org/abs/1409.8191

- Chernov and Zhdanov. 2010.
  *Prediction with Expert Advice under Discounted Loss.*
  https://arxiv.org/abs/1005.1918

- Auer, Cesa-Bianchi, Freund, and Schapire. 2002.
  *The Nonstochastic Multiarmed Bandit Problem.*
  https://doi.org/10.1137/S0097539701398375
