# NeuralBandit under repeated concept drift

A reproduction and extension of **NeuralBandit** (Allesiardo, Féraud, Bouneffouf, *A Neural Networks
Committee for the Contextual Bandit Problem*, [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)),
studying how it recovers when the reward mapping keeps changing.

## Summary

The original method was evaluated on one dataset. We reproduce it and test it on **three datasets**
(Forest Cover Type, MNIST, Statlog Shuttle) under **repeated concept drift**: every 5,000 steps all class
labels rotate by one. Each run has 100,000 steps (19 recoverable drifts) and 5 seeds. We ask whether simple
design choices help (the hidden-layer activation and the two exploration rates), and how NeuralBandit
compares with simple baselines.

## What we changed, and why

| Change | Why |
|---|---|
| Configurable hidden-layer activation (`sigmoid`, `relu`, `tanh`, `leaky_relu`) | Test whether the original sigmoid limits recovery from drift |
| Multi-dataset support and label-rotation drift for any number of classes (`datasets.py`) | Check that findings are not specific to Forest Cover Type |
| Parallel multi-seed runner (`run_experiments.py`) | Report means and 95% intervals instead of single runs |
| Baselines: random, majority-class oracle, context-free sliding window, LinUCB, sliding-window LinUCB (`baselines.py`) | Judge NeuralBandit against simple methods, including ones that forget |
| No-drift control (`--stationary`) | Separate "can learn the dataset" from "can adapt to drift" |
| Analysis report (`.qmd`): recovery detection, tables, paired comparisons, figures | One reproducible pipeline from run files to the paper's tables |
| Optional forgetting (EXP3 discounting, network window) in the model script | Proposed extension; implemented but **not evaluated** in the reported results |

## Run it

Prerequisites: Python 3 with `pip install -r requirements.txt`. For the reports also Quarto, R (packages
`tidyverse`, `knitr`, `scales`) and a LaTeX installation (for example TinyTeX).

```
python run_all.py
```

This runs the NeuralBandit conditions, the baselines and the no-drift control on all three datasets,
summarizes the control, and renders one report per dataset. It can take many hours; finished runs are skipped,
so you can stop it and run the same command again.

* **Quick test (minutes):** `python run_all.py --quick` runs the whole pipeline on the small `digits`
  dataset with 20,000 steps, 2 seeds and 3 conditions.
* **See the commands only:** `python run_all.py --dry-run`
* Options: `--datasets mnist shuttle`, `--forgetting` (adds the experimental forgetting variants),
  `--skip-reports`.
* Single run example:
  `python neuralbandit3_improvingactivation.py --dataset mnist --activation tanh --gamma-model 0.01 --steps 100000 --drift-every 5000 --output out.csv`

Outputs: `results/<dataset>/` (one CSV per run), `results_stationary/`, `analysis/<dataset>/` (summary and
paired tables), `figures/<dataset>/`, and `report_<dataset>.pdf`.

## Repository layout

| File | Purpose |
|---|---|
| `neuralbandit3_original.py` | Reproduction of NeuralBandit |
| `neuralbandit3_improvingactivation.py` | Our extension (activation, datasets, optional forgetting) |
| `datasets.py`, `baselines.py` | Dataset loaders; baselines |
| `run_all.py`, `run_experiments.py`, `stationary_summary.py` | One-command pipeline, parallel runner, no-drift summary |
| `NeuralBandit_Metric_Mapping.qmd` | Analysis report |
| `neuralbandit_paper.tex`, `references.bib` | Paper source |

## Results (summary)

Mean rolling reward over 100,000 steps, 5 seeds (random action: 0.144 / 0.099 / 0.143).

| | Forest Cover Type | MNIST | Shuttle |
|---|---|---|---|
| NeuralBandit, sigmoid (original) | 0.229 | 0.111 | 0.334 |
| NeuralBandit, best variant | 0.325 (leaky ReLU) | 0.134 (tanh, gamma_model = 0.01) | 0.607 (tanh, gamma_model = 0.01) |
| Context-free sliding window | 0.417 | 0.103 | 0.585 |
| LinUCB | 0.332 | 0.133 | 0.382 |
| Sliding-window LinUCB | **0.520** | **0.481** | **0.841** |

* ReLU, tanh and leaky ReLU earn more than sigmoid on all three datasets, but most differences are within the
  uncertainty of five seeds; the clearest are leaky ReLU on Forest Cover Type and tanh on MNIST and Shuttle.
* A control without drift shows the activations also learn better without drift, so the advantage is mostly
  general learning, not drift-specific.
* The exploration rates matter little.
* Baselines that forget old data beat every NeuralBandit variant, which points to forgetting as the most
  promising extension.

## Limitations

* Five seeds per condition; no correction for multiple comparisons.
* One drift pattern (cyclic label rotation every 5,000 steps).
* The recovery metric detects a rebound in the rolling reward and can fire by chance when reward is near
  random (notably on MNIST), so reward and regret are the main measures.
* The baselines were not tuned, and their 2,000-step window is shorter than the drift cycle, which favors them.
* MNIST and Shuttle have fewer rows than steps, so their data repeat after the first pass.
* The forgetting variants are implemented but not evaluated.
* Experiments were conducted using Python 3.13.9 and R 4.6.1.
