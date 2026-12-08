# Alyssa Zhang (awz2109): Neural Bandit++ Extension
  
**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Research paper:** [paper.pdf](paper.pdf)

## 1. Summary

I reproduce the NeuralBandit2 (NB2) and NeuralBandit3 (NB3) contextual-bandit committees, then extend their online neural-network updates with AdamW. I compare SGD, Adam, and AdamW on stationary and changing reward streams to evaluate learning performance, cumulative regret, and recovery after concept drift. Adam achieves the lowest cumulative regret, while AdamW recovers to its own pre-drift performance threshold faster under the tested conditions.

## 2. What I changed vs. NeuralBandit

The original method uses one-hidden-layer sigmoid networks to predict each action's reward, inverse-probability-weighted quadratic loss, fixed-step SGD, and EXP3 to select from a committee of 15 configurations. My extension replaces the neural-network update with Adam or AdamW, maintaining independent first and second moments and bias-correction counts for each action network. Only networks for the played action are updated. AdamW applies decoupled weight decay. The committee, reward feedback, exploration and drift schedule are unchanged. The optimizer-specific learning-rate grids are documented below.

| File | Role |
|---|---|
| [`notebooks/01_neural_bandit_reproduction.ipynb`](notebooks/01_neural_bandit_reproduction.ipynb) | Dataset preparation, original SGD committees, four reproduction conditions, plots |
| [`notebooks/02_adamw_neural_bandit.ipynb`](notebooks/02_adamw_neural_bandit.ipynb) | Adaptive optimizer update (Section 8, `_update_played_action_all_models`), NB2/NB3, twelve optimizer conditions, evaluation |
| [`run_experiments.py`](run_experiments.py) | Executes the notebooks automatically; no separate model implementation |
| [`configs/experiment_config.json`](configs/experiment_config.json) | Recorded experimental settings (documentation; notebooks are the executable source of truth) |
| [`results/`](results/) | Recorded figures and summary tables from the completed study |
| [`paper.pdf`](paper.pdf) | Research manuscript |

Both notebooks vectorize the committee and ten independent repetitions with JAX, compiling the sequential online loop with `lax.scan`. This is an implementation optimization rather than a change to the online-learning protocol.

## 3. Why I expected it to help

The original paper reports that its committee methods can require 75,000–350,000 rounds to stabilize after drift. Fixed-step SGD may be sensitive to gradient scale, particularly when inverse-probability weighting amplifies rarely selected actions. Adam [3] adapts parameter updates using estimates of first and second gradient moments. AdamW [4] additionally decouples weight decay from the adaptive gradient update. I hypothesized that adaptive updates would improve learning and that regularization might improve recovery and consistency; Adam is included to distinguish adaptation from the effect of weight decay.

## 4. Setup and how to run my code

**Environment:** Python 3.13 recommended, JAX 0.11.1, NVIDIA GPU on Linux with a compatible CUDA 12 driver. See [`requirements.txt`](requirements.txt). The original Colab outputs identify JAX and CUDA but do not record the full environment; scikit-learn 1.8.0 is a selected compatibility pin, not a recovered original version. For other accelerators see the [official JAX installation guide](https://docs.jax.dev/en/latest/installation.html). CPU-only execution is possible using CPU JAX in place of the CUDA requirement, but is not recommended at this scale.

From the root of a local clone (or a Colab GPU runtime terminal):

```bash
pip install -r requirements.txt
```

**Run the full study with one command:**

```bash
python run_experiments.py
```

The script starts each notebook in a clean Python kernel, executes all code cells in order, and writes new executed notebooks, numerical `.npz` results, CSV summaries, PNG figures, metadata and a package-version snapshot to a new `runs/<timestamp>/` directory. It does not read the committed plots or tables as inputs, use previously saved notebook outputs, or overwrite the source notebooks. The full command runs all four reproduction conditions and all twelve optimizer conditions (including the NB3 ablation). A detected GPU is required by default; use `--allow-cpu` only if intentionally running on CPU. The `--output-dir` option accepts a new directory, including a persistent mounted drive.

To reproduce just the main extension results (including all twelve ablations and their own SGD controls):

```bash
python run_experiments.py --extension-only
```

Alternatively, open either notebook in Colab, select a GPU runtime, and use **Run all**. For a fresh rerun of Notebook 02 in the same working directory, set `FORCE_RERUN = True` to bypass cached results. The command-line runner always uses a fresh output directory.

**Google Colab:** after cloning the public repository, change the working directory with `%cd /content/<repository-name>` and run `!python run_experiments.py` in a cell after installing dependencies if needed. If dependencies are changed, restart the runtime before executing. A persistent runtime or mounted output directory is recommended for the full experiment. No API keys or private dataset are required. Do not commit generated environment snapshots without reviewing them.

**Random seeds:** dataset shuffle seed `42`; experiment seed `20261115`. The ten derived run seeds are `240230488, 778896481, 707787953, 1105477369, 19569818, 1936129619, 968589200, 635380296, 1955263105, 1207452093`. Starts and seeds are matched across conditions. See the JSON configuration for the recorded starting positions.

**Approximate runtime:** recorded GPU timings were about 29 minutes for Notebook 01 and 4 hours 56 minutes for Notebook 02, or about 5 hours 25 minutes total for the experiment conditions, excluding data retrieval, setup, and plotting. Time varies with hardware and software. Ten runs of each condition execute concurrently on the GPU. The runner requires no interactive choices after installation; it recomputes the results rather than displaying the committed summaries. Exact numerical equality across environments is not guaranteed.

## 5. Data

The public [UCI Forest Cover Type dataset](https://archive.ics.uci.edu/dataset/31/covertype) [5] is fetched by `sklearn.datasets.fetch_covtype`; no raw dataset is committed. It contains 581,012 observations and 54 features. Ten quantitative features are converted into five approximately equal-frequency one-hot bins each and the 44 existing binary indicators are retained, producing 94 context features. The seven forest-cover classes become actions (internally numbered 0–6). The agent receives reward 1 if its selected action is correct and 0 otherwise; only the played action's reward is used for learning.

The shuffled stream loops through the data from a random starting position. Every condition uses 2,500,000 sequential rounds and ten runs. The stationary stream retains labels; the non-stationary stream rotates labels by one modulo seven every 500,000 rounds. The horizon is inferred from Figure 1 of the original paper.

| Setting | Value |
|---|---|
| Committee hidden sizes | 1, 5, 25, 50, 100 |
| SGD learning rates | 0.01, 0.1, 1 |
| Adam/AdamW learning rates | 0.0001, 0.001, 0.01 |
| Adam-family parameters | beta1 = 0.9; beta2 = 0.999; epsilon = 1e-8 |
| AdamW weight decay | 0.01 (0 for SGD and Adam) |
| Action exploration / EXP3 exploration | 0.005 / 0.1 |
| Committee size | 15 models per run |

## 6. Results

These are recorded outputs, not theoretical performance guarantees. Notebook 01 gives stationary final-100k accuracies of 63.23 ± 1.70% (NB2) and 61.34 ± 1.74% (NB3), below the paper's 76% and 73%. It captures online learning and post-drift recovery, but not the exact numerical performance or the paper's NB3 advantage under drift.

The following table uses the **fresh SGD controls from Notebook 02**, not the separate Notebook 01 runs. The metric is played-action accuracy over the final 100,000 rounds, mean ± sample standard deviation over ten seeds (percentage points).

| Method | Metric / environment | Mean ± std over seeds |
|---|---|---|
| NB2 (SGD baseline) | Stationary accuracy | 62.68 ± 0.95% |
| NB2 + Adam | Stationary accuracy | **79.19 ± 0.65%** |
| NB2 + AdamW (proposed) | Stationary accuracy | 72.05 ± 0.46% |
| NB2 (SGD baseline) | Non-stationary accuracy | 56.25 ± 2.44% |
| NB2 + Adam | Non-stationary accuracy | 69.84 ± 2.50% |
| NB2 + AdamW (proposed) | Non-stationary accuracy | **70.42 ± 0.33%** |
| NB3 (SGD baseline) | Stationary accuracy | 61.80 ± 1.79% |
| NB3 + Adam | Stationary accuracy | **79.45 ± 0.61%** |
| NB3 + AdamW | Stationary accuracy | 72.25 ± 0.51% |
| NB3 (SGD baseline) | Non-stationary accuracy | 50.75 ± 4.18% |
| NB3 + Adam | Non-stationary accuracy | **72.34 ± 2.33%** |
| NB3 + AdamW | Non-stationary accuracy | 69.99 ± 0.66% |

![NB2 cumulative oracle regret, stationary and non-stationary](results/figures/nb2_optimizer_regret.png)

Both adaptive methods reduce cumulative oracle regret relative to SGD; Adam has the lowest regret across all four architecture–environment comparisons. AdamW recovers faster to a relative pre-drift threshold and has lower across-run final-window variability than Adam and SGD.

| Mean recovery rounds (lower is better) | SGD | Adam | AdamW |
|---|---:|---:|---:|
| NB2 | 161,974 | 121,076 | **55,120** |
| NB3 | 232,105 | 68,425 | **45,025** |

Recovery is measured on the ten-run averaged reward curve: the first complete post-drift 10,000-round rolling window reaching 90% of the mean accuracy in the preceding 50,000 rounds. The table averages four drift events, all recovered; it is not a per-seed statistic or a common absolute-accuracy threshold.

Additional evidence: [full optimizer summary](results/tables/optimizer_performance.csv), [drift recovery](results/tables/drift_recovery.csv), [NB2 rolling accuracy](results/figures/nb2_optimizer_rolling_accuracy.png), [NB3 ablation](results/figures/nb3_optimizer_ablation.png), and [all recorded figures and tables](results/). Committed CSVs were extracted from displayed notebook outputs and may be rounded. New executions export numerical arrays and tables directly from the computed values.

## 7. Limitations

- The original paper does not specify its 93%-accurate offline reference classifier, exact seeds, and certain committee update details. The plotted 93%-rate reference is an approximation; oracle regret is exact for this simulated classification bandit. The implementation uses the actual behavior-policy action probability for all committee-network updates and global observed reward for NB3's EXP3 selectors.
- The reproduction does not match all paper results, notably the non-stationary ordering of NB2 and NB3. Original Banditron, LinUCB and contextual Thompson sampling comparator curves were not reproduced.
- SGD and Adam-family optimizers have different learning-rate grids, so their differences cannot be attributed only to the update rule. Adam and AdamW share a grid. The experiments do not show learning-rate insensitivity, and AdamW is not universally superior to Adam.
- One repeatedly streamed dataset and synthetic abrupt class rotations do not establish generalization to real recommendation environments or other drift types. Recovery thresholds are method-relative, and runtime comparisons depend on the GPU and implementation.
- Full historical package versions were not retained. The provided requirements specify a compatible target environment, not a verified historical lockfile. Numerical outcomes may differ across software/hardware environments despite fixed seeds. The originally recorded full `.npz` arrays are not included; they are regenerated by running the notebooks.

## 8. References

1. Allesiardo, R., Féraud, R., & Bouneffouf, D. (2014). [A Neural Networks Committee for the Contextual Bandit Problem](https://arxiv.org/abs/1409.8191). ICONIP.
2. Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). [The Nonstochastic Multiarmed Bandit Problem](https://doi.org/10.1137/S0097539701398375). SIAM Journal on Computing.
3. Kingma, D. P., & Ba, J. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). ICLR.
4. Loshchilov, I., & Hutter, F. (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). ICLR.
5. UCI Machine Learning Repository. [Covertype](https://doi.org/10.24432/C50K5N).
6. [JAX documentation](https://docs.jax.dev/), [scikit-learn Covertype](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_covtype.html), [NBClient documentation](https://nbclient.readthedocs.io/).
