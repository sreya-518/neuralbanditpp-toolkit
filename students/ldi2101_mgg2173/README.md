# NeuralBandit Drift Adaptive

**Authors:** María G. González Llama (mgg2173) and Lady D. Infante Acosta (ldi2101)  
**Course:** Deep Learning for Data Science  
**Base paper:** *A Neural Networks Committee for the Contextual Bandit Problem* (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary

This project reproduces the NeuralBandit algorithms on the Forest Cover Type dataset and extends them for stationary and non-stationary contextual bandit environments. The proposed modifications combine importance-weight clipping, Hedge-based model selection for NeuralBandit3, and a reward-based drift detector that temporarily increases the learning rate after a detected change. The goal is to stabilize neural-network updates and improve adaptation to concept drift while maintaining stationary performance.

## 2. What I changed vs. NeuralBandit

The project first implements the three original NeuralBandit architectures and evaluates them under the experimental protocol described in the base paper. It then introduces the following modifications:

- **Importance-weight clipping:** caps the importance weight at \(c=10\), limiting the magnitude of individual importance-weighted updates and reducing update variance.
- **Hedge-based model selection:** replaces the EXP3 model-selection mechanism in NeuralBandit3 with Hedge. Each action retains its own selector over the 15 candidate models; the selector for the played action is updated using the observed reward and the predictions made by the candidate models.
- **Drift-adaptive learning rate:** uses a reward-based detector with fast and slow exponential moving averages. When the detector identifies a drop in reward, the learning rate is temporarily increased by up to a factor of 10 and then linearly decays to its base value over 100,000 interactions.

The clipping and adaptive learning-rate mechanisms can be applied to the NeuralBandit variants. Hedge is specifically evaluated as a replacement for EXP3 in NeuralBandit3.

### Where the changes are implemented

| Component | Location |
|---|---|
| Original NeuralBandit algorithms | `src/neuralbandit1.py`, `src/neuralbandit2.py`, `src/neuralbandit3.py`, `src/exp3.py`; Notebooks 03–05 |
| Proposed method (clipping, Hedge, drift-adaptive learning rate) | `src/adaptive_learning_rate.py`; Notebooks 06 and 08–10 |
| Bandit environment, including drift | `src/environment.py`, `notebooks/02_contextual_bandit_environment.ipynb` |
| Baselines (LinUCB, CTS, Banditron) | `src/baselines.py`; Notebook 11 |
| Experiment configurations | Configuration cell at the top of each notebook |
| Final comparison | Notebook 12 |

## 3. Why I expected it to help

The original NeuralBandit algorithms use importance weighting to account for partial feedback. However, when the selected action has a very low probability, the importance weight can become very large. In our experiments, it can reach approximately 1,400, producing disproportionately large parameter updates and potentially saturating the neural networks. Capping the importance weight at 10 is intended to reduce the variance and stabilize training, at the cost of introducing some bias.

A fixed learning rate also creates a trade-off in non-stationary environments: a small learning rate supports stable learning but can slow recovery after a drift, while a larger rate can make updates too large when combined with importance weights. The reward-based detector is intended to address this trade-off by keeping the base learning rate during stable periods and increasing it temporarily when observed performance deteriorates.

Finally, the original NeuralBandit3 EXP3 selector can favor models that overestimate rewards. Hedge instead updates model weights according to prediction error, aiming to favor models whose predicted rewards are closer to the observed reward. The paper's ablation results show that Hedge and clipping need to be combined for NeuralBandit3 to learn effectively.

These design choices are motivated by the importance-weighting and online-learning literature, including truncated importance sampling and the Hedge algorithm, as well as research on concept drift.

## 4. Setup and how to run my code

### Requirements

- Python 3.12
- Git
- Conda (optional)

Dependencies are listed in `requirements.txt`. The environment can be configured using Conda and the `Makefile`, or alternatively using Python's built-in `venv`, without requiring Conda.

### Install

**Option 1: Conda + Makefile (recommended)**

From the root of the course repository, navigate to this project directory:

```bash
cd students/ldi2101_mgg2173
```

Then install the environment:

```bash
make install
```

This command automatically:

1. Creates the Conda environment `neuralbandit-drift` with Python 3.12.
2. Installs the dependencies listed in `requirements.txt`.
3. Installs `ipykernel`.
4. Configures the project path through a `.pth` file, allowing Python to import modules from `src/` directly from the notebooks.
5. Registers the Jupyter kernel as `Python (NeuralBandit Drift)`.

To manually activate the environment:

```bash
conda activate neuralbandit-drift
```

**Option 2: Python venv (without Conda)**

First, from the root of the course repository, navigate to this project directory:

```bash
cd students/ldi2101_mgg2173
```

Then run the following commands.

1. Create the environment:

   ```bash
   python3.12 -m venv .venv
   ```

2. Activate it.

   macOS / Linux:

   ```bash
   source .venv/bin/activate
   ```

   Windows:

   ```powershell
   .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   pip install ipykernel
   ```

4. Configure the project path. This allows Python to recognize the `src/` modules from any notebook without manually modifying `sys.path`.

   ```bash
   python -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text(str(Path.cwd().resolve()) + '\n')"
   ```

5. Register the Jupyter kernel:

   ```bash
   python -m ipykernel install --user --name neuralbandit-drift --display-name "Python (NeuralBandit Drift)"
   ```

   In the notebooks, select the kernel **Python (NeuralBandit Drift)**.

### Run

From the root of the course repository, navigate to this project directory:

```bash
cd students/ldi2101_mgg2173
```

Then reproduce the full experimental workflow:

```bash
make run
```

This runs `run_pipeline.sh` using the `neuralbandit-drift` Conda environment created by `make install`. You do not need to activate the environment first. By default, the script executes temporary copies of the notebooks, so the original `.ipynb` files are **not modified**.

If using the `venv` setup, or if you prefer to run the shell script directly, activate the environment first:

```bash
conda activate neuralbandit-drift      # Conda
source .venv/bin/activate              # venv (macOS / Linux)
```

Then launch the script using either:

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
```

or:

```bash
bash run_pipeline.sh
```

By default, the executed notebook copies are written to a temporary directory that is deleted when the script ends. The original notebooks are not modified, while files saved by the notebooks themselves in `data/` and `results/` are generated normally.

To overwrite the notebooks with their executed outputs (plots, tables and printed results), set `INPLACE=1`:

```bash
make run INPLACE=1
```

or:

```bash
INPLACE=1 bash run_pipeline.sh
```

This is recommended only for the final run with the full protocol. Test runs with reduced parameters (for example, `N_RUNS = 1`) should use the default mode so that outputs are not saved in the notebooks and Git diffs stay small.

The execution order is defined in the `NOTEBOOKS` list in `run_pipeline.sh`. To skip a notebook, remove or comment out its line there.

### Random seeds and runtime

All experiments use **10 independent runs**, each with **2,500,000 interactions**, using seeds **710–719**. The same seeds are used across algorithms and variants, so each receives the same context sequences and paired comparisons are possible.

The full pipeline takes approximately **40 hours** in total when run on a laptop with one notebook at a time. Approximate notebook runtimes for the full protocol are listed below.

| Notebook | Description | Approx. time |
|---|---|---:|
| `01_data_exploration.ipynb` | Explores and analyzes the dataset used in the experiments. | 2 min |
| `02_contextual_bandit_environment.ipynb` | Introduces and tests the contextual bandit environment. | < 1 min |
| `03_neuralbandit1_stationary.ipynb` | Implements and evaluates the NeuralBandit 1 algorithm. | 15 min |
| `04_neuralbandit2_stationary.ipynb` | Implements and evaluates the NeuralBandit 2 algorithm. | 3 h |
| `05_neuralbandit3_original_stationary.ipynb` | Implements and evaluates the NeuralBandit 3 algorithm. | 2.5 h |
| `06_neuralbandit3_modified_stationary.ipynb` | Evaluates a modified version of NeuralBandit 3. | 3.5 h |
| `07_nonstationary.ipynb` | Introduces non-stationary settings into the experimental analysis. | 8.5 h |
| `08_neuralbandit1_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 1. | 2 h |
| `09_neuralbandit2_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 2. | 12 h |
| `10_neuralbandit3_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 3. | 6.5 h |
| `11_baselines.ipynb` | Implements and evaluates baseline methods for comparison. | 1 h |
| `12_comparison.ipynb` | Compares the experimental approaches and summarizes their results. | 1 min |

Times are approximate and were measured on a laptop with one notebook running at a time.

### Experimental workflow and saved runs

Execute the notebooks in numerical order, starting with `01` and ending with `12`. You can open them one by one, or run the full sequence from the terminal using `make run`.

The notebooks follow a sequential workflow: they introduce the data and experimental environment, implement the algorithms, evaluate adaptive approaches, and finally compare their performance. Notebooks 09 and 10 load the runs of the original algorithms saved by Notebooks 04–07, and Notebook 12 only loads the results of the other notebooks, so it must be run last.

Notebooks 04–11 save each run as an `.npz` file in `results/` and load it if it already exists, instead of running it again. To rerun an experiment from scratch, delete its `.npz` files. The `.npz` files are not stored in the repository; the per-run summaries (`run_summaries.csv`) are.

The full protocol takes roughly 40 hours. Because Notebooks 04–11 reuse the `.npz` files already saved in `results/`, you can safely stop and rerun the pipeline: finished runs are loaded instead of recomputed.

### Quick test

To check that the code runs without waiting for the full protocol, set `N_RUNS = 1` in the configuration cell of each notebook (and also `N_STATIONARY_RUNS = 1` in Notebooks 09 and 10). With the same seeds, the results of each run are identical to those of the full protocol; only the averages over runs change.

## 5. Data

The project uses the **Forest Cover Type dataset**, containing 581,012 observations, 54 original features and seven cover types. Each observation is treated as a context, each of the seven cover types is an action, and the reward is 1 if the selected action matches the true label and 0 otherwise. The label is hidden from the agent, which only observes the reward for the action it selects.

The 10 continuous features are discretized into five equal-frequency bins and one-hot encoded, producing 50 binary indicators. The 44 original binary features are kept unchanged, resulting in **94 binary context features**. The labels are recoded to `{0, ..., 6}`. The majority class represents 48.76% of observations, and a uniformly random policy obtains an expected reward of \(1/7 \approx 14.3\%\).

The dataset is not stored in the repository. `notebooks/01_data_exploration.ipynb` downloads it with scikit-learn (an internet connection is required the first time), discretizes the numerical features and saves `data/X_processed.npy` and `data/y.npy`. **Run Notebook 01 before any other notebook.**

### Environment and experimental protocol

The environment generates a sequence of 2,500,000 interactions from the 581,012 contexts. The dataset is traversed cyclically. Each run uses a random starting index, and the seed fixes the data permutation, starting index and agent initialization.

Two scenarios are evaluated:

- **Stationary:** the label-to-action mapping never changes.
- **Non-stationary:** every 500,000 interactions, the classes rotate cyclically (`0 → 1`, ..., `6 → 0`). Each run therefore contains four drifts and five segments. Before the first drift, a non-stationary run is identical to its stationary counterpart.

## 6. Results

The table below summarizes the performance of the original NeuralBandit algorithms, the proposed modifications, and the baseline methods under stationary and non-stationary environments. Results are reported as mean ± standard deviation across 10 independent runs.

| Algorithm | Stationary Accuracy | Non-stationary Average Reward |
|---|---:|---:|
| NeuralBandit1 (Original) | 0.639 ± 0.015 | 0.520 ± 0.020 |
| NeuralBandit1 + Clipping | 0.714 ± 0.002 | 0.566 ± 0.019 |
| NeuralBandit1 + Clipping + Adaptive LR | 0.714 ± 0.003 | 0.651 ± 0.022 |
| NeuralBandit2 (Original) | 0.688 ± 0.014 | 0.589 ± 0.021 |
| NeuralBandit2 + Clipping | 0.781 ± 0.003 | 0.681 ± 0.006 |
| NeuralBandit2 + Clipping + Adaptive LR | 0.780 ± 0.004 | 0.686 ± 0.014 |
| NeuralBandit3 (Original) | 0.267 ± 0.132 | 0.155 ± 0.038 |
| NeuralBandit3 + Hedge + Clipping | 0.796 ± 0.010 | 0.683 ± 0.008 |
| NeuralBandit3 + Hedge + Clipping + Adaptive LR | 0.796 ± 0.010 | 0.690 ± 0.007 |
| LinUCB | 0.721 ± 0.001 | 0.465 ± 0.013 |
| CTS | 0.720 ± 0.001 | 0.404 ± 0.020 |
| Banditron | 0.595 ± 0.006 | 0.559 ± 0.003 |

The adaptive learning-rate mechanism has its largest impact on NeuralBandit1, increasing its non-stationary average reward from 0.520 to 0.651. It also improves recovery time after drift: from 190,000 to 70,000 interactions for NeuralBandit1, from 80,000 to 50,000 for NeuralBandit2, and from 100,000 to 65,000 for NeuralBandit3. Overall, the modified NeuralBandit algorithms outperform the linear baselines in the non-stationary setting.

### Cumulative Regret

![Cumulative regret in stationary and non-stationary scenarios](figures/figure_regret.png)

**Figure 1. Cumulative regret in stationary and non-stationary scenarios.** The figure illustrates how cumulative regret evolves over the interaction sequence, comparing the algorithms and configurations presented in the referenced paper. It provides a complementary view of their performance over time.

### Evaluation Metrics

- **Stationary accuracy:** Average accuracy over the last 100,000 interactions in the stationary setting.
- **Non-stationary average reward:** Average reward over the complete non-stationary interaction sequence.
- **Cumulative regret:** Difference between the reference cumulative reward, based on a 93% offline-classifier accuracy, and the algorithm's cumulative reward. This is a reference-based measure, not oracle regret.
- **Recovery time:** Number of interactions required for an algorithm's performance to recover after a drift event.

The project's experimental results and final algorithm comparisons are generated through Notebook 12. Intermediate experiment outputs are stored in the `results/` directory.

## 7. Limitations

- **Dataset and drift setting:** all algorithms are evaluated on a single dataset, Forest Cover Type, with a synthetic drift created by rotating all classes at fixed intervals. These abrupt changes produce a large reward drop and may be easier to detect than gradual, recurring or action-specific changes in real applications.
- **Drift detection:** when changes produce a smaller decrease in reward, the detector may take longer to identify them or may not detect them at all.
- **Parameter selection:** clipping, detector and adaptive-learning-rate parameters are selected in preliminary experiments using seeds that are also included in the final evaluation. They are not tuned separately for each algorithm.
- **Architecture and exploration:** the networks use a single hidden layer and all neural algorithms retain the original ε-greedy exploration strategy. Deeper architectures and alternative exploration strategies, such as UCB- or Thompson-sampling-based approaches, are not evaluated.
- **Number of runs and computational cost:** the evaluation uses 10 runs per configuration. The committees are approximately 18 times slower than NeuralBandit1, which limits the number of configurations that can be evaluated under the full protocol.

## 8. References

1. R. Allesiardo, R. Féraud and D. Bouneffouf. “A Neural Networks Committee for the Contextual Bandit Problem.” In *Neural Information Processing (ICONIP 2014)*, Lecture Notes in Computer Science, vol. 8834, pp. 374–381. Springer, 2014. https://doi.org/10.1007/978-3-319-12637-1_47
2. J. A. Blackard and D. J. Dean. “Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types from Cartographic Variables.” *Computers and Electronics in Agriculture*, 24(3), 131–151, 1999.
3. E. L. Ionides. “Truncated Importance Sampling.” *Journal of Computational and Graphical Statistics*, 17(2), 295–311, 2008.
4. Y. Freund and R. E. Schapire. “A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting.” *Journal of Computer and System Sciences*, 55(1), 119–139, 1997.
5. J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy and A. Bouchachia. “A Survey on Concept Drift Adaptation.” *ACM Computing Surveys*, 46(4), Article 44, 2014.

## Project structure

```text
ldi2101_mgg2173/
│
├── data/               # Datasets (created by Notebook 01)
├── figures/            # Figures used in the README and project
├── notebooks/          # Experiments and analysis
├── results/            # Results and metrics
├── src/                # Algorithms and environment implementations
│
├── .gitignore
├── Makefile
├── Paper.pdf
├── pyproject.toml
├── README.md
├── requirements.txt
└── run_pipeline.sh
```

## Environment and configuration files

| Component | Location |
|---|---|
| Environment specification | `requirements.txt`, `Makefile`, `pyproject.toml`, `run_pipeline.sh` |
| Source code | `src/` |
| Data preparation | `notebooks/01_data_exploration.ipynb` |
| Experiment outputs | `results/` and notebook outputs |
