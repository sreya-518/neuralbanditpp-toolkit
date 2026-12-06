# Andrew Gove (ag5212): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
We replicated the base paper and then extended it to NeuralBandit++. NeuralBandit++ swaps NB2's EXP3 model selection for an averaged ensemble. Ten copies of the same NB1 network (100 hidden units, lr 1), each starting from different random weights, all train on every round, and the policy plays the class with the highest mean predicted reward. Each network is trained with cross-entropy instead of squared error, plus light uniform exploration (γ = 0.005), so that arms whose output has saturated near zero can still relearn when the reward structure changes. Compared with NB2, it cuts cumulative regret by 17.2% on stationary Forest Cover Type and by 27.1% under label rotation, and it wins on 10/10 seeds in both settings.

## 2. What I changed vs. NeuralBandit
- Committee mechanism (averaging instead of selection): NB2 uses EXP3 to select one of 15 heterogeneous NB1 models each round. NeuralBandit++ drops EXP3 and averages the outputs of 10 identically configured NB1 models (100 hidden units, learning rate 1) that differ in their initial weights.

- Loss function: The main NeuralBandit++ agent, uses binary cross-entropy rather than squared error on the sigmoid output. The derivative of the loss with respect to the logit is o − r; the code uses the equivalent gradient-ascent signal, r − o. This avoids the additional o(1−o) factor in the squared-error update, which can become very small when the output saturates.

- Update rule: The ensemble trains the played action’s network on every play with step size lr, without a 1/P importance weight.

- Unchanged: Per-action architecture (one hidden layer, sigmoid units, no biases), uniform(−0.5, 0.5) initialization, online SGD, and the 94 input features (50 quintile-bin indicators plus 44 existing binary features).

Relevant files and scripts
ensemble.py and committee.py: ensemble agents, averaging, bootstrap/TS variants, and cached MSE/CE training.
ce_loss.py: standalone single-NB1 cross-entropy variant.
bandit.py: shared run loop and label rotation for drift experiments; there is no separate DriftWrapper.
neural_ucb.py: Neural UCB and Neural TS baselines.
run_extension.py: extension runner, with --tune, --tune-neural, --drift-pilot, --stationary, and --drift.
analysis/analyze_extension.py, analysis/analyze_drift.py, and analysis/early_regret.py: extension and drift analyses.
diagnose_drift.py: drift diagnosis script.

## 3. Why I expected it to help
Gap A: I thought that a lot of the networks were being ignored with NB2/NB3. Smaller networks might be listened to in the beginning, or right after drift, but after a certain number of steps they were not as useful as larger networks. By using a committee choice, I hoped that I could use the consensus of several strong networks to outperform the best EXP3 chose that round.
Gap B: With a sigmoid output and squared error, each update is multiplied by o(1−o), which is ≈ 0 once the output saturates. After a label rotation, the arm that now pays for a common class is often one that used to serve a rare class, so its network was pushed to ≈ 0 on almost every row. Greedy play never picks it, and even when it is picked and rewarded, the network barely moves. 
## 4. Setup and how to run my code
**Requirements:** Python 3.13, NumPy, and Matplotlib. Pandas, scikit-learn, and ucimlrepo are needed only to rebuild the dataset; install the pinned dependencies with `pip install -r requirements.txt`.
The repository includes both the prepared Cover Type data and saved per-step results. You can either regenerate the analysis tables from the saved results or rerun the experiments. Run commands from the repository root.

### Use the included results

The `results/` folders contain `.npy` files with one 0/1 reward per step for each agent and seed. Analysis scripts load these files to produce tables and comparisons; they do not rerun the experiments.

```powershell
python analysis/aggregate.py
python analysis/aggregate_drift.py
python analysis/update_rule_table.py
python analysis/compare_rules.py

python analysis/analyze_extension.py
python analysis/analyze_drift.py
python analysis/early_regret.py
```

Reproduction results are under `results/stationary/`, `results/drift/`, and `results/update_rules/`. Extension results are under `results/extension/`, `results/drift/`, and `results/tuning/`. See the [README](README.md) for the full map from experiments to result folders and analyses.

### Set up and prepare data

The project uses Python 3.13. In PowerShell, create and activate a virtual environment and install the dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The prepared input files, `data/X.npy` and `data/y.npy`, are included, so you can skip data preparation unless you want to rebuild them. To rebuild them, run:

```powershell
python prepare_data.py
```

This script downloads the Cover Type dataset, encodes it into 94 features, shifts the labels to 0–6, shuffles the rows, and saves the arrays in `data/`.

### Run the reproduction

The reproduction runner uses seeds 0–9 by default and runs 2.5 million steps per experiment. Run the stationary and drift evaluations with:

```powershell
python run_reproduction.py --stationary
python run_reproduction.py --drift
```

These save results to `results/stationary/` and `results/drift/`. Other reproduction runs include the individual NB1 models and baseline tuning:

```powershell
python run_reproduction.py --singles
python run_reproduction.py --tune-baselines
```

The optional update-rule study is run separately:

```powershell
python run_update_rules.py
python run_update_rules.py --singles
```

Use `--workers N` to change the number of parallel workers, or `--seeds ...` to run a subset of seeds. For example:

```powershell
python run_reproduction.py --stationary --seeds 0 1 --workers 2
```

### Run the extension

The extension uses seed 100 for tuning, separate from the evaluation seeds. Run the ensemble and Neural UCB/TS tuning, and the drift pilot, with:

```powershell
python run_extension.py --tune
python run_extension.py --tune-neural
python run_extension.py --drift-pilot
```

Then run the stationary and drift evaluations on the default seeds 0–9:

```powershell
python run_extension.py --stationary
python run_extension.py --drift
```

Extension runs save their per-step rewards under `results/extension/` and `results/drift/`; tuning and pilot outputs go to `results/tuning/` and `results/drift_pilot/`. Use the analysis commands above to summarize and compare the results.

The runners skip result files that already exist, so rerunning a command will not overwrite completed runs. The full experiments can take substantial time: tuning runs use 500,000 steps, while the main evaluations use 2.5 million steps per agent and seed.


## 5. Data
I used two UCI classification datasets, each turned into a bandit the same way: each row is a context, each class is an action, and the reward is 1 if the chosen class is correct and 0 otherwise. Only the chosen action's reward is observed.

Forest Cover Type (581,012 rows, 7 classes), the base paper's dataset. Contexts: the 10 continuous variables are cut into 5 equal-frequency bins and combined with the 44 binary columns, giving 94 binary inputs.
Statlog (Shuttle) (58,000 rows, 7 classes, 78.6% in one class), used to test transfer to unseen data with the Cover Type hyperparameters unchanged. Contexts: the 9 numeric attributes are binned the same way, giving 37 binary inputs (some attributes have too few distinct values for 5 bins).

For the non-stationary setting, the class labels rotate circularly (every 500k rounds on Cover Type, every 100k on Shuttle) while the contexts stay the same.

## 6. Results
**Stationary**

| Method | Cumulative regret at 2.5M | Last-100k accuracy | Mean ± std over seeds |
|---|---|---|---|
| NeuralBandit NB2 (baseline) | 361,142 | 81.3% | regret ± 7,457; acc ± 0.50 |
| Single NB1 network (100 hidden, lr 1, γ = 0) | 332,790 | 82.4% | regret ± 7,035; acc ± 0.58 |
| Neural UCB (ν 0.01, λ 1) | 331,391 | 82.6% | regret ± 6,647 |
| My Neural Bandit++ (ensemble, CE, γ 0.005) | **299,031** | 83.9% | regret ± 1,026 |
| Ensemble, squared error, γ 0 (stationary-only variant) | 281,921 | 85.3% | regret ± 3,367; acc ± 0.19 |

**Label rotation every 500k rounds**

| Method | Cumulative regret at 2.5M | Last-100k accuracy | Mean ± std over seeds |
|---|---|---|---|
| NeuralBandit NB2 (baseline) | 561,489 | 71.6% | regret ± 31,746 |
| NeuralBandit NB3 | 786,606 | 66.6% | regret ± 69,875 |
| Ensemble, squared error | 747,792 | 67.7% | regret ± 98,932 |
| My Neural Bandit++ | **409,353** | 79.5% | regret ± 2,126 |

### Statlog (Shuttle), no retuning
Seeds 0–9, 500k rounds. Total mistakes (lower is better); the paired column is the difference against NB2 and the number of seeds where the method made fewer mistakes.

**Stationary**

| Method | Total mistakes (mean ± std) | Last-50k accuracy | vs NB2 (wins) |
|---|---|---|---|
| NeuralBandit NB2 (baseline) | 12,638 ± 323 | 97.85% | – |
| NeuralBandit NB3 | 13,013 ± 490 | 97.83% | +375 (1/10) |
| Single NB1 network (γ 0) | 7,889 ± 1,499 | 98.52% | −4,750 (10/10) |
| Single NB1 network, cross-entropy (lr 0.1) | **5,166 ± 107** | 99.14% | −7,472 (10/10) |
| Neural UCB | 7,368 ± 657 | 98.88% | −5,270 (10/10) |
| LinUCB | 5,410 ± 108 | 98.95% | −7,228 (10/10) |
| Ensemble, squared error | 5,459 ± 84 | 99.10% | −7,179 (10/10) |
| My Neural Bandit++ | 7,356 ± 656 | 98.70% | −5,283 (−42%, 10/10) |
| Majority class (reference) | 107,014 ± 24 | 78.57% | – |

**Label rotation every 100k rounds**

| Method | Total mistakes (mean ± std) | Last-50k accuracy | vs NB2 (wins) |
|---|---|---|---|
| NeuralBandit NB2 (baseline) | 71,182 ± 8,690 | 85.83% | – |
| NeuralBandit NB3 | 42,934 ± 3,239 | 91.89% | −28,247 (10/10) |
| Ensemble, squared error | 62,332 ± 10,823 | 78.62% | −8,850 (6/10) |
| Single NB1 network, cross-entropy (lr 0.1) | 106,763 ± 27,065 | 78.62% | +35,581 (2/10) |
| Neural UCB | 99,931 ± 16,874 | 78.60% | +28,750 (1/10) |
| LinUCB | 262,546 ± 22,875 | 10.44% | +191,364 (0/10) |
| My Neural Bandit++ | **18,318 ± 3,400** | 97.16% | −52,863 (−74%, 10/10) |

Add a plot (for example a regret curve) and say in one or two sentences what it shows.
<img width="988" height="590" alt="image" src="https://github.com/user-attachments/assets/01dabb51-8284-4f43-a1f1-c95ef93e84c2" />
<img width="988" height="590" alt="image" src="https://github.com/user-attachments/assets/cb164e78-0d93-43f1-8b25-56eada6efdf7" />

On cover type stationary, we can see that neural Thompson, Neural UCB and ensemble all surpass NB2 for lowering regret. However, on drift data Neural UCB and Neural Thompson both fall of a bit compared to NB2, while the NB++ ensemble model maintains its top spot.
<img width="988" height="590" alt="image" src="https://github.com/user-attachments/assets/02448ace-0aef-4d12-811e-1f8d1b3e2c39" />
<img width="988" height="590" alt="image" src="https://github.com/user-attachments/assets/027259c5-5b1b-466f-bc8d-8afac955ccf2" />
On the shuttle data, and without being re-tuned, the NB++ maintains its lead over NB2. Neural UCB does well on stationary data but falls off on drift.



## 7. Limitations
- Single-seed ablations. The ablations use only held-out seed 100; only the bootstrap result was confirmed on seeds 0–9.
- Baseline tuning. The reproduced baselines were tuned on an evaluation seed, which favors them, and were not retuned for drift. Neural UCB/TS use a diagonal approximation with online SGD instead of replay retraining.
- Evaluation metric. Regret uses a constant 0.93 reference, so per-step regret can be negative, and recovery times depend on my chosen window and threshold.
- Untested architectures. I did not test a wide single network with biases, ReLU or Adam, so the capacity result only holds under NB1's original training setup.

## 8. References
- Agarwal, A., Luo, H., Neyshabur, B., & Schapire, R. E. (2017). Corralling a band of bandit algorithms. COLT, PMLR 65, 12–38.
- Agrawal, S., & Goyal, N. (2013). Thompson sampling for contextual bandits with linear payoffs. ICML, PMLR 28, 127–135.
- Allesiardo, R., Féraud, R., & Bouneffouf, D. (2014). A neural networks committee for the contextual bandit problem. ICONIP 2014, LNCS 8834, 374–381. https://doi.org/10.1007/978-3-319-12637-1_47
- Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). The nonstochastic multiarmed bandit problem. SIAM J. Comput. 32(1), 48–77.
- Blackard, J. A., & Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. Computers and Electronics in Agriculture 24(3), 131–151.
- Bottou, L., Peters, J., Quiñonero-Candela, J., Charles, D. X., Chickering, D. M., Portugaly, E., Ray, D., Simard, P., & Snelson, E. (2013). Counterfactual reasoning and learning systems: The example of computational advertising. JMLR 14, 3207–3260.
- Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). Loss of plasticity in deep continual learning. Nature 632, 768–774.
- Garivier, A., & Moulines, E. (2011). On upper-confidence bound policies for switching bandit problems. ALT 2011, LNCS 6925, 174–188.
- Ionides, E. L. (2008). Truncated importance sampling. Journal of Computational and Graphical Statistics 17(2), 295–311.
- Kakade, S. M., Shalev-Shwartz, S., & Tewari, A. (2008). Efficient bandit algorithms for online multiclass prediction. ICML, 440–447.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS 30, 6402–6413.
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. WWW '10, 661–670. https://doi.org/10.1145/1772690.1772758
- Lyle, C., Zheng, Z., Nikishin, E., Avila Pires, B., Pascanu, R., & Dabney, W. (2023). Understanding plasticity in neural networks. ICML, PMLR 202, 23190–23211.
- Osband, I., Blundell, C., Pritzel, A., & Van Roy, B. (2016). Deep exploration via bootstrapped DQN. NeurIPS 29, 4026–4034.
- Riquelme, C., Tucker, G., & Snoek, J. (2018). Deep Bayesian bandits showdown: An empirical comparison of Bayesian deep networks for Thompson sampling. ICLR.
- Statlog (Shuttle). UCI Machine Learning Repository. https://doi.org/10.24432/C5WS31
- Zhang, W., Zhou, D., Li, L., & Gu, Q. (2021). Neural Thompson sampling. ICLR.
- Zhou, D., Li, L., & Gu, Q. (2020). Neural contextual bandits with UCB-based exploration. ICML, PMLR 119, 11492–11502.
