
# Siwei Song (ss7871): Shared Representations for Efficient Neural Contextual Bandits

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Project paper:** [Shared Representations for Efficient Neural Contextual Bandits](paper.pdf)

## 1. Summary

This project investigates a shared-representation extension of NeuralBandit2 in which each committee configuration uses a shared neural encoder followed by action-specific reward prediction heads, rather than maintaining an independent neural network for every action.

I independently reproduce the original NeuralBandit algorithms and evaluate the proposed architecture on the Forest Cover Type dataset under both stationary and changing-label conditions. I also investigate capped inverse-probability updates and nonlinear action heads.

The proposed shared encoder with linear heads reduces the number of active trainable weights by approximately 84.8% while maintaining competitive accuracy compared with the independent-network committee.

## 2. What I changed vs. NeuralBandit

The original NeuralBandit2 maintains a separate multilayer perceptron (MLP) for each action within every committee configuration. My extension introduces the following modifications:

- **Shared encoder:** Independent MLPs within each configuration are replaced with one shared neural encoder.
- **Action-specific reward heads:** Each action retains its own prediction head while using the common contextual representation.
- **Shared representation updates:** After observing the selected action's reward, the shared encoder and the selected action's head are updated in every configuration. Other heads' parameters remain unchanged, although their predictions may change through the updated encoder.
- **Capped inverse-probability updates:** The neural update weight is capped at 100 to limit excessively large updates associated with actions selected with low probability. This modification is evaluated separately on both independent and shared architectures.
- **Nonlinear action heads:** An additional variant introduces an eight-neuron hidden layer within each action head to investigate the trade-off between model capacity, accuracy, and computational cost.

The original EXP3 configuration-selection mechanism, epsilon-greedy action-selection rule, and selected-action-only reward feedback are retained.

### Main implementation files

| File | Description |
|---|---|
| `reproduce/bandits.py` | Independent reproduction of NeuralBandit1, NeuralBandit2, NeuralBandit3, and comparison baselines |
| `reproduce/experiment.py` | Original-method experiments |
| `shared_bandit/model.py` | Proposed shared encoder with action-specific reward heads |
| `shared_bandit/independent_cap.py` | Independent-network models with optional capped updates |
| `shared_bandit/nonlinear_model.py` | Shared encoder with nonlinear action heads |
| `shared_bandit/holdout.py` | Training and frozen held-out evaluation |
| `shared_bandit/benchmark_resources.py` | Model size and computational resource comparison |

## 3. Why I expected it to help

In the original NeuralBandit architecture, independent reward predictors receive the same contextual input but learn separate representations. This can result in redundant parameters and prevents direct knowledge sharing across actions.

Inspired by representation sharing in multi-task learning, I hypothesized that a shared encoder could learn contextual features useful across multiple actions while action-specific heads preserve differences in their reward functions.

This architecture was expected to:

- Reduce redundant parameters and model storage.
- Allow information learned from selected-action feedback to influence representations used by other actions.
- Maintain competitive prediction performance with fewer trainable weights.

Additionally, inverse-probability weighting can produce large neural-network updates when an action has a low selection probability. Capping the update weight was expected to improve training stability, although it may introduce bias.

Representation sharing can also introduce interference or negative transfer between actions, so its effectiveness must be evaluated empirically rather than assumed.

## 4. Setup and how to run my code

### Requirements

- Python 3.12
- NumPy
- Numba
- Matplotlib
- SciPy

From `students/ss7871/`, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Navigate to the proposed method directory:

```bash
cd shared_bandit
```

### Reproduce the main held-out comparison

Run the following single command in Bash or PowerShell 7:

```bash
python prepare_holdout.py && python holdout.py --conditions stationary drift --seeds 13 14 15 16 17 --rounds 2000000 --workers 4 && python summarize_holdout.py --output results/holdout_summary
```

This command downloads and prepares the dataset, trains the capped independent NeuralBandit2 and shared-encoder committees, evaluates their frozen policies on held-out locations, and generates the aggregate and per-seed results.

The generated summary is available at:

```text
results/holdout_summary/summary.csv
```

The corresponding results reported in the paper are included in:

[`shared_bandit/reported_results/holdout/summary.csv`](shared_bandit/reported_results/holdout/summary.csv)

### Experimental settings

- Original reproduction seeds: 0–9
- Hyperparameter tuning seeds: 10–12
- Matched evaluation seeds: 13–17
- Train-test split seed: 2026
- Training decisions per run: 2,000,000
- Committee configurations: 15
- Hidden-layer sizes: 1, 5, 25, 50, 100
- Learning rates: 0.01, 0.1, 1
- Action exploration probability: 0.005
- EXP3 exploration parameter: 0.1
- Update-weight cap for the main comparison: 100
- Label-shift interval: 500,000 decisions

### Approximate runtime

The complete experiment requires 20 training runs of two million decisions each. Runtime depends on the CPU, number of workers, Numba compilation overhead, and held-out evaluation cost. Allow several minutes or longer for the complete comparison.

The resource benchmark reported in the paper measured approximately 3.16–4.49 seconds per 200,000 online decisions, depending on the architecture, using one CPU worker after warming Numba.

### Additional experiments

Detailed instructions for reproducing the original NeuralBandit methods, update-cap ablations, nonlinear-head experiments, and resource benchmarks are available in:

- [Original NeuralBandit reproduction](reproduce/README.md)
- [Shared-representation experiments](shared_bandit/README.md)
- [Reported experiment summaries](shared_bandit/reported_results/README.md)

## 5. Data

This project uses the publicly available [UCI Forest Cover Type dataset](https://archive.ics.uci.edu/dataset/31/covertype), which was also used in the original NeuralBandit paper.

The dataset contains 581,012 observations describing forest locations and seven forest-cover classes.

### Contextual bandit formulation

- **Context:** Each observation is represented by 94 binary features, obtained by converting the ten numerical features into five quantile bins each and retaining the 44 original binary indicators.
- **Actions:** The seven possible forest-cover classes.
- **Reward:** A reward of 1 if the selected action matches the correct class and 0 otherwise.
- **Feedback:** The learner observes only the reward associated with its selected action, rather than the correct class label.

### Evaluation protocols

Two evaluation protocols are used:

1. **Repeated-stream evaluation:** The dataset is repeatedly presented as an online stream. In the stationary condition, labels remain unchanged. In the changing-label condition, labels are cyclically shifted every 500,000 decisions.
2. **Held-out evaluation:** A fixed, class-stratified 80/20 split produces 464,810 training locations and 116,202 test locations. Feature-bin boundaries are calculated using only training locations. The model is frozen before evaluating expected policy accuracy on the test locations.

The dataset is downloaded automatically by the preparation scripts and is not committed to the repository.

## 6. Results

### 6.1 Main held-out comparison

Both architectures use capped inverse-probability updates. Results are reported as mean ± standard deviation across five matched random seeds.

| Method | Stationary expected test accuracy | Expected test accuracy after label shifts |
|---|---:|---:|
| NeuralBandit2 — independent networks | 71.6% ± 0.7 | 67.3% ± 0.9 |
| Proposed shared encoder with linear heads | 72.4% ± 0.9 | 69.2% ± 0.6 |

The proposed shared architecture achieves slightly higher mean held-out accuracy in both conditions while using substantially fewer trainable weights.

These differences are based on five runs using one fixed train-test split and should not be interpreted as establishing general superiority across datasets.

### 6.2 Repeated-stream evaluation and ablation studies

The following results measure accuracy over the final 100,000 decisions of the repeated stream, rather than held-out test accuracy.

| Method | Update cap | Stationary accuracy | Changing-label accuracy |
|---|---|---:|---:|
| NeuralBandit2 | No | 64.6% ± 0.4 | 55.3% ± 2.3 |
| NeuralBandit2 | Yes | 71.7% ± 1.6 | 67.3% ± 0.7 |
| Shared encoder, linear heads | No | 62.7% ± 1.0 | 57.0% ± 1.8 |
| Shared encoder, linear heads | Yes | 72.7% ± 0.5 | 69.0% ± 2.0 |
| Shared encoder, nonlinear heads | Yes | 73.4% ± 0.4 | 71.1% ± 0.5 |

Capping improves the observed performance of both independent and shared architectures, indicating that its effect should be considered separately from representation sharing.

Although nonlinear heads achieve higher final-window accuracy, their average accuracy over the entire changing-label stream is 65.9%, compared with 66.6% for linear heads. Therefore, nonlinear heads do not consistently outperform linear heads throughout the stream.

### Learning curves

![Repeated-stream accuracy comparison](shared_bandit/reported_results/stream/nonlinear_head_accuracy.png)

The curves show trailing 100,000-decision accuracy averaged across five runs. Vertical lines indicate label shifts. Accuracy decreases following each shift and subsequently recovers. The shared model with linear heads exhibits smaller drops following the first two shifts in these experiments, although this does not establish a general adaptation-speed advantage.

### 6.3 Model size and computational efficiency

| Architecture | Active trainable weights | Weight-array storage | Runtime per 200,000 decisions |
|---|---:|---:|---:|
| Independent NeuralBandit2 | 361,095 | 7.98 MB | 3.17 ± 0.04 s |
| Shared encoder, linear heads | 54,843 | 1.21 MB | 3.16 ± 0.01 s |
| Shared encoder, nonlinear heads | 82,290 | 1.81 MB | 4.49 ± 0.04 s |

The shared encoder with linear heads reduces the number of active trainable weights by approximately 84.8% compared with the independent committee at the same configuration widths.

While the shared linear-head architecture substantially reduces model storage, its measured runtime is similar to that of the independent committee. The nonlinear-head architecture introduces additional computational cost.

Overall, the primary finding is improved parameter efficiency with competitive accuracy, rather than a universal improvement in prediction performance or execution speed.

## 7. Limitations

- **Incomplete reproduction of the original paper:** The independently reconstructed NeuralBandit2 and NeuralBandit3 did not match all published experimental results. Some implementation details and baseline hyperparameters were not fully specified in the original paper.
- **Limited dataset coverage:** Experiments use only the Forest Cover Type dataset and one fixed train-test split. Additional datasets and independent splits are needed to establish generalizability.
- **Model-selection limitations:** Earlier architecture and update-cap decisions were informed by experiments on the full dataset, including locations later assigned to the held-out set.
- **Simulated non-stationarity:** Cyclic label shifts represent only one controlled form of distribution change and may not reflect real-world distribution shifts.
- **Update-weight clipping:** Capping modifies the original inverse-probability update rule and may introduce bias.
- **Unequal parameter budgets:** Architectures are compared at the same hidden-layer widths rather than under matched total parameter budgets.
- **Limited nonlinear-head evaluation:** Nonlinear heads are evaluated on repeated streams but not on the held-out test set.
- **Hardware-dependent runtime:** The computational benchmark is specific to the implementation and hardware and does not establish an isolated inference-speed advantage.

Future work could investigate parameter-matched architectures, alternative exploration strategies, more realistic forms of distribution shift, and applications to cost-aware LLM routing.

## 8. References

1. Allesiardo, R., Féraud, R., & Bouneffouf, D. (2014). [A Neural Networks Committee for the Contextual Bandit Problem](https://arxiv.org/abs/1409.8191). International Conference on Neural Information Processing, 374–381.

2. Agrawal, S., & Goyal, N. (2013). Thompson Sampling for Contextual Bandits with Linear Payoffs. International Conference on Machine Learning, 127–135.

3. Blackard, J. (1998). [Covertype](https://doi.org/10.24432/C50K5N). UCI Machine Learning Repository.

4. Kakade, S. M., Shalev-Shwartz, S., & Tewari, A. (2008). Efficient Bandit Algorithms for Online Multiclass Prediction. International Conference on Machine Learning, 440–447.

5. Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. International Conference on World Wide Web, 661–670.

6. Wu, S., Zhang, H. R., & Ré, C. (2020). [Understanding and Improving Information Transfer in Multi-Task Learning](https://arxiv.org/abs/2005.00944).

## Project Repository

[Shared Representations for Efficient Neural Contextual Bandits](https://github.com/WendySong31/Shared-Representations-for-Efficient-Neural-Contextual-Bandits)
