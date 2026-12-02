# Forest Covertype reproducibility study

This study asks whether the two EXP3 committees from Allesiardo, Féraud and Bouneffouf (2014) recover after abrupt changes in the reward associated with each class. A round consists of observing 94 binary forest features, predicting one of seven cover classes, receiving a binary reward for that prediction and updating the policy. We score the actual exploratory action before every update.

## Results

The table gives the mean and sample standard deviation of online accuracy in the last 100,000 rounds across three seeds.

| Learner | Stationary | Cyclic label changes |
|---|---:|---:|
| NeuralBandit1 | 44.72% ± 6.77 pp | 6.45% ± 5.06 pp |
| NeuralBandit2 | 65.20% ± 1.33 pp | 60.25% ± 2.46 pp |
| NeuralBandit3 | 64.62% ± 1.19 pp | 59.97% ± 1.80 pp |
| Banditron | 56.58% ± 0.45 pp | 55.89% ± 1.13 pp |

Both neural committees finished ahead of Banditron in every run. Their mean endpoints were close, with a 0.28 percentage-point advantage for NB2 in the cyclic setting. The paper found a drift advantage for NB3 on its longer stream. Here NB2 dropped from 62.83% to 31.89% across the 25,000-round windows immediately before and after the first label shift, recovered to 59.26% immediately before the second shift, dropped to 30.48%, and ended at 60.78% in the last 25,000 rounds. The fixed NB1 configuration performed poorly under the same exploration rule. A uniformly random policy has expected accuracy 1/7 for every class distribution.

## Methods and differences from the paper

- **Data.** The supplied Stage 2 preprocessing fits five equal-frequency bins to each of ten continuous features using the training partition, and retains 44 binary indicators. We loop through the resulting shuffled 348,607-row training partition with a random starting offset per seed. Train, validation and test remain row-disjoint. All metrics in this Forest experiment describe online performance on the replayed training stream. They do not estimate geographic generalization.
- **Design.** Each combination of four learners, two streams and three seeds receives 1.5 million rounds. In the cyclic stream, the class-action mapping advances one position modulo seven after rounds 500,000 and 1,000,000. Seeded starting offsets match across all learners; the two regimes for each learner and seed share initialization and random draws up to the first label change.
- **Neural updates.** Networks use one sigmoid hidden layer, a sigmoid output, zero bias terms, and half squared error. Weights start independently in the interval (−0.5, 0.5). An epsilon-greedy policy uses ε = 0.005. Each candidate network of the played action gets the same scalar reward and inverse-propensity gradient. The denominator conditions on the sampled committee configuration(s): 1−ε+ε/7 for the highest-scoring arm and ε/7 otherwise. Conditioning leaves the selected-action importance-weighted gradient unbiased over the action draw for each realized committee selection.
- **Committees.** The fixed NB1 has 25 hidden units and learning rate 0.01. NB2 and NB3 use four candidate pairs of (width, learning rate): (1, 0.01), (5, 0.01), (5, 0.1), and (25, 0.01). EXP3 uses a 0.1 exploration weight, reward importance weighting by the probability of sampling the expert, and log weights for numerical stability. NB2 draws one expert for all actions. NB3 samples an expert independently per action, compares the resulting arm scores, then assigns the round's shared reward to every selector's sampled expert. This follows the final instruction of Algorithm 3 literally. Another credit-assignment convention could produce different results.
- **Linear baseline.** Banditron predicts the highest-scoring class with ε-greedy exploration. For an input vector x it subtracts x from the greedy arm's weights and adds the observed binary reward times x divided by the played action's propensity to the played arm's weights.
- **Scope.** The original study reports ten runs over a shuffled loop of the full dataset, a 15-member committee (five widths × three step sizes), an offline 93% classifier as regret reference, and plots through ten million rounds. We retain the action and model exploration settings and actual drift interval. We narrow the grid, number of seeds and horizon, restrict the stream to the prepared training partition, and report observed accuracy. The original final stationary percentages (NB2 76%, NB3 73%, Banditron 57%) provide context for different protocols. An omitted comparator or different EXP3 credit rule could change the learner ranking. No causal ablation separates the benefit of model diversity from expert selection in this Forest experiment.

## Reproduce

From this directory, using Python 3.12 and a C++17 compiler:

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8
python run.py --workers 3
```

The runner finds the original `02_Stage2_Baselines/data/forest_prepared.npz` in the project tree. Use `--data /path/to/forest_prepared.npz` for another location and `--out /path/to/results` to choose a separate results directory. The temporary executable and sparse data cache are removed after each run. The run environment used GCC 14.2 on Linux. Exact random-trace agreement can depend on the C++ standard library and floating-point implementation.

| File | Purpose |
|---|---|
| `protocol.json` | Stream schedule, seeds, learners, metrics and settings fixed before execution |
| `forest.cpp` | Learners, sparse stream replay and deterministic numerical checks |
| `run.py` | Dataset adapter, build command, parallel independent runs and CSV export |
| `summarize.py` | Aggregate per-seed results and draw the figure |
| `results/curves.csv` | Hits and row counts in every 25,000-round window, by learner, stream and seed |
| `results/by_seed.csv` | Prespecified per-seed windows, including adjacent blocks on either side of drift |
| `results/summary.csv` | Per-configuration means and between-seed sample standard deviations |
| `results/forest_learning.png` | Learning curves; each point averages the three seeds in that window |
| `results/checks.txt` | Gradient, propensity, EXP3, chosen-arm isolation and Banditron verification |

Aggregation also checks that the two regimes agree in every 25,000-round block through round 500,000 and that all 24 runs reached the protocol horizon. Seed dispersion describes algorithmic variation on this fixed data source.

## Sources

- Allesiardo, Féraud and Bouneffouf (2014), *A Neural Networks Committee for the Contextual Bandit Problem*, Algorithms 1–3, Section 5 and Figure 1. https://arxiv.org/abs/1409.8191
- Kakade, Shalev-Shwartz and Tewari (2008), *Efficient Bandit Algorithms for Online Multiclass Prediction*, Algorithm 1. https://doi.org/10.1145/1390156.1390212
- Blackard (1998), UCI Covertype, CC BY 4.0. The Stage 2 package documents quantization, splitting and source fingerprints. https://doi.org/10.24432/C50K5N
