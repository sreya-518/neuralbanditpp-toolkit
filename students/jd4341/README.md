# Joseph Dekel (jd4341): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary

I stabilize NeuralBandit3 by clipping its importance weights (`NB3-clip`), and I replace each arm's EXP3 with Fixed-Share Hedge over the committee (C1, selected-arm full-information committee weighting). In an evaluation on five seeds with a pre-registered regret criterion and stationary-accuracy guard, against `NB3-clip`, C1 lowers post-drift oracle regret by <!-- num:RegretPct -->35<!-- /num -->% and raises stationary accuracy by <!-- num:AccDiff -->9.65<!-- /num --> points, on every seed. The recovery criterion fails: its mean condition was restored after the evaluation, which turned it from pass to fail without changing the overall pass via oracle regret. A post hoc analysis that subtracts matched stationary runs shows that C1 also pays <!-- num:ExcessPct -->56<!-- /num -->% less for the drift itself than `NB3-clip`, on all five evaluation seeds.

## 2. What I changed vs. NeuralBandit

- **`NB3-clip`:** NeuralBandit3 with the importance weight clipped to min(1/P, c). It is my stabilized baseline, not the original paper's method.
- **C1 (`NB3-clip+C1`):** selected-arm full-information committee weighting with fixed share. For each arm, EXP3 is replaced by Fixed-Share Hedge over the 15 committee members: when an arm is played, every member is scored on that arm by its squared error, and a fixed share α of the weight is spread uniformly. C1 is full-information over committee members for the selected arm only; unplayed arms still reveal nothing.

**Files that hold the change:**

- `src/nb/algos/neuralbandit.py` — NeuralBandit1/2/3 and the clipped importance weight (`NB3-clip`)
- `src/nb/algos/ours.py` — Fixed-Share Hedge and `NB3-clip+C1`
- `src/nb/algos/exp3.py` — EXP3, including the fixed-share step used in the ablation `NB3-clip+EXP3-FS`
- `src/nb/algos/__init__.py` — algorithm names, hyperparameters, and constructors
- `configs/base.yaml` — tuned hyperparameters and the tuning grids
- `docs/DEVIATIONS.md` — every protocol decision and when it was fixed relative to the runs

## 3. Why I expected it to help

I traced four gaps in NeuralBandit:

- **G1, blind exploration.** The exploration rate γ is constant and uniform over arms, and ignores how much the committee members disagree.
- **G2, unstable updates.** A non-greedy arm is played with probability γ/K = 0.005/7 ≈ 7.1×10⁻⁴, so its importance weight is K/γ = 1,400 (against about 1.004 for the greedy arm). That saturates the networks' sigmoid outputs; a saturated network all but stops learning. Clipping the weight (Ionides, 2008) trades a bias for lower variance.
- **G3, slow drift recovery.** EXP3 never forgets, so a committee member that earned its weight before a drift keeps it long after. Fixed-Share (Herbster & Warmuth, 1998) redistributes a constant fraction of the weight every round so the committee can track the best member of each segment; EXP3.S (Auer et al., 2002) is the bandit analogue.
- **G4, wasted information.** EXP3 credits only the committee member it sampled, although every member's prediction for the played arm can be scored against the revealed reward. C1 scores every member on the played arm (selected-arm full information).

## 4. Setup and how to run my code

- Python version and dependencies: Python 3.11; the direct dependencies are pinned in `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces my main result):
  ```bash
  python reproduce.py --profile main
  ```
  Quick check (under 5 minutes):
  ```bash
  python reproduce.py --profile smoke
  ```
  After a completed run, rebuild figures and tables from local `results/`:
  ```bash
  python reproduce.py --figures-only
  ```
  Tests (update rules, drift stream, metrics, and the decision rules):
  ```bash
  python -m pytest
  ```
- Random seed(s) used: tuning 997–999; development and the go/no-go 100–104; evaluation (primary claims) 0–4; five more seeds 5–9 (secondary).
- Approximate run time: about <!-- num:MainHours -->1.9<!-- /num --> hours on 8 workers from scratch (Apple M4 Pro, 14 CPU cores, 48 GB). `results/` is not committed.

## 5. Data

I use UCI Forest Covertype via scikit-learn (581,012 rows). Each continuous variable is cut into five equal-frequency bins and each categorical variable into indicators, which gives **94 binary features** as the context. The **7 cover types** are the actions. The reward is **1** if the played class is the true class, else 0. Each run shuffles the rows with its seed and plays them in a loop from a random start. The main drift setting shifts every label cyclically (`c → c+1 mod 7`) every 500k rounds. I also ran three scenarios with the same hyperparameters: the same shift every 250k rounds (fast), the shift phased in over 100k rounds (gradual), and a fresh random permutation of the labels every 500k rounds (permutation).

## 6. Results

<!-- table:readme_summary -->
| Method | Metric | Mean ± std over seeds |
|---|---|---|
| NB3-raw (NeuralBandit, paper-faithful) | Oracle regret, 500k–750k | 211,736 ± 35,818 |
| NB3-raw (NeuralBandit, paper-faithful) | Excess drift regret, 500k–750k | 47,093 ± 30,477 |
| NB3-raw (NeuralBandit, paper-faithful) | Accuracy, stationary, last 100k (%) | 32.6 ± 17.4 |
| NB3-clip (NeuralBandit, stabilized) | Oracle regret, 500k–750k | 104,732 ± 2,345 |
| NB3-clip (NeuralBandit, stabilized) | Excess drift regret, 500k–750k | 29,324 ± 2,638 |
| NB3-clip (NeuralBandit, stabilized) | Accuracy, stationary, last 100k (%) | 70.9 ± 0.4 |
| NB3-clip+C1 (my Neural Bandit++) | Oracle regret, 500k–750k | 67,600 ± 289 |
| NB3-clip+C1 (my Neural Bandit++) | Excess drift regret, 500k–750k | 12,987 ± 232 |
| NB3-clip+C1 (my Neural Bandit++) | Accuracy, stationary, last 100k (%) | 80.6 ± 0.2 |
<!-- /table -->

Excess drift regret is the drift run's oracle regret over 500k–750k minus the same seed's stationary-run oracle regret over the same rounds. It isolates the cost of the drift from C1's higher accuracy overall. I added it after the evaluation; it is descriptive.

![Cumulative oracle regret on evaluation seeds 0–4](figures/oracle_regret.png)

The plot shows seed-mean cumulative oracle regret (mistakes) for every method, stationary on the left and with cyclic label shifts every 500k rounds on the right. `NB3-clip+C1` has the lowest curve in both panels; LinUCB and CTS do not recover after the first drift.

I compare C1 (`NB3-clip+C1`) with `NB3-clip` on evaluation seeds 0–4, at the first drift, under the criteria fixed before any evaluation run, with one later correction to the recovery criterion (`docs/DEVIATIONS.md`, entries 20, 37, and 39):

> The recovery criterion is a fail, not a pass. All runs recovered, so the mean condition applies, and the mean favors `NB3-clip`. The overall pre-registered verdict is still a pass via oracle regret. The mean condition was restored after the main evaluation; this made the criterion stricter and turned recovery from a pass into a fail.

<!-- table:c1_main_criteria -->
| Criterion | Result | Evidence |
|---|---|---|
| Regret criterion: oracle regret, 500k–750k | pass | mean paired difference -37,132; 5/5 seeds favor C1; p = 5.2e-06 |
| Recovery criterion: recovery at 500k | fail | 3/5 seeds favor C1; recovered: NB3-clip+C1 5/5, NB3-clip 5/5; all runs recovered, so the mean condition applies, and the mean (+18,800 rounds) favors NB3-clip |
| Stationary guard: last-100k accuracy | pass | mean paired difference +9.65 pp; the limit is -1 pp |
| Pre-registered verdict | pass | via oracle regret |
| Regret criterion (secondary, drift at 1000k): oracle regret, 1000k–1250k | pass | mean paired difference -35,955; 5/5 seeds favor C1; p = 3.2e-04 |
| Recovery criterion (secondary, drift at 1000k): recovery at 1000k | fail | 2/5 seeds favor C1; recovered: NB3-clip+C1 5/5, NB3-clip 4/5; 1 run without a recovery time, so the mean condition does not apply |
| Drift at 1000k against the first drift (secondary) | agrees | regret criterion pass at the first drift, pass here; recovery criterion fail at the first drift, fail here |
<!-- /table -->

All methods on evaluation seeds 0–4, mean ± std over seeds. Oracle regret counts mistakes. Recovery outcomes are at the first drift; a run below 0.65 accuracy before the drift is "not learned".

<!-- table:results_main -->
| Method | Accuracy, stationary, last 100k (%) | Accuracy, drift, last 100k (%) | Total oracle regret, stationary | Total oracle regret, drift | Oracle regret, 500k–750k | Recovery at 500k: recovered / not recovered / not learned | Seconds per 100k rounds |
|---|---|---|---|---|---|---|---|
| Random | 14.3 ± 0.1 | 14.3 ± 0.2 | 1,285,775 ± 711 | 1,285,590 ± 319 | 214,268 ± 136 | 0 / 0 / 5 | 0.1 |
| Banditron | 59.7 ± 0.5 | 58.0 ± 1.1 | 631,140 ± 7,746 | 673,825 ± 8,241 | 118,852 ± 4,093 | 0 / 0 / 5 | 0.5 |
| LinUCB | 71.8 ± 0.1 | 31.3 ± 18.8 | 424,258 ± 1,636 | 882,790 ± 62,689 | 209,059 ± 897 | 0 / 5 / 0 | 3.4 |
| CTS | 72.0 ± 0.1 | 59.8 ± 3.1 | 422,177 ± 1,045 | 845,522 ± 20,268 | 208,605 ± 880 | 0 / 5 / 0 | 3.5 |
| NB2 | 61.4 ± 0.3 | 57.7 ± 1.3 | 610,578 ± 20,285 | 697,898 ± 16,127 | 131,570 ± 5,279 | 0 / 0 / 5 | 9.4 |
| NB3-raw | 32.6 ± 17.4 | 7.5 ± 6.4 | 965,551 ± 190,767 | 1,181,190 ± 93,411 | 211,736 ± 35,818 | 0 / 0 / 5 | 9.5 |
| NB3-clip | 70.9 ± 0.4 | 67.6 ± 1.0 | 462,640 ± 2,878 | 537,088 ± 15,449 | 104,732 ± 2,345 | 5 / 0 / 0 | 7.7 |
| NB3-clip+C1 | 80.6 ± 0.2 | 77.2 ± 0.2 | 331,710 ± 1,076 | 377,255 ± 1,367 | 67,600 ± 289 | 5 / 0 / 0 | 7.6 |
<!-- /table -->

Reproduction: my stationary last-100k accuracy against the accuracy the original paper reports in its Section 5. A run has collapsed if its last-100k accuracy is below 50%.

<!-- table:reproduction_main -->
| Method | Original, Sec. 5 (%) | Ours, last 100k (%) | Ours − original (pp) | Collapsed runs of 5 |
|---|---|---|---|---|
| Banditron | 57 | 59.7 ± 0.5 | +2.7 | 0 |
| LinUCB | 72 | 71.8 ± 0.1 | -0.2 | 0 |
| CTS | 73 | 72.0 ± 0.1 | -1.0 | 0 |
| NB2 | 76 | 61.4 ± 0.3 | -14.6 | 0 |
| NB3-raw | 73 | 32.6 ± 17.4 | -40.4 | 5 |
<!-- /table -->

Saturated networks (no output in [0.01, 0.99] within a 1,000-round block), per learning rate λ; NB1 pools its five configurations with each λ.

<!-- table:saturation_main -->
| Method | λ = 0.01, stationary / drift (%) | λ = 0.1, stationary / drift (%) | λ = 1, stationary / drift (%) |
|---|---|---|---|
| NB1 | 43.0 / 42.7 | 79.0 / 77.9 | 84.0 / 84.2 |
| NB2 | 51.9 / 52.7 | 82.1 / 81.4 | 87.2 / 84.8 |
| NB3-raw | 48.9 / 49.7 | 81.2 / 81.3 | 91.0 / 90.5 |
| NB3-clip | 0.0 / 0.0 | 0.0 / 0.0 | 1.7 / 1.8 |
| NB3-clip+C1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.4 / 0.5 |
<!-- /table -->

Robustness, with every hyperparameter fixed: three further drift scenarios on seeds 0–4 (`NB3-clip+C1` against `NB3-clip` at the first drift).

<!-- table:scenario_summary -->
| Scenario | Drift every | Oracle regret window | NB3-clip | NB3-clip+C1 | NB3-clip+C1 − NB3-clip | p | Recovery, NB3-clip+C1 better / tie / worse | Accuracy, last 100k, NB3-clip / NB3-clip+C1 (%) |
|---|---|---|---|---|---|---|---|---|
| fast | 250k | 250k–500k | 99,530 ± 4,247 | 67,524 ± 521 | -32,006 ± 4,081 (5/5) | 6.2e-05 | 4 / 0 / 1 | 64.5 / 75.2 |
| gradual | 500k | 500k–750k | 116,454 ± 1,434 | 82,903 ± 181 | -33,551 ± 1,401 (5/5) | 7.3e-07 | 4 / 0 / 1 | 68.8 / 77.0 |
| permutation | 500k | 500k–750k | 104,575 ± 9,762 | 68,116 ± 5,615 | -36,458 ± 4,767 (5/5) | 6.9e-05 | 4 / 0 / 1 | 67.2 / 77.8 |
<!-- /table -->

Robustness: seeds 5–9 added to seeds 0–4. The check (entry 45) is whether the two pre-registered quantities keep their sign.

<!-- table:c1_main10_agreement -->
| Mean paired difference, NB3-clip+C1 − NB3-clip | Seeds 0–4 | Seeds 0–9 | Sign |
|---|---|---|---|
| Oracle regret, 500k–750k | -37,132 | -37,478 | agrees |
| Accuracy, stationary, last 100k (pp) | +9.65 | +9.66 | agrees |
| Recovery time at 500k if every run recovered, rounds (not part of the check) | +18,800 | -9,200 | differs |
<!-- /table -->

Ablation of committee weighting × forgetting on seeds 0–4: paired differences A − B, with the seeds favoring A in parentheses. `NB3-clip+EXP3-FS` adds C1's fixed-share step to each arm's EXP3; `NB3-clip+C1-alpha0` is C1 without forgetting. `NB3-clip+EXP3-FS` and `NB3-clip` are tuned separately (γ_model 0.1 and 0.3), so the EXP3 contrast also changes γ_model and does not isolate forgetting; a post hoc check on the tuning seeds only, with γ_model = 0.3 in both, gives nearly the same effect (DEVIATIONS entry 41).

<!-- table:ablation_2x2_main_contrasts -->
| Contrast | Accuracy, stationary (pp) | p | Oracle regret, 500k–750k | p | Recovery: A better / tie / B better | Total oracle regret, drift | p |
|---|---|---|---|---|---|---|---|
| Forgetting under EXP3: NB3-clip+EXP3-FS − NB3-clip | +3.67 ± 0.40 (5/5) | 3.2e-05 | -18,178 ± 2,686 (5/5) | 1.1e-04 | 2 / 0 / 3 | -59,222 ± 13,833 (5/5) | 6.7e-04 |
| Forgetting under C1 weighting: NB3-clip+C1 − NB3-clip+C1-alpha0 | -0.06 ± 0.29 (2/5) | 0.649 | -39,931 ± 34,057 (5/5) | 0.059 | 5 / 0 / 0 | -140,274 ± 123,642 (5/5) | 0.064 |
| Weighting without forgetting: NB3-clip+C1-alpha0 − NB3-clip | +9.72 ± 0.30 (5/5) | 2.0e-07 | +2,800 ± 36,017 (3/5) | 0.870 | 3 / 0 / 2 | -19,560 ± 129,136 (3/5) | 0.752 |
| Weighting with fixed share: NB3-clip+C1 − NB3-clip+EXP3-FS | +5.98 ± 0.19 (5/5) | 2.5e-07 | -18,954 ± 877 (5/5) | 1.1e-06 | 3 / 0 / 2 | -100,611 ± 2,471 (5/5) | 8.7e-08 |
<!-- /table -->

## 7. Limitations

- **One dataset, simulated drift.** Every drift remaps the labels of Covertype; drift in web traffic also changes contexts and rewards gradually and partially.
- **Tuning matches the main drift.** I tuned C1's η and α on a drift of the same type and period as the main evaluation drift. The three scenarios test other periods and shapes, but not drifts of unknown structure.
- **Edge of the grids.** Three selections lie on the edge of their grids (`NB3-clip`: c = 3 and γ_model = 0.3; C1: η = 1); I kept them as the rule specifies, so better values may lie outside the grids.
- **Fewer rounds and seeds than the original paper.** My primary claims rest on five evaluation seeds; the five extra seeds are a secondary check.
- **The recovery criterion fails at both drifts.** C1's gain is in oracle regret, not in returning faster to its own pre-drift level.
- **Forgetting is not always needed.** Forgetting adds nothing under the gradual drift, and the selected-arm full-information weighting lowers post-drift oracle regret reliably only together with forgetting.
- **No regret bound.** The networks make the problem non-convex, and Fixed-Share's guarantee covers only the weighting step.
- **Compute.** A committee round costs about twice a LinUCB round.
- **Unexplained reproduction gap.** The original paper's committees reach accuracies that mine reach only with clipped weights, and I could not determine why.
- **Stationary linear baselines only.** I compare only against stationary linear baselines; drift-aware bandits such as discounted or sliding-window UCB and change-detecting contextual bandits (Garivier & Moulines, 2011; Wu et al., 2018) are not included, so the robustness results hold relative to NeuralBandit and stationary baselines.
- **No modern neural-bandit baselines.** I do not compare against NeuralUCB or NeuralTS (Zhou et al., 2020; Zhang et al., 2021); that is future work.

## 8. References

- Allesiardo, Féraud & Bouneffouf (2014). *A Neural Networks Committee for the Contextual Bandit Problem.* ICONIP 2014, LNCS 8834, pp. 374–381. [doi:10.1007/978-3-319-12637-1_47](https://doi.org/10.1007/978-3-319-12637-1_47) / [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)
- Herbster & Warmuth (1998). *Tracking the Best Expert.* Machine Learning. [doi:10.1023/A:1007424614876](https://doi.org/10.1023/A:1007424614876)
- Auer, Cesa-Bianchi, Freund & Schapire (2002). *The Nonstochastic Multiarmed Bandit Problem.* SIAM J. Comput. [doi:10.1137/S0097539701398375](https://doi.org/10.1137/S0097539701398375)
- Ionides (2008). *Truncated Importance Sampling.* J. Comput. Graph. Stat. [doi:10.1198/106186008X320456](https://doi.org/10.1198/106186008X320456)
- Li, Chu, Langford & Schapire (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation.* WWW '10. [doi:10.1145/1772690.1772758](https://doi.org/10.1145/1772690.1772758) / [arXiv:1003.0146](https://arxiv.org/abs/1003.0146)
- Agrawal & Goyal (2013). *Thompson Sampling for Contextual Bandits with Linear Payoffs.* ICML. [arXiv:1209.3352](https://arxiv.org/abs/1209.3352)
- Kakade, Shalev-Shwartz & Tewari (2008). *Efficient Bandit Algorithms for Online Multiclass Prediction.* ICML. [doi:10.1145/1390156.1390212](https://doi.org/10.1145/1390156.1390212)
- Freund & Schapire (1997). *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting.* JCSS. [doi:10.1006/jcss.1997.1504](https://doi.org/10.1006/jcss.1997.1504)
- Zhou, Li & Gu (2020). *Neural Contextual Bandits with UCB-based Exploration.* ICML. [arXiv:1911.04462](https://arxiv.org/abs/1911.04462)
- Zhang, Zhou, Li & Gu (2021). *Neural Thompson Sampling.* ICLR. [arXiv:2010.00827](https://arxiv.org/abs/2010.00827)
- Riquelme, Tucker & Snoek (2018). *Deep Bayesian Bandits Showdown.* ICLR. [arXiv:1802.09127](https://arxiv.org/abs/1802.09127)
- Garivier & Moulines (2011). *On Upper-Confidence Bound Policies for Switching Bandit Problems.* ALT 2011, pp. 174–188. [doi:10.1007/978-3-642-24412-4_16](https://doi.org/10.1007/978-3-642-24412-4_16)
- Besbes, Gur & Zeevi (2019). *Optimal Exploration–Exploitation in a Multi-Armed Bandit Problem with Non-Stationary Rewards.* Stochastic Systems 9(4):319–337. [doi:10.1287/stsy.2019.0033](https://doi.org/10.1287/stsy.2019.0033)
- Wu, Iyer & Wang (2018). *Learning Contextual Bandits in a Non-stationary Environment.* SIGIR. [doi:10.1145/3209978.3210051](https://doi.org/10.1145/3209978.3210051) / [arXiv:1805.09365](https://arxiv.org/abs/1805.09365)
- Strehl, Langford, Li & Kakade (2010). *Learning from Logged Implicit Exploration Data.* NIPS. [arXiv:1003.0120](https://arxiv.org/abs/1003.0120)
- Bottou et al. (2013). *Counterfactual Reasoning and Learning Systems: The Example of Computational Advertising.* JMLR 14:3207–3260. [arXiv:1209.2355](https://arxiv.org/abs/1209.2355)
- Gama et al. (2014). *A Survey on Concept Drift Adaptation.* ACM Comput. Surv. [doi:10.1145/2523813](https://doi.org/10.1145/2523813)
- Blackard & Dean (1999). *Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types from Cartographic Variables.* Comput. Electron. Agric. [doi:10.1016/S0168-1699(99)00046-0](https://doi.org/10.1016/S0168-1699(99)00046-0)

## Appendix: Folder layout

| Path | Contents |
|---|---|
| `src/nb/data/covtype.py` | download, 94-feature binary encoding, and cache of Covertype |
| `src/nb/env.py` | the seeded bandit stream and its drifts |
| `src/nb/algos/` | Random, Banditron, LinUCB, CTS, EXP3, the NeuralBandit committee, and C1 (`ours.py`) |
| `src/nb/metrics.py` | accuracy, oracle and 93%-reference regret, excess drift regret, drift recovery, collapse, paired tests |
| `src/nb/run.py` | the parallel runner, result files, and tuning selection |
| `configs/` | `base.yaml` (hyperparameters and tuning grids) and one file per profile |
| `results/` | local only: one `.npz` file per run; produced by `reproduce.py` |
| `scripts/` | the output scripts above |
| `figures/`, `paper/tables/` | generated locally; only the paper figures (plus `oracle_regret.png`) and the paper's `\input` `.tex` tables (plus `numbers.tex`) are committed |
| `paper/` | `main.tex` and `refs.bib` |
| `docs/DEVIATIONS.md` | every deviation and protocol decision, and when it was fixed relative to the runs |
| `tests/` | `pytest` tests |