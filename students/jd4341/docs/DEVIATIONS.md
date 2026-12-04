# Deviations and implementation choices

This file lists every place where the code departs from, or fills a gap in, Allesiardo, Féraud & Bouneffouf, *A Neural Networks Committee for the Contextual Bandit Problem* (arXiv:1409.8191). Below, "the paper" is that paper and "our paper" is `paper.pdf`. Each entry gives **what** we do and, where relevant, **why** and the **effect**. Entries were added as decisions were made; where it matters, an entry or its section says when it was fixed relative to the runs.

## A. Contradictions in the paper

1. **Update indicator.** Eq. (1) uses 1[k̂_t = k] (the greedy arm); Alg. 1 uses an undefined k_t. We use the played arm k̃_t.
   - Why: only the played arm's reward is revealed, so only its networks can be updated.
   - Effect: none intended; this is the only implementable reading.
2. **Theorem 1.** As written, the proof sums P_t(k) · 1[k̂_t = k] / P_t(k) over k, which does not remove the 1/P_t(k) because k̂_t is not random given the history. Corrected statement, which our paper uses: with the indicator on the played arm k̃_t ~ P_t and P_t(k) > 0 for all k, E_{k̃_t ~ P_t}[Δ̃_t^{n,k} | history, x_t, y_t] = Δ_t^{n,k}, the full-information step computed with the true reward y_{t,k}.
   - Effect: none on the code.
3. **Regret reference.** Def. 2 defines regret against the best arm each round, but the experiments measure against an unnamed offline model with 93% accuracy. We compute both and always label them:
   - **93%-reference regret** = Σ_s (0.93 − r_s), used only for the replica of the paper's Fig. 1. It is our reconstruction of the paper's reference: the offline model's per-round predictions are unavailable, so we use its expected reward of 0.93 per round. It is not a true regret; its slope turns negative whenever accuracy exceeds 93%.
   - **Oracle regret** = Σ_s (1 − r_s), i.e. cumulative mistakes. Covertype reveals the true class, so the best arm earns 1 every round, which matches Def. 2. All of our own claims use oracle regret and accuracy.
   - Effect: our oracle-regret numbers are not comparable to the paper's regret axis; only the Fig. 1 replica is.
4. **Weight shape.** W is K×N in the text but N×K in Alg. 1. We store weights arm-major, (K, N) per model. Physically, the hidden units of all 15 models for one arm are packed into one block, so one gather computes every model at once.
   - Effect: none; layout only.
5. **Overclaim.** The conclusion says NB beats LinUCB and CTS, but Sec. 5 reports NB3 ≈ LinUCB ≈ CTS on stationary data. We compare against the Sec. 5 numbers.

## B. Details the paper leaves out

6. **NB2 propensity.** The importance weight uses the probability under the policy that actually acted, i.e. the sampled model's γ-greedy policy.
7. **NB3 EXP3 update.** Only the played arm's EXP3 is updated, with reward y and the model that arm sampled.
8. **Baseline hyperparameters.** LinUCB α, the CTS variance scale v, and Banditron's γ are not given. They are tuned on the 100k-round stationary prefix of tuning seed 999 and selected by oracle regret, then fixed. Grids: Banditron γ ∈ {0.005, 0.01, 0.05, 0.1}; LinUCB α ∈ {0.01, 0.1, 0.5, 1}; CTS v ∈ {0.01, 0.1, 0.5, 1}.
9. **Hidden layers and weight seed.** Listed as model parameters but never varied in the paper; we do not vary them either (one hidden layer; initial weights come from the run's algorithm seed).

## C. Numerical problems

10. **IPS blow-up.** With γ = 0.005 and K = 7, the importance weight is K/γ = 1,400 on exploration rounds, so with λ = 1 the effective step is about 1,400. NB1, NB2, and `NB3-raw` use the raw weight exactly as written. Every run logs, per 1,000-round block, the fraction of λ = 1 networks that saturate (entry 28).
11. **EXP3 overflow.** EXP3 weights are kept in log-space.
12. **`NB3-clip`.** Not from the paper. Identical to `NB3-raw` except the importance weight is min(1/P_t(k̃_t), c).
    - Why: a stabilized baseline, so that no gain of our method can come merely from avoiding the raw-weight instability.
    - Effect: bounded steps; the update is no longer unbiased (Theorem 1) for arms with P_t(k) < 1/c, i.e. it under-weights exploration rounds.

## D. Experimental protocol

13. **Seeds.**
    - 997–999: tuning only. The drift-stream tuning of `NB3-clip` and C1 uses all three; the baselines' 100k-round stationary prefix uses 999.
    - 100–104: development and decision runs, including the C1 go/no-go. The smoke run uses seed 100, because the learning-speed threshold is decided on it. Seeds 103 and 104 were added before the go/no-go analysis, so that it uses five seeds. At that point the C1 runs on 100–102 had finished but had not been examined; an earlier summary of the `NB3-raw` and `NB3-clip` dev runs had been seen.
    - 0–4 (`main`), 5–9 (`more_seeds`, entry 45), and 0–9 if the `full` profile is run: evaluation only, never used for tuning or decisions.
    - Each seed spawns independent data and algorithm generators (`SeedSequence(seed).spawn(2)`), so every algorithm sees the identical stream for a given seed and comparisons can be paired by seed.
14. **Run length.** `main` uses T = 1.5M rounds, 5 seeds, and 2 drifts, instead of the paper's 2.5M rounds, 10 runs, and 4 drifts.
    - Why: compute and schedule.
    - Effect: fewer drifts per run and wider confidence intervals; the Fig. 1 replica covers 1.5M rounds instead of 2.5M.
15. **`NB3-clip` tuning.** On the drift tuning streams of seeds 997–999 (T = 1M, one drift at 500k): c ∈ {3, 10, 100} × γ_model ∈ {0.01, 0.03, 0.1, 0.3}, 12 configurations. The initial project plan specified c ∈ {10, 100} on seed 999 and fixed γ_model = 0.1; NB2 and `NB3-raw` keep γ_model = 0.1.
    - Why: the baseline that C1 is compared against gets the same drift-aware tuning as C1. A first run on seed 999 alone, over c ∈ {10, 100} × γ_model ∈ {0.03, 0.1, 0.3}, selected the smallest value of both parameters, and neighboring configurations differed by up to 29 points of accuracy. The grid was therefore extended downward and the metrics averaged over three seeds.
    - Effect: a stronger stabilized baseline, selected less by single-seed noise.
16. **C1 tuning.** On the same three drift tuning streams, with the c selected for `NB3-clip`: η ∈ {0.1, 1} × α ∈ {1e-4, 1e-3, 1e-2}. The initial project plan specified the 100k-round stationary prefix instead.
    - Why: that prefix never contains a drift, and adapting after drift is C1's main purpose.
    - Effect: η and α are chosen for adaptation. Limitation: the tuning drift has the same type and period as the evaluation drift, so C1's gains may be optimistic for drifts of unknown shape or timing.
17. **Selection rule** (identical for entries 15 and 16, fixed before any run). Each metric is first averaged over the tuning seeds; a configuration that does not recover on some seed has mean recovery "not recovered". Then:
    1. keep configurations whose pre-drift accuracy (rounds 400k–500k) is within 1 percentage point of that method's best configuration;
    2. among those, find the lowest oracle regret over rounds 500k–750k;
    3. among configurations within 1% of that lowest regret, pick the shortest drift recovery. Any remaining tie goes to the lower regret, so the choice is deterministic.

    A selection on the edge of its grid is kept and reported in F.
18. **NB1 configuration.** The paper gives no hidden size or λ for NB1. NB1 runs separately at each of the 15 committee configurations, with γ = 0.005, named `NB1-h<hidden>-lr<λ>`. Best, median, and worst are reported as descriptive statistics labeled "in hindsight"; they feed no decision.
19. **Accelerated-drift sanity setting `drift5k`.** Smoke profile only: labels shift every 5k rounds (3 drifts in 20k).
    - Why: the 500k schedule never fires within the 20k-round smoke run.
    - Effect: none on reported results. It only verifies that labels change and that algorithms receive the new feedback. No drift-recovery metric is computed on it.
20. **C1 go/no-go**, on dev seeds 100–104, against `NB3-clip`. C1 passes if the regret criterion or the recovery criterion holds, and the stationary guard holds:
    1. Regret criterion: post-drift oracle regret over rounds 500k–750k in the drift setting, on all 5 seeds. The mean paired difference favors C1 and at least 3 of the 5 seeds favor it. The paired t-test is reported.
    2. Recovery criterion: per seed, C1's recovery outcome is compared with `NB3-clip`'s (entry 37). The criterion holds if at least 3 of the 5 seeds favor C1, C1 has at least as many recovered runs as `NB3-clip`, and, when every run has a recovery time, the mean paired difference in recovery time favors C1. If any run has no recovery time, the mean and the t-test of recovery are skipped and the mean condition does not apply.
    3. Stationary guard: in the stationary setting, the mean paired difference in last-100k accuracy is no more than 1 percentage point below `NB3-clip`.

    Reported: every paired difference with mean ± std and p-value; per-seed recovery times; the numbers of recovered, not recovered, and not learned runs out of 5; the median recovery time where it is defined; and the mean recovery time over recovered runs only, with n, as a description that is never compared across methods. The stationary accuracy difference between `NB3-clip` and `NB3-clip+C1` is reported separately. Dev results are labeled preliminary; final claims come only from evaluation seeds 0–4.
    - History: first approved with seeds 100–102, at least 2 of 3 seeds for either metric, and a mean paired difference for recovery as well. Before the go/no-go analysis, the per-seed comparison and the censoring rules (entry 37) were added, and the go/no-go was moved to five seeds (entry 13).
    - Correction (after the main evaluation): as first written, this entry and entry 39 dropped the mean condition for recovery. Both were corrected: the condition still applies whenever every run has a recovery time. The correction makes the rule stricter. It leaves the go/no-go verdict unchanged, because one dev run has no recovery time, and it turns the recovery criterion of the main evaluation from pass to fail.
21. **Scope.** Only C1 is implemented. Exploration (gap G1 in our paper) is unchanged: C2 from our paper's Future Work (committee-mean scoring, disagreement-based exploration, and bootstrap training) is not implemented.

## E. Implementation choices

22. **Binning.** Edges are the 20/40/60/80% quantiles of each continuous column over the full dataset, as in the paper's offline recoding. A value equal to an edge goes to the upper bin, and every variable always gets 5 columns.
    - Effect: where values tie, bins are only approximately equal-frequency. Measured bin shares range from 16.5% to 22.3% (Slope, hydrology distances, and hillshade); Elevation, Aspect, roadway, and fire-point distances are within 0.2 points of 20%.
23. **Contexts as active indices.** Every binarized row has exactly 12 ones (one bin per continuous variable, one wilderness area, one soil type), so a context is stored as its 12 feature indices and the first layer sums 12 weight rows.
    - Effect: exact; speed only.
24. **Loss convention.** Backpropagation minimizes ½(y − ŷ)² (the paper says "quadratic error"). The C1 Hedge loss is (y − ŷ)² ∈ [0, 1], computed from the predictions made before the networks are updated.
    - Effect: the factor ½ is equivalent to halving λ relative to the (y − ŷ)² convention.
25. **Tie-breaking.** Argmax ties go to the lowest arm index.
26. **LinUCB.** Disjoint per-arm model (Li et al. 2010, Alg. 1) with A⁻¹ maintained by Sherman–Morrison.
27. **CTS.** Disjoint per-arm models; each round samples each arm's score x·μ̃_k ~ N(x·μ̂_k, v² xᵀB_k⁻¹x) directly.
    - Effect: exactly equivalent to sampling μ̃_k ∈ R^94 for disjoint arms, since the decision depends only on these scores; far cheaper.
28. **Saturation.** Within a 1,000-round block, a network is saturated if none of its outputs falls in [0.01, 0.99]. Runs log the saturated fraction separately for each learning step (`saturation_lr0.01`, `saturation_lr0.1`, `saturation_lr1`); the metric of entry 10 is `saturation_lr1`.
    - Why the extra two: with raw importance weights, λ = 0.01 networks saturate too, because an exploration round's effective step is 0.01 × 1,400 = 14.
29. **Drift recovery.** The pre-drift level is the accuracy over the 10k rounds before the drift. Recovery time is the first round t ≥ drift + 10k (so the window is fully post-drift) at which the 10k-round moving accuracy is within 2 points of the pre-drift level, minus the drift round. It is measured at 1,000-round resolution, so the minimum measurable value is 10k rounds; more than 500k counts as "not recovered". A run whose accuracy over the 10k rounds before the drift is below 0.65 gets no recovery time (entry 37).
30. **Configuration files.** Shared hyperparameters and tuning grids live in `configs/base.yaml`, in addition to the profile files (`smoke`, `dev`, `ablation`, `scenarios`, `more_seeds`, `main`, `full`).

## F. Selected hyperparameters

`reproduce.py` applies the selection rules to `results/tuning/`, writes the outcome to `results/tuning/selection.json`, and stops if `configs/base.yaml` disagrees with it.

31. **Baselines** (entry 8; oracle regret over the 100k-round stationary prefix of seed 999):
    - Banditron γ = 0.01: regret 45,096; the next best, γ = 0.05, has 46,755.
    - LinUCB α = 0.01: 28,786. This is the smallest value in the grid, but the grid is nearly flat: α = 0.1 has 28,833 (+0.2%).
    - CTS v = 0.1: 28,857; v = 0.01 has 29,005.
32. **`NB3-clip`** (entries 15 and 17, metrics averaged over seeds 997–999): c = 3, γ_model = 0.3. Mean pre-drift accuracy 0.698 and mean post-drift oracle regret 103,378. Mean drift recovery is "not recovered": seed 997 does not get back within 2 points of its pre-drift level within 500k rounds, while seeds 998 and 999 do after 184k and 149k rounds.
    - Both values lie on the edge of the grid (the smallest c and the largest γ_model). As entry 17 specifies, the selection is kept.
    - c = 3 is stable: all four c = 3 configurations reach 0.68–0.70 before the drift on every seed. Every c = 10 configuration falls to 0.37 or below on at least one seed, and no c = 100 configuration exceeds 0.45 on any seed. The earlier single-seed choice (c = 10, γ_model = 0.03, at 0.710 on seed 999) reaches only 0.077 and 0.255 on seeds 997 and 998.
    - Collapsed runs can show a drift recovery of 10k rounds. Recovery is measured relative to the pre-drift level, so a run that is already poor before the drift recovers at once. Step 1 of entry 17 excludes such configurations.
33. **Learning-speed threshold: 0.65**, set after the smoke run (seed 100) and used for every algorithm.
    - Why: always playing the majority class already scores 0.49 (class 1 is 48.8% of the data), and several neural smoke runs sit exactly there, so the threshold must be well above it. 0.65 is 16 points above, and 7–11 points below the paper's final accuracies for LinUCB, CTS, NB2, and NB3 (72–76%), so noise around a run's final level does not create false crossings.
    - Effect: a run whose accuracy over the 10k rounds before a drift is below 0.65 is "not learned" (entry 37). The learning-speed metric this threshold was first set for is not reported.
34. **`NB3-clip+C1`** (entries 16 and 17, metrics averaged over seeds 997–999, with c = 3 from entry 32): η = 1, α = 1e-3. Mean pre-drift accuracy 0.772, mean post-drift oracle regret 67,776, and mean drift recovery 164k rounds (seeds 997, 998, 999: 227k, 137k, 129k).
    - η = 1 is the largest value in the grid. As entry 17 specifies, the selection is kept. α = 1e-3 is inside the grid.
    - Step 1 removes the three configurations more than 1 point below the best mean pre-drift accuracy (0.778, at η = 1, α = 1e-4): both α = 1e-2 configurations and η = 0.1, α = 1e-3 (0.724–0.756). In step 3, η = 1, α = 1e-4 is within 1% of the lowest regret (68,417) but recovers more slowly (185k rounds).
    - All six configurations recover on every tuning seed.

## G. Our method (C1)

35. **`NB3-clip+C1`.** Each arm's EXP3 is replaced by a Fixed-Share Hedge distribution over the M models, which starts uniform. Each round, every arm samples its scoring model from its own distribution, as in NB3. There is no γ_model mixing; α/M is the only floor (none when α = 0). When arm k̃ is played, the update for k̃ scores all M models with their predictions for k̃ made before this round's network update (entry 24). The networks are then updated with the clipped importance weight, with the c selected for `NB3-clip`, exactly as in `NB3-clip`.
    - C1 is full-information over committee members for the selected arm only. It is not full-information feedback across actions: unplayed arms still reveal nothing.
36. **`NB3-clip+C1-alpha0`.** C1 with α = 0 (plain Hedge) and the η selected for C1. It separates the selected-arm full-information weighting from the forgetting.

## H. Analysis conventions

Entries 37 and 38 were fixed before the go/no-go analysis; entry 39 after the go/no-go, before any `main` run of `NB3-clip` or `NB3-clip+C1`.

37. **Recovery outcomes.** At a drift, each run gets one of three outcomes:
    - not learned before drift: its accuracy over the 10k rounds before the drift is below 0.65, the learning-speed threshold of entry 33;
    - recovered: otherwise, if entry 29 gives a recovery time, measured against the run's own pre-drift level with the 2-point criterion;
    - not recovered: otherwise. The run is censored at 500k rounds and never assigned a recovery time.

    Per seed, two methods compare as follows. The faster recovery is better, and a recovered run beats one that is not recovered or not learned. Two runs without a recovery time tie, and a tie does not favor C1. Counts of the three outcomes are reported separately.
    - Why: a mean over runs that include "not recovered" is undefined, and a run that is already poor before the drift would otherwise "recover" at once (entry 32).
38. **Collapse flag.** A drift-setting run is flagged if its accuracy is below 0.5 over the 100k rounds before any drift (e.g. 400k–500k) or over its final 100k rounds; a stationary run is flagged if its accuracy over its final 100k rounds is below 0.5. The flag is a diagnostic only and does not enter the go/no-go. It is reported separately from saturation (entry 28) and from the not-learned outcome (entry 37).
39. **Final claims** (evaluation seeds 0–4).
    - Primary: the criteria of entry 20 (with the mean recovery condition restored after the main evaluation; see the Correction in entry 20), at the first drift (500k): post-drift oracle regret over 500k–750k (the mean paired difference favors C1 and at least 3 of the 5 seeds favor it), recovery at 500k with the rules of entry 37, and the stationary guard.
    - Secondary, reported in full: the second drift (oracle regret over 1M–1.25M, recovery at 1M) and total oracle regret over the whole run. If the second drift disagrees with the first, that is reported plainly as a limitation.
    - The `full` profile, if run, uses the same rule: the first drift is primary, the others secondary.
    - Why: the dev criteria were fixed on the first drift, so the confirmatory test uses exactly that. Requiring both drifts would add a criterion after the dev results were seen.
    - Outcome (main evaluation): the recovery criterion is a fail. All runs recovered, so the mean condition applies, and the mean favors `NB3-clip`. The overall pre-registered verdict is still a pass, via oracle regret. Without the restored mean condition, the recovery criterion would have passed.

## I. Ablations

Entries 40–42 were fixed after the main evaluation, before any ablation run, and entry 43 before any of its runs. Ablations are descriptive. They report paired differences (mean ± std, the number of seeds favoring each side, and the paired t-test) and recovery outcomes under the conventions of section H. They have no pass/fail and do not change the verdict of entry 39. Development-seed ablations run in the profile `ablation`, which reuses the seeds, length, and settings of `dev`; `dev` itself stays as the record of the go/no-go.

40. **`NB3-clip+EXP3-FS`.** `NB3-clip` with fixed share added to each arm's EXP3. After the played arm's EXP3 update (Eq. 3), that arm's normalized weights q become (1 − α)q + α/M. This is the same step as C1's (entry 35), applied, as in C1, only to the played arm. The feedback stays as in `NB3-clip`: only the model that the played arm sampled is credited. With α = 0 the cell is exactly `NB3-clip` with its own γ_model (tested bit for bit).
    - Why not EXP3.S: the EXP3.S update of Auer et al. (2002) adds eα/M of the total weight to every weight instead. C1's step was chosen so that the forgetting operator is identical in both rows of the 2×2 (entry 41). The cell is therefore EXP3 with fixed share, and is not called EXP3.S.
    - Tuning: on the drift tuning streams of seeds 997–999, with c = 3 from entry 32, γ_model ∈ {0.01, 0.03, 0.1, 0.3} (the grid of entry 15) × α ∈ {1e-4, 1e-3, 1e-2} (the grid of entry 16): 12 configurations, selected by the rule of entry 17. This replaces an earlier plan to tune α alone, on seed 999.
    - Runs: dev seeds 100–104 (profile `ablation`) and evaluation seeds 0–4 (`main`), both settings.
    - Selected (metrics averaged over seeds 997–999): γ_model = 0.1, α = 1e-3, both inside the grid. Mean pre-drift accuracy 0.717, mean post-drift oracle regret 85,897, and mean drift recovery 229k rounds (seeds 997, 998, 999: 264k, 233k, 191k). Step 1 keeps all 12 configurations (0.711–0.717). No other configuration is within 1% of the lowest regret; the next, γ_model = 0.03 with α = 1e-3, has 86,805 (+1.1%). All 12 configurations recover on every tuning seed. On the same streams, `NB3-clip` has 0.698 and 103,378 (entry 32) and `NB3-clip+C1` has 0.772 and 67,776 (entry 34).
41. **The 2×2 ablation**: committee weighting (EXP3 with bandit feedback, or C1's selected-arm full-information weighting) × forgetting (none, or fixed share). The cells are `NB3-clip`, `NB3-clip+EXP3-FS`, `NB3-clip+C1-alpha0`, and `NB3-clip+C1`. On dev and on main, each cell reports the metrics of entry 20: oracle regret over 500k–750k in the drift setting, recovery outcomes at 500k, and last-100k accuracy in the stationary setting. It also reports total oracle regret. Four paired contrasts:
    - forgetting under bandit feedback: `NB3-clip+EXP3-FS` − `NB3-clip`;
    - forgetting under full-information weighting: `NB3-clip+C1` − `NB3-clip+C1-alpha0`;
    - weighting without forgetting: `NB3-clip+C1-alpha0` − `NB3-clip`;
    - weighting with forgetting: `NB3-clip+C1` − `NB3-clip+EXP3-FS`.

    The first drift is primary; on main, the second drift is reported alongside, as in entry 39.
    - Note (post hoc, tuning seeds 997–999 only; not an evaluation result): each cell keeps its own tuned hyperparameters, so the contrast `NB3-clip+EXP3-FS` − `NB3-clip` also changes γ_model (0.1 against 0.3) and does not isolate forgetting. On the tuning streams, `NB3-clip+EXP3-FS` at γ_model = 0.3, α = 1e-3 has a mean pre-drift accuracy of 0.717 and post-drift oracle regret of 87,072, against 0.698 and 103,378 for `NB3-clip` (entry 32) and 0.717 and 85,897 for the selected cell (entry 40). No evaluation run uses this configuration.
42. **Other C1 ablations.**
    - η × α sensitivity: `NB3-clip+C1` at the five other configurations of its tuning grid (entry 16), with c = 3, named `NB3-clip+C1-eta<η>-alpha<α>`; dev seeds 100–104, both settings. The selected configuration is `NB3-clip+C1` itself. Each configuration is also compared with `NB3-clip`.
    - `NB3-raw+C1`: C1 on `NB3-raw`, that is, with raw importance weights and the selected η and α; dev seeds 100–104, both settings. It tests whether C1's gain depends on clipping. Contrasts: `NB3-raw+C1` − `NB3-raw` (C1 without clipping) and `NB3-clip+C1` − `NB3-raw+C1` (clipping under C1). Collapse flags (entry 38) and saturation (entry 28) are reported for it.
    - `NB3-clip+C1-alpha0` (entry 36) on evaluation seeds 0–4, both settings, which completes the 2×2 on main.
43. **Clipped single-model reference** (fixed before any of its runs). `NB1-clip-h<hidden>-lr<λ>` is NB1 (entry 18) with the importance weight clipped to min(1/P, c), with the c = 3 selected for `NB3-clip` (entry 32). It runs separately at each of the 15 committee configurations, with γ = 0.005, on dev seeds 100–104, both settings (profile `ablation`).
    - Reported: for each metric (last-100k accuracy in each setting, oracle regret over 500k–750k in the drift setting, and total oracle regret in the drift setting), the 15 configurations are ranked by their mean over seeds, and the best, median, and worst are reported, labeled "in hindsight". Each configuration's recovery outcomes at 500k (entry 37) and collapse flags (entry 38) are listed in a per-configuration table.
    - `NB3-clip+C1` is compared with the best configuration in hindsight for each metric, by the paired difference over seeds. The best is chosen on the same seeds it is evaluated on, which favors `NB1-clip`.
    - Why: it shows whether C1 does more than find the best single network.
    - Descriptive only, like entries 40–42.

## J. Robustness

Entries 44 and 45 were fixed after the results of entries 40–43, before any of their runs. They are descriptive in the sense of section I: no pass/fail, and they do not change the verdict of entry 39. Every hyperparameter stays as selected (sections F and I); nothing is retuned.

44. **Alternative drift scenarios** (profile `scenarios`): evaluation seeds 0–4, T = 1.5M, drift only. Methods: LinUCB, CTS, and the four cells of the 2×2 (entry 41).
    - Scenarios. The labels before the first drift are those of `main`. Each scenario keeps `main`'s contexts, because its random draws come from the data generator after the stream's.
      - `fast`: the cyclic shift of `main`'s drift setting (class c becomes (c + 1) mod 7 at each drift), every 250k rounds, so the drifts are at 250k, 500k, 750k, 1M, and 1.25M.
      - `gradual`: the same shift every 500k rounds, phased in over 100k rounds. In round d + u, for 0 ≤ u < 100k, a round's label is the shifted one with probability u/100k, independently per round. From d + 100k on, every label is shifted.
      - `permutation`: every 500k rounds, labels are remapped by a fresh, uniformly random permutation of the 7 classes, applied to the original label. Some classes may keep their label.
    - Metrics at each drift d with period D:
      - oracle regret over the min(250k, D) rounds from d (250k in all three scenarios; for `fast` that is the whole period);
      - the recovery outcomes of entry 37, against the accuracy over the 10k rounds before d. Recovery is measured from the end of the change: d for `fast` and `permutation`, d + 100k for `gradual`. It is censored at the next drift point, so the limits are 250k, 400k, and 500k rounds. Measured from d, a gradual-drift run would count as recovered after 10k rounds, before most of its labels have changed.
      - The run also reports last-100k accuracy, total oracle regret, and the collapse flag of entry 38.
    - Paired contrasts, A − B: `NB3-clip+C1` − `NB3-clip`, the four contrasts of entry 41, `NB3-clip+C1` − LinUCB, and `NB3-clip+C1` − CTS. As in entry 39, the first drift is primary and the later drifts are secondary.
    - Check: before its first drift, each scenario's run must match the run of `main`'s drift setting with the same method and seed exactly, because the labels, contexts, and algorithm generator are the same.
    - Check result: all 90 scenario runs match.
45. **More seeds** (profile `more_seeds`). Every method of `main`, on evaluation seeds 5–9, T = 1.5M, both settings, reported together with `main` as `main10` (seeds 0–9).
    - The primary claim of entry 39 stays on seeds 0–4. The criteria of entry 20 are defined for 5 seeds and are not applied to 10. `main10` reports the same quantities as `main`: methods, paired differences, recovery outcomes at each drift, the secondary results of entry 39, and the 2×2 of entry 41.
    - Disagreement: the seeds 0–9 result disagrees with seeds 0–4 if the mean paired difference `NB3-clip+C1` − `NB3-clip` has a different sign in either of two quantities: oracle regret over 500k–750k, or last-100k stationary accuracy. A disagreement is reported plainly as a limitation.
    - Why: with 5 seeds, the paired t-tests have 4 degrees of freedom.
    - Outcome: both signs agree. Oracle regret over 500k–750k: −37,132 on seeds 0–4, −37,478 on seeds 0–9. Last-100k stationary accuracy: +9.65 pp and +9.66 pp.
    - Not part of the check: every run recovered at the first drift on seeds 0–9 too. The mean paired recovery difference is −9,200 rounds (p = 0.72), favoring `NB3-clip+C1`; on seeds 0–4 it was +18,800, favoring `NB3-clip`. The verdict of entry 39, on seeds 0–4, is unchanged.

## K. Post hoc analyses

Entry 46 was added after the results of entries 39–45 had been seen, and uses only runs that already existed. It is descriptive in the sense of section I: no pass/fail, and it does not change the verdict of entry 39.

46. **Excess drift regret.** Per seed, the drift run's oracle regret over a window after a drift, minus the oracle regret of the same method and seed's stationary run over the same rounds.
    - Windows: 500k–750k and 1M–1.25M on `main` and `main10`, and 500k–750k on `dev`. For each scenario of entry 44, the first-drift window of that entry (250k–500k for `fast`, 500k–750k for `gradual` and `permutation`), against the stationary run in `main`.
    - Why: a more accurate method has lower oracle regret in any window, with or without a drift. `NB3-clip+C1` is more accurate than `NB3-clip` in the stationary setting too (entry 39), so its lower post-drift oracle regret mixes the cost of the drift with its higher accuracy overall. Subtracting the same seed's stationary regret separates the two.
    - Check: before the first drift, each drift run equals the stationary run of the same method and seed, because the contexts, the labels up to the drift, and the algorithm generator are the same; `compare_c1.py` prints the count. The two runs therefore differ only through the drift.
    - Reported: mean ± std over seeds for `NB3-clip` and `NB3-clip+C1`, with their paired difference (`c1_<profile>_excess`); the four cells and four contrasts of the 2×2 of entry 41 (`ablation_2x2_<profile>_excess`); and every method and contrast of each scenario (`scenario_<scenario>_methods` and `scenario_<scenario>_contrasts`).
