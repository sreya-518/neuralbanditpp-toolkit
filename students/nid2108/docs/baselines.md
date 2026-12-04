# Baselines: Reproduction Results and Assumptions

This is the single reference for **what the extension will be compared against** and the assumptions behind it.
These numbers are frozen. Re-run them only if the experimental protocol changes, and record any change here
with a date.

- **Produced:** 2026-11-18, from commit `8d23bcd` plus the importance-weight removal (results are bit-identical;
  see §4).
- **Regenerate:**
  `python scripts/run_experiment.py experiments/{stationary,nonstationary}.yaml && python scripts/analyze.py stationary nonstationary`
- **Full tables:** `results/summary/{stationary,nonstationary}.{md,json}`.
- **2026-11-19, protocol extension for the final evaluation:** the extension's final test uses seeds 0–19 (the 10
  reproduction seeds plus 10 fresh ones) and adds gradual, partial and recurring drift streams. The protocol,
  metrics and hyperparameters on this page are unchanged. The plain models on seeds 0–9 in the final evaluation are
  bit-identical to the runs reported here. Results are in [`extension.md`](extension.md).
- **Figures:** `results/figures/`.

---

## 1. Experimental protocol (fixed)

| Item | Value | Source |
|---|---|---|
| Dataset | UCI Forest Cover Type, 581,012 rows, shuffled once (shuffle_seed 0), played in a loop | paper |
| Context | 94 binary features: 10 continuous × 5 equal-frequency bins, plus 4 wilderness + 40 soil one-hot | paper |
| Actions / reward | 7 classes; reward 1 if the chosen class is correct, else 0 | paper |
| Stream length T | 2,500,000 | **our choice**: not stated in the paper; matches the first author's later code |
| Seeds | 10 (0–9); each seed sets the random start position, network init, and exploration draws | paper: 10 runs from random positions |
| Non-stationary drift | circular class swap (1→2, …, 7→1) every 500,000 steps, so 4 drifts, at 0.5M, 1.0M, 1.5M and 2.0M | paper |
| Regret reference | constant 93% accuracy | paper; justified in §5 |
| Trivial baseline | always predict the majority class: **48.8%** | data |

## 2. Algorithms and hyperparameters (fixed)

| Algorithm | Hyperparameters | Source |
|---|---|---|
| NB1 | 1 hidden layer, C = 25, λ = 0.1, γ = 0.005 | γ from paper; C and λ **our choice** (not given) |
| NB2 | 15 models: C ∈ {1,5,25,50,100} × λ ∈ {0.01,0.1,1}; γ = 0.005, γ_model = 0.1; one EXP3 | paper |
| NB3 | same 15 models, γ, γ_model; one EXP3 per action (only the played action's EXP3 is updated) | paper (EXP3 update rule: our reading) |
| Banditron | γ = 0.05 | **our choice** (not given) |
| LinUCB | disjoint linear models, α = 0.5 | **our choice** (not given) |
| CTS | disjoint linear models, v = 0.25 | **our choice** (not given) |

- **Neural details:**
  - Sigmoid hidden and output units, quadratic loss, online SGD.
  - Uniform(−0.5, 0.5) init.
  - No bias terms.
  - **Plain SGD on the played arm's networks, without the 1/P factor of the paper's Eq. 1** (see §4).
- **The "our choice" hyperparameters were not tuned.** They already reproduce the paper's reported accuracies
  (§3), so, per our protocol rule (tune only toward the paper, never beyond it), they stay as they are.

## 3. Reproduction results

### 3.1 Stationary: accuracy on the last 100,000 predictions (mean ± 95% CI, 10 seeds)

| Algorithm | Ours | Paper | Final cumulative regret |
|---|---|---|---|
| NB1 | 78.5 ± 0.2 | not reported | 428,067 ± 4,149 |
| **NB2** | **81.4 ± 0.3** | **76** | **358,829 ± 3,672** |
| NB3 | 73.4 ± 0.7 | 73 | 575,300 ± 10,886 |
| Banditron | 58.6 ± 0.4 | 57 | 872,880 ± 4,044 |
| LinUCB | 72.0 ± 0.1 | 72 | 525,869 ± 988 |
| CTS | 72.0 ± 0.1 | 73 | 526,279 ± 523 |

- The paper's ranking reproduces: NB2 > NB3 ≈ CTS ≈ LinUCB > Banditron, with NB2 converging fastest.
- **NB2 is above the paper's 76%, and the reason is stream length.** NB2 keeps improving the longer it runs,
  while the linear baselines plateau within about 200k steps. NB2's 100k-step accuracy is 76.3% at 0.5M,
  78.8% at 1.0M, and 81.4% at 2.5M, so the paper's 76% matches our NB2 at about 0.5M steps.
- NB3 reaches the paper's 73% only at about 2.5M, so we can't infer a single paper T. NB2 has no
  hyperparameters of our choosing, so there's nothing to tune.

### 3.2 Non-stationary: overall (mean ± 95% CI)

| Algorithm | Acc. last 100k (%) | Final cumulative regret |
|---|---|---|
| NB1 | 65.6 ± 5.7 | 883,668 ± 84,347 |
| **NB2** | **71.5 ± 0.6** | **564,752 ± 26,558** |
| NB3 | 68.2 ± 0.9 | 765,164 ± 23,162 |
| Banditron | 57.3 ± 0.4 | 912,440 ± 2,774 |
| LinUCB | 59.9 ± 4.7 | 1,206,431 ± 40,016 |
| CTS | 56.7 ± 3.5 | 1,259,479 ± 34,463 |

### 3.3 Non-stationary: recovery after drift (**primary comparison for the extension**)

**Metric definitions (fixed before seeing any results; do not change them to favor the extension):**
- **Recovery time:** steps after a drift until the trailing 10,000-step accuracy, computed on post-drift data
  only, first gets back to at least (the accuracy over the 10,000 steps before the drift − 2 points). The minimum
  measurable value is 10,000. If it hasn't recovered before the next drift, it is "not recovered" (censored at
  500,000).
- **Post-drift loss:** reward lost in the first 100,000 steps after a drift, relative to the pre-drift accuracy
  level. Lower is better. This metric is uncensored.

Results over 4 drifts × 10 seeds = 40 drift events per algorithm:

| Algorithm | Recovered | **Censored median recovery (steps)** | Median (recovered only) | Range (recovered only) | **Post-drift loss, first 100k** |
|---|---|---|---|---|---|
| NB1 | 68% | 135,491 | 46,960 | 10,000–380,129 | 16,708 |
| **NB2** | 75% | **212,985** | 184,169 | 62,207–345,439 | **19,907** |
| **NB3** | 100% | **205,358** | 205,358 | 60,067–436,287 | **23,011** |
| Banditron | 100% | 49,700 | 49,700 | 16,152–160,860 | 4,971 |
| LinUCB | 52% | 473,580 | 315,028 | 92,636–495,827 | 48,876 |
| CTS | 48% | 500,000 | 359,166 | 178,289–489,150 | 50,899 |

Censored median recovery per drift (drifts at 0.5M / 1.0M / 1.5M / 2.0M):
- NB2: 187,807 / 191,128 / 190,582 / **>500,000**. In 8 of 10 seeds NB2 never recovered after the 4th drift:
  it is still about 4 points below its pre-drift accuracy after 500k steps.
- NB3: 302,193 / 179,860 / 181,566 / 213,290.

**Checking the paper's claims:**

| Paper claim | Our result | Verdict |
|---|---|---|
| NB2/NB3 need 75,000–350,000 iterations to stabilize after each drift | NB2: 62k–345k when it recovers (median about 185–190k for drifts 1–3); NB3: 60k–436k (median about 205k) | **Reproduced**, with one caveat: NB2 stops recovering fully by the 4th drift |
| Banditron re-converges near instantly | median about 50k steps; smallest post-drift loss (about 5k) | Reproduced in relative terms. Banditron is by far the fastest, but at a low (58%) accuracy |
| LinUCB/CTS can't deal with non-stationarity and are overtaken by Banditron after the first drift | no seed recovers within 500k after drift 1 (first-10k accuracy about 13%); Banditron's final regret is lower than both | **Reproduced** |
| NB2/NB3 achieve the best overall regret | NB2 is the best, then NB3 | **Reproduced** |
| NB3 is more robust to non-stationarity than NB2 | NB3 recovers 100% of drift events vs NB2's 75%, but NB2 has lower regret and accuracy losses | Partly reproduced |

**Recovery is two-phase** (`results/figures/nonstationary_accuracy.png`). NB2 climbs back to about 60% within
about 30k steps, then needs about 150k more steps to close the last 10–15 points. This slow tail is the main
target for the re-learning extension.

## 4. Deviation evidence: the paper's literal importance-weighted update (Eq. 1)

The literal update (gradient step divided by P_t(k̃); with γ = 0.005, explored arms get steps about 1,400× larger)
was run once, with the same protocol, to justify leaving it out. The code was then removed. Raw outputs are
archived, untracked, in `results/raw/_archive_paperIW/`.

| | Stationary acc. last 100k | Non-stationary acc. last 100k | Non-stationary final regret |
|---|---|---|---|
| NB2, literal Eq. 1 | 63.8 ± 1.3 | 55.4 ± 1.8 | 1,016,309 ± 17,059 |
| NB2, ours (no 1/P) | 81.4 ± 0.3 | 71.5 ± 0.6 | 564,752 ± 26,558 |
| NB3, literal Eq. 1 | 31.8 ± 12.3 (individual seeds 6%–47%) | 2.9 ± 1.7 | 1,894,036 ± 97,462 |
| NB3, ours (no 1/P) | 73.4 ± 0.7 | 68.2 ± 0.9 | 765,164 ± 23,162 |

- **Removing the 1/P factor doesn't change any other result.** It is the same as capping the weight at 1,
  because P ≤ 1, and re-running NB1/NB2 seed 0 with the simplified code gives bit-identical reward sequences to
  the stored runs.

## 5. Supporting checks
- **93% reference:** a random forest fit on all 94 binary features scores 93.37% on that same data (88.4% on an
  80/20 held-out split). That's consistent with the paper's "offline algorithm fitting the data with 93%".
- **Correctness:** every kernel matches a plain-NumPy reference implementation of the paper's equations step for
  step, and a finite-difference gradient check passes (`tests/test_algos.py`, 25 tests).
- **Runtime** for one 2.5M-step run on an Apple M5 Pro: NB1 about 5 s, NB2 about 95 s, NB3 about 105 s,
  LinUCB/CTS about 17 s, Banditron under 1 s.

## 6. Observations relevant to the extension (the gap)
1. **Slow recovery is reproduced.** NB2/NB3 take about 185–210k steps (median) to recover, about 4× slower than
   Banditron, and lose 4–5× more reward in the first 100k steps after a drift.
2. **Recovery gets worse over time for NB2.** It doesn't recover after the 4th drift in 8 of 10 seeds. Possible
   causes: the EXP3 weights becoming increasingly entrenched, or the networks losing plasticity. To diagnose.
3. **The committee concentrates early.** After only 150k steps, NB2's EXP3 puts 88% of its probability on a single
   model. EXP3 weights never forget, so right after a drift the committee keeps following the pre-drift winner.
4. **The slow phase is the tail.** The first ~60% of accuracy comes back quickly; the final 10–15 points take
   most of the recovery time.
