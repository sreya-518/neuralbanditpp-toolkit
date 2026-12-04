# Extension: Drift-Triggered Re-learning for NeuralBandit

This is the reference for the extension: the gap it addresses, the final (locked) method, how it was developed and
evaluated, and the final results. The reproduction it builds on is documented in [`baselines.md`](baselines.md).

- **Method frozen:** 2026-11-19, before any test-seed run.
- **Analysis script committed before the test results existed:** `scripts/final_report.py` (commit `5ebd8e3`).
- **Full final tables:** [`results/summary/final_report.md`](../results/summary/final_report.md), with seeds 0–9,
  fresh seeds 10–19 and all 20, means, percentage changes and paired p-values.

---

## 1. The gap

The paper reports that the committee models need 75,000–350,000 iterations to stabilize after each drift. Our
reproduction confirms this (NB2: censored median 213k steps) and finds that NB2 fails to recover after the 4th
drift in 8 of 10 seeds. A diagnosis with oracle interventions (`experiments/diag_oracle.yaml`,
`scripts/diagnose.py`) found the main cause:
- **The networks lose plasticity, and the stale output layer is the bottleneck.** Two symptoms: the share of
  saturated hidden units in the favored models rises from about 25% to 71% over 2.5M steps, and the output weights
  keep growing. Re-initializing only the output layer at the drift cut post-drift loss by 69%, more than
  re-initializing everything (the hidden features stay useful after relabeling). The add-on resets the output
  weights at each alarm but leaves hidden-unit saturation unchanged (`results/figures/saturation.pdf`), so
  hidden-layer plasticity is future work.
- **EXP3 lock-in is a secondary cause.**
- **Exploration is not a cause.**

## 2. Final method (the "add-on")

The add-on wraps any NeuralBandit model (NB1, NB2, NB3) and is off by default. With it off, the code reproduces the
original algorithms bit for bit.

1. **Drift detection on the prediction residual.**
   - The residual at each step is e_t = predicted reward for the played action − observed reward, i.e., "rewards
     stray from expected performance".
   - Two Page-Hinkley tests watch it, sharing one running mean:
     - a **fast** test for sudden change (δ = 0.2, λ = 10);
     - a **slow** test for gradual change (δ_s, λ_s below).
   - An alarm from either test restarts both and starts a 50,000-step cooldown. There's a 50,000-step warmup.
2. **On an alarm: re-learning mode.**
   - **Hard re-initialization of every network's output layer**, Uniform(−0.5, 0.5) as at the start. The hidden
     layer is kept.
   - **For the next 50,000 steps: experience replay ×4.** After each real update, 4 extra SGD updates use samples
     drawn from a buffer of the last 20,000 *post-alarm* observations. Pre-alarm data follows the old reward rules,
     so it is never replayed.

| Setting | NB1 | NB2 | NB3 |
|---|---|---|---|
| Fast test δ / λ | 0.2 / 10 | 0.2 / 10 | 0.2 / 10 |
| Slow test δ_s / λ_s | 0.01 / 50 | 0.01 / 50 | **0.02 / 200** |
| Output reset, replay ×4 (window 50k, buffer 20k) | yes | yes | yes |

**Why NB3's slow test differs:** the right sensitivity depends on how noisy the residual is. NB3's residual is
about 2× noisier than NB2's, because each action's prediction comes from a network drawn at random every step. The
standard deviation of 10k-window means is 0.0016 for NB1, 0.0045 for NB2 and 0.0086 for NB3. With NB2's slow
setting, NB3 raised 37 false alarms on validation data without drift. All settings come from one calibration recipe
(`scripts/calibrate_detector.py`). For NB2 it reproduces the locked setting exactly; for NB3 it gives 0.02 / 200.

Code: `run_neural_bandit(..., relearn_at="detector", ph_delta=0.2, ph_lambda=10, ph_delta_s=0.01, ph_lambda_s=50,
reinit="output", relearn_len=50000, replay_k=4, replay_size=20000)` in `src/nbandit/algos/neural.py`. The offline
copies of the detectors are in `src/nbandit/detectors.py`. Tests check that the kernel and the offline copies agree
exactly.

## 3. Protocol

- **Data, stream, metrics and baselines:** as in [`baselines.md`](baselines.md). T = 2.5M, and drifts every 500k
  steps (at 0.5M, 1.0M, 1.5M and 2.0M).
- **Seeds:**
  - **Validation seeds 100–104** were used for *all* design, tuning and selection decisions.
  - **Test seeds 0–9** (the reproduction seeds) plus **fresh seeds 10–19** were used only once, for the final
    evaluation. The plain models on seeds 0–9 are bit-identical to the frozen reproduction runs.
- **Drift streams** (`nbandit.env.StreamConfig`):
  | Stream | Description | Config |
  |---|---|---|
  | No drift | stationary | `drift_every: null` |
  | Abrupt | the paper's circular class swap | `drift_type: cycle` |
  | Gradual | the same swap phased in over 100k steps (the probability of the new rule rises linearly) | `transition: 100000` |
  | Partial | 3 of the 7 actions rotate meaning at each drift | `drift_type: partial, partial_k: 3` |
  | Recurring | alternates between two labelings (A → B → A → B) | `drift_type: recurring` |
- **Metrics** (fixed before any results):
  - **Post-drift loss:** reward lost in the first 100k steps after each drift, relative to the pre-drift level.
  - **Cost of drift:** regret on the drifting stream minus the same model's regret without drift, on the same seed.
  - **Recovery:** censored median steps until the trailing 10k accuracy is within 2 points of the pre-drift level.
  - **Final accuracy:** accuracy over the last 100k steps.
  - **Gap closed:** (add-on − plain) / (plain without drift − plain), on final accuracy.
  - **Detector alarms:** an alarm counts as a detection if it falls within 100k steps of a drift (+100k for
    gradual drift); any other alarm is a false alarm.
- **Primary result, fixed in advance:** NB2+addon vs NB2 on the abrupt stream, cost of drift, paired t-test over
  20 seeds.

## 4. Final results (test seeds 0–19)

**Primary result:** cost of drift **61,497 vs 196,275 (−69%), paired p < 0.001.** Seeds 0–9 give −67%; fresh
seeds 10–19 give −71%. The validation estimate was −65%.

**Cost of drift, add-on vs plain model** (all 20 seeds; every difference p < 0.001):
| Stream | NB1 | NB2 | NB3 |
|---|---|---|---|
| Abrupt (paper) | −89% | −69% | −77% |
| Gradual | −31% | −12% | −47% |
| Partial | −87% | −74% | −70% |
| Recurring | −90% | −65% | −98% |

**Abrupt stream** (plain → add-on):
| Model | Post-drift loss | Recovery (censored median) | Final accuracy | False alarms / missed (80 drifts) |
|---|---|---|---|---|
| NB1 | 18,522 → 3,679 | 220k → 71k | 64.1% → 75.9% | 0 / 0 |
| NB2 | 18,518 → 4,068 | 242k → 76k | 71.7% → 78.6% | 0 / 0 |
| NB3 | 24,290 → 3,545 | 231k → 41k | 68.2% → 69.9% | 7 / 0 |

For context, the paper's baselines on the abrupt stream reach a final accuracy of 57.5% (Banditron), 55.8% (LinUCB)
and 58.6% (CTS).

**No drift (the cost of false alarms):**
| Model | Alarms in 20 runs | Final accuracy, plain → add-on |
|---|---|---|
| NB1 | 0 | 78.5% → 78.5% (identical) |
| NB2 | 1 | 81.4% → 81.4% |
| NB3 | 1 | 73.2% → 73.1% |

Both alarms came from the slow test and each cost about 0.5% extra regret: roughly one false alarm per 50M steps.

**Ablations (NB2, all 20 seeds), cost of drift relative to the full add-on:**
| Variant | Abrupt | Gradual |
|---|---|---|
| Fast test only (no slow test) | +0% (identical; the fast test always fires first) | +14% (p < 0.001; equal to plain NB2) |
| Replay ×2 | +12% (p < 0.001) | −2% (n.s.) |
| No replay | +47% (p < 0.001) | −2% (n.s.) |
| Oracle timing (reset exactly at the true drift) | +1% (p = 0.47) | +7% (p < 0.001) |

Takeaways:
- **The slow test is what fixes gradual drift.**
- **Replay matters for abrupt drift but not for gradual drift.**
- **The detector matches perfect timing on abrupt drift, and beats it on gradual drift.** Resetting partway into the
  phase-in works better than resetting at its start.

## 5. Limitations

- **Gradual drift for NB2:** the gain is the smallest (−12%). Part of the cost is unavoidable while old and new
  rules are mixed, and the slow test can re-fire during a transition.
- **Small partial drifts:** 22–31 of 80 were missed, depending on the model. These are rotations affecting about
  10% of the data.
- **NB3:** its final-accuracy gain is small (+1.7 points on abrupt drift), and it has the most false alarms.
- **The gap-closed metric can exceed 100%.** NB3+addon on the recurring stream (105%) beats plain NB3 *without*
  drift, because the periodic resets also restore plasticity.
- **Thresholds depend on the base model's residual noise** (see §2). A self-normalizing detector is future work.
- **The NB1/NB2 slow setting was the near miss** of a strict offline screen. The full-method validation runs then
  showed zero false alarms (`results/summary/slow_detector_tuning.md`).
- **The offline calibration proxy (residuals of the plain model) breaks when the plain model collapses** (NB1 after
  its 2nd drift). NB1's settings were validated with full-method runs instead.
- **Scope:** one dataset, with drift simulated by relabeling (concept drift in the reward rules, not covariate
  shift).

## 6. How the method was chosen (validation seeds only)

| Step | What was tried | Outcome | Artifacts |
|---|---|---|---|
| 1. Diagnosis | oracle resets: output layer, all layers, EXP3, learning rate ×3, extra exploration | output-layer reset best | `diag_oracle.yaml`, `results/summary/diag_oracle.md` |
| 2. Detector | Page-Hinkley grid on residuals; hard vs soft reset; EXP3 reset | δ 0.2 / λ 10; hard output reset; EXP3 reset adds nothing | `tune_detector.py`, `val_nonstationary.yaml` |
| 2b. Faster re-learning | warm-restart output learning rate (×3, ×10), replay ×2, ×4 | replay wins (p < 0.002 vs none); warm restarts don't help | `val_nonstationary_scorecard.md` |
| 2c. Robustness | gradual, partial, recurring streams | gains hold, except gradual (the detector never fired) | `val_{gradual,partial,recurring}.yaml` |
| 2d. Gradual fix | second, slow Page-Hinkley test | gradual −10% on validation, no change elsewhere | `tune_slow_detector.py`, `slow_detector_tuning.md` |
| 2e–g. Transfer | add-on on NB1 and NB3; NB3 calibration | NB1 transfers unchanged; NB3 slow test recalibrated | `val_bugcheck_*.yaml`, `calibrate_detector.py`, `detector_calibration_{nb2,nb3}.md` |

### Commands for the development steps

These re-run the validation experiments above. They are not needed to reproduce the final results.

| Step | Command |
|---|---|
| Diagnosis (oracle interventions) | `python scripts/run_experiment.py experiments/diag_oracle.yaml`, then `python scripts/diagnose.py` |
| Fast detector tuning | `python scripts/tune_detector.py` |
| Re-learning variants and robustness streams | `python scripts/run_experiment.py experiments/val_{stationary,nonstationary,gradual,partial,recurring}.yaml`, then `python scripts/analyze.py <name>` and `python scripts/report_iteration.py <name> val_stationary` |
| Slow detector tuning | `python scripts/tune_slow_detector.py` (run from `scripts/`) |
| Transfer to NB1/NB3, and calibration | `python scripts/run_experiment.py experiments/val_bugcheck_{stationary,abrupt,gradual}.yaml`; `python scripts/calibrate_detector.py nb3` |
