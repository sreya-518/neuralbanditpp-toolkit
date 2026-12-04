# Zewen Li (zl3790) — NeuralBandit under abrupt drift

**Course**  Deep Learning for Data Science

[Project paper](paper.pdf)

## 1. Summary

I reproduced NeuralBandit1, NeuralBandit2, NeuralBandit3, and disjoint LinUCB on a matched online Covertype task. For Track 5, I tested whether replay and EXP3 resets help the learner recover when the label-to-reward mapping changes. In the paper, combining LSTM-weighted replay with an EXP3 reset reduced errors over the first 5,000 post-drift decisions by 320 on NB2 and by 235 on NB3.

## 2. What I changed vs. NeuralBandit

- `src/neuralbandit/algorithms/` and `src/neuralbandit/selection/exp3.py` implement the baselines. NB2 uses a global EXP3 selector, and NB3 uses one selector per action.
- `src/neuralbandit/nonstationary/replay_buffer.py` and `policy.py` implement uniform full-history replay, uniform sliding-window replay, age-decayed replay, and alarm-weighted replay. Replay reuses the action probabilities logged at collection time. The window holds 2,000 rounds, with four samples drawn every 16 rounds. Age decay uses a 500-round half-life.
- `src/neuralbandit/nonstationary/drift_detector.py` implements the frozen LSTM detector. Its recurrent state summarizes the history of chosen actions, predicted rewards, observed rewards, and signed prediction residuals. An alarm can downweight pre-alarm samples to 0.2, reset EXP3 to uniform weights for the next round, or trigger both interventions.
- `configs/track5.py` defines the formal settings. `src/neuralbandit/nonstationary/variants.py` defines the NB2 and NB3 ablations and the known-change-point reset used as a diagnostic for NB2.

## 3. Why I expected it to help

After a shift, older feedback can reflect an outdated reward mapping. A window or age decay reduces its influence while allowing the reward networks to learn from replay. Resetting EXP3 can help the learner reconsider configurations when preferences accumulated before the shift become less useful. The LSTM tests whether the learner's recent feedback can identify a useful reset time.

## 4. Setup and how to run my code

Run from `students/zl3790/` in Bash or Git Bash. The archived results used the CPU and Python 3.15.2. The recorded dependencies were NumPy 2.5.4, PyTorch 2.15.0, and Matplotlib 3.11.2. Install the dependencies, then install the local package so the scripts can import `neuralbandit`.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Run the following command in a fresh submission copy. It downloads Covertype, runs the reproduction baselines, trains the detector with the paper's 6/3/3 trajectory split, runs Track 5 and the paired analysis, and builds tables and figures from the resulting logs. Bash stops if a step fails.

```bash
bash -e <<'REPRODUCE'
python -B scripts/prepare_data.py --download
python -B scripts/run_experiment.py --config stationary
python -B scripts/run_experiment.py --config abrupt_drift
python -B scripts/train_drift_detector.py \
  --output-dir results/track5/detector_12 --policies nb2 --rounds 1000000 \
  --train-streams 6 --validation-streams 3 --test-streams 3 --seed 511 --jobs 4 \
  --response-rounds 500 --alarm-match-window 600 --hidden-size 32 --epochs 10 \
  --sequence-chunk 250 --consecutive 8 --cooldown 500 --rearm-rounds 20 --rearm-margin 0.07
python -B scripts/run_track5.py both \
  --detector results/track5/detector_12/detector.pt --jobs 4 --analyze
python -B scripts/build_report_figures.py --output-dir results/paper
REPRODUCE
```

The results in Section 6 are the paper’s published values. This submission has not established an end-to-end match between those values and the outputs of this command. The command writes `table-1-reproduction.csv`, `table-2-ablation.csv`, `table-3-phase-deltas.csv`, and `figure-2-drift-curves.png` to `results/paper/`. Per-run and per-drift metrics are under `results/track5/final/analysis/`. To regenerate report assets from a complete local archive, run `python -B scripts/build_report_figures.py --output-dir results/paper`.

The formal online runs use seed **0**, paired record order, and **1,000,000 rounds per method and environment**. Detector calibration uses seed **511** and independent NB2 trajectories with one million rounds each.

The archive recorded about 6.2 hours for calibration trajectory generation, two minutes for detector fitting, and 5.5 hours summed across the eight baseline runs. The 21 Track 5 variant runs accounted for 42.5 hours summed across runs. Allow roughly one day on a comparable CPU with four detector and Track 5 workers. This wall-time estimate uses the recorded run durations and will vary with hardware and concurrency.

## 5. Data

UCI Covertype contains 581,012 records. Each context uses 94 binary inputs, with five quantile bins for each of ten numeric features and the original 44 binary features. The policy chooses one of seven cover types and observes a reward of 1 for a correct choice or 0 otherwise. Each policy observes feedback for its chosen action. The stationary environment uses the original labels throughout. The abrupt-drift environment starts a cyclic label shift at round 500,001. The data preparation step downloads the dataset from UCI under CC BY 4.0. [UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 6. Results

The values below are transcribed from Tables 1–3 of the [project paper](paper.pdf). Each formal run uses seed 0. The tail is the last 100,000 rounds. With one evaluation seed, a cross-seed standard deviation is unavailable.

**Table 1. Covertype baselines.** Full and tail accuracy are percentages. The last column gives stationary tail accuracy from the original NeuralBandit study as quoted in the project paper.

| Method | Stationary full (%) | Stationary tail (%) | Abrupt full (%) | Abrupt tail (%) | Original study tail (%) |
|---|---:|---:|---:|---:|---:|
| NB1 | 58.56 | 58.45 | 52.44 | 46.56 | — |
| NB2 | 68.39 | 73.84 | 65.53 | 70.22 | 76 |
| NB3 | 67.90 | 71.62 | 64.05 | 65.25 | 73 |
| LinUCB | 71.71 | 72.09 | 55.39 | 66.97 | 72 |

**Table 2. Replay and reset ablations.** R5 counts errors in rounds 500,001–505,000. ΔR5 is the difference from the same family’s baseline. Recovery is in thousands of rounds and ends after three consecutive 500-round blocks each reach at least 95% of that policy’s mean reward over the last 5,000 pre-drift rounds. The oracle was evaluated only under abrupt drift.

| Family | Intervention | Stationary full (%) | Stationary tail (%) | Abrupt full (%) | Abrupt tail (%) | R5 errors | ΔR5 | Recovery (thousand rounds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NB2 | None | 68.39 | 73.84 | 65.53 | 70.22 | 3,060 | 0 | 56.5 |
| NB2 | Full history | 68.74 | 73.99 | 65.83 | 70.47 | 3,005 | −55 | 56.5 |
| NB2 | Uniform window | 69.19 | 74.64 | 66.33 | 71.02 | 2,940 | −120 | 56.5 |
| NB2 | Age decay | 69.49 | 74.84 | 66.73 | 71.42 | 2,860 | −200 | 45.0 |
| NB2 | LSTM replay | 69.19 | 74.64 | 67.03 | 71.72 | 2,780 | −280 | 45.0 |
| NB2 | LSTM reset | 68.39 | 73.84 | 65.88 | 70.62 | 2,915 | −145 | 45.0 |
| NB2 | LSTM replay + reset | 69.19 | 74.64 | 67.18 | 71.87 | 2,740 | −320 | 45.0 |
| NB2 | Oracle reset | — | — | 65.98 | 70.70 | 2,725 | −335 | 45.0 |
| NB3 | None | 67.90 | 71.62 | 64.05 | 65.25 | 3,606 | 0 | 52.0 |
| NB3 | Uniform window | 68.60 | 72.32 | 64.65 | 65.90 | 3,496 | −110 | 31.0 |
| NB3 | LSTM replay | 68.60 | 72.32 | 65.05 | 66.30 | 3,406 | −200 | 31.0 |
| NB3 | LSTM reset | 67.90 | 71.62 | 64.30 | 65.55 | 3,481 | −125 | 31.0 |
| NB3 | LSTM replay + reset | 68.60 | 72.32 | 65.20 | 66.45 | 3,371 | −235 | 31.0 |

NB2 with LSTM replay and reset made 320 fewer early errors than base NB2 (3,060 to 2,740) and raised full-run abrupt accuracy from 65.53% to 67.18%. Age decay made 2,860 early errors and the known-time reset made 2,725. On NB3 the same combined policy reduced early errors from 3,606 to 3,371.

![500-round accuracy around the change for NB2 and NB3](figures/figure-2.png)

*Figure 2 from the project paper. Each point gives accuracy in a 500-round block. The shaded interval covers the first 5,000 post-drift decisions, and the legends give average accuracy over that interval. The left panel compares NB2 replay rules and the known-time reset. The right panel compares base NB3 with uniform-window replay.*

**Table 3. Additional correct decisions versus the same base policy.** The three intervals contain 500,000 decisions before drift, 5,000 immediately after it and 495,000 in the remainder of the run.

| Intervention | Before | Early | Later | Total |
|---|---:|---:|---:|---:|
| NB2 full history | +1,000 | +55 | +1,945 | +3,000 |
| NB2 uniform window | +2,666 | +120 | +5,214 | +8,000 |
| NB2 age decay | +4,000 | +200 | +7,800 | +12,000 |
| NB2 oracle reset | 0 | +335 | +4,165 | +4,500 |
| NB3 uniform window | +2,000 | +110 | +3,890 | +6,000 |

## 7. Limitations

The online comparison covers one seed, one dataset and one abrupt change. The 15-error gap between the combined NB2 policy and the oracle is a paired difference on that stream. Replay also adds model updates relative to the baseline. The reward tables do not identify which detector alarms helped. In the separate periodic calibration test, the sparse checkpoint missed all 198 changes. The periodic-trained checkpoint detected 83 of 198, with 126 unmatched alarms (event F1 = 0.408). Section 6 of the paper describes the per-round reward traces and exact detector checkpoints needed to verify the online runs.

## 8. References

- Allesiardo, Féraud, and Bouneffouf (2014). *A Neural Networks Committee for the Contextual Bandit Problem*. [Paper](https://arxiv.org/abs/1409.8191)
- Li, Chu, Langford, and Schapire (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. [Paper](https://arxiv.org/abs/1003.0146)
- Auer, Cesa-Bianchi, Freund, and Schapire (2002). *The Nonstochastic Multiarmed Bandit Problem*. [Paper](https://doi.org/10.1137/S0097539701398375)
- Hochreiter and Schmidhuber (1997). *Long Short-Term Memory*. [Paper](https://doi.org/10.1162/neco.1997.9.8.1735)
- Blackard (1998). *Covertype*. UCI Machine Learning Repository. [Dataset](https://doi.org/10.24432/C50K5N)
