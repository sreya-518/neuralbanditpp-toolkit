# Haoyang Li (hl4050): Neural Bandit++ extension

**Course:** Deep Learning for Data Science
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)
**Paper:** [`paper.pdf`](paper.pdf), *Score Every Member: Reproducing and Improving a Neural Networks Committee for Contextual Bandits*

## 1. Summary

I reproduce NeuralBandit's committee (NB2/NB3) on ten seeds. I then replace the way it picks a model with a **tracking committee (TC)**. TC scores every network every round, combines them with exponential weights and fixed share, uses squared-error and cross-entropy networks, and explores by inverse gap weighting. On Covertype, TC has 15% (stationary) and 18% (drift) less regret than the best as-printed committee. It also has lower regret than each of 47 prespecified comparators, including NeuralUCB and neural Thompson sampling, on every seed. A second extension, **SnapBack**, keeps frozen snapshots of past members. When earlier regimes return, it closes 73–79% of the regret gap between TC and an oracle memory.

## 2. What I changed vs. NeuralBandit

| | NeuralBandit2 (original) | Tracking committee (ours) |
|---|---|---|
| Members | 15 MLPs (h ∈ {1, 5, 25, 50, 100} × λ ∈ {0.01, 0.1, 1}), squared error | The same 15 configurations, each trained once with squared error and once with cross-entropy: 30 members |
| Model selection | EXP3 (γ = 0.1) over models; only the drawn model's weight is updated from bandit feedback | Full-information exponentially weighted average (η = 0.5) with fixed share (α = 10⁻³). Every member's prediction for the played arm is scored every round, and the committee's prediction is the weighted average |
| Exploration | Uniform, γ = 0.005 | Inverse gap weighting (γ = 10⁴) on the committee's predictions |
| Memory | None | SnapBack (second extension): up to 8 frozen member snapshots that vote while one of them leads and are copied back into the committee when their regime returns |

The reproduction also implements every printed reading of NeuralBandit's ambiguous network update. The paper prints it in forms that disagree with each other (Section 3 of the paper).

Where the code is:

| What | Where |
|---|---|
| Committee simulator: NB1, NB2, NB3, TC, the readings of the update rule, inverse gap weighting | `src/ncb/committee.py` |
| TC's settings | `src/ncb/experiments.py` (`ours`, `OURS_ETA`, `OURS_ALPHA`, `OURS_GAMMA`) |
| TC, the ladder of single changes from NB2 to TC, ablations F1–F9 | `src/ncb/stage1_experiments.py` |
| SnapBack and the oracle references | `src/ncb/snapback.py`, `src/ncb/snapback_second.py`, `src/ncb/stage2*.py` |
| LinUCB, LinTS, Banditron / NeuralUCB, NeuralTS / discounted baselines | `src/ncb/linear.py` / `src/ncb/neural_baselines.py` / `src/ncb/discounted.py` |
| Data and streams | `src/ncb/data.py`, `src/ncb/env.py`, `src/ncb/streams.py` |
| Letter and Pendigits | `src/ncb/followup_datasets.py` |
| One-command reproduction of the main table | `reproduce.py` |
| Experiment runner, seeding, checkpoints | `scripts/run_experiment.py`, `src/ncb/runner.py`, `src/ncb/checkpoints.py` |
| Slow, readable reference implementations that the tests check the fast simulator against | `src/ncb/reference.py`, `tests/` |
| Frozen settings, digitised points of the original Figure 1 | `configs/` |
| Preregistrations (SnapBack second attempt, extra datasets) and development-gate records | `docs/`, `logs/` |

## 3. Why I expected it to help

The reproduction points to three avoidable losses in NeuralBandit (Section 4 of the paper):

1. **EXP3 learns only from the drawn model,** although every member's prediction for the played arm can be scored against the observed reward. When every expert's loss is observed, exponentially weighted averaging has far smaller regret than a bandit algorithm over models (Littlestone & Warmuth 1994; Vovk 1990). Fixed share (Herbster & Warmuth 1998) competes with the best *sequence* of experts, which suits streams that drift.
2. **Exploration is uniform.** Inverse gap weighting (Abe & Long 1999; Foster & Rakhlin 2020) explores arms in proportion to how close they are to the best one, so it wastes fewer rounds on clearly bad arms.
3. **Squared-error networks stop re-learning after repeated drifts** (loss of plasticity; Dohare et al. 2024). Cross-entropy members keep larger gradients on confident mistakes, so they recover faster after a drift.

SnapBack targets streams whose regimes *recur*. A network that has re-learned a new regime has forgotten the old one, while a frozen snapshot has not.

## 4. Setup and how to run my code

- **Python version and dependencies:** Python 3.11 or newer; see `requirements.txt`. The paper's numbers come from Python 3.11.2 on Linux with the exact versions in `requirements-lock.txt`. Use those to replay the runs bit for bit; see Limitations for other platforms.
- **Install** (from this folder, `students/hl4050`):
  ```bash
  python -m venv .venv
  source .venv/bin/activate          # Windows: .venv\Scripts\activate
  pip install -r requirements.txt    # or requirements-lock.txt for the exact versions
  ```
- **Run** (one command that reproduces the main result, the Covertype table in Section 6):
  ```bash
  python reproduce.py
  ```
  This runs TC, the per-arm variant and nine comparators on both Covertype streams for seeds 10–19 at the full 2.5M-round horizon (220 runs). It then prints the table and writes `results/main_table.md`, `results/main_table.csv` and the regret curves `results/main_regret.png`. Each run uses exactly the configuration and seeds of the original experiment, and the printed table puts the paper's values next to the new ones. Finished runs are checkpointed, so an interrupted command resumes where it stopped.
  - Smoke test (about a minute; two seeds, a tenth of the horizon): `python reproduce.py --quick`
  - Choose the number of parallel runs: `python reproduce.py --workers 4` (default: CPU cores − 1, at most 11)
- **Tests:** `PYTHONPATH=src python -m pytest -q` (150 tests, under a minute). Four tests import the Linux/macOS-only `fcntl` module and fail on Windows; see Limitations.
- **Random seeds:** evaluation seeds 10–19 for every reported number. Development checks, tuning and design choices used seeds 0–2 only. For seed *s*, the stream's starting row uses `10000 + s`, network initialisation `20000 + s`, and exploration and model draws `30000 + s` (`src/ncb/runner.py`).
- **Approximate run time:** `reproduce.py` takes about 6 CPU-hours: roughly 25–30 minutes with 15 workers, or 1 hour with 7. The complete study (all ablations, the reproduction of every printed reading and SnapBack) took about 7 hours with 11 workers on a 12-core machine, plus the extra datasets and the SnapBack confirmation.

### Running the rest of the study

`reproduce.py` covers the main table. Every other experiment in the paper has a name, and each runs all of its methods and seeds:

```bash
export PYTHONPATH="$PWD/src"
python scripts/run_experiment.py --list                            # all experiment names
python scripts/run_experiment.py stage1_core --quick --workers 4   # smoke test
python scripts/run_experiment.py stage1_core --workers 11          # full run
```

| Part | Experiments, in order | Report script |
|---|---|---|
| Reproduction of Figure 1 | `repro_check` (seeds 0–2), `repro_final` | `scripts/report_reproduction.py` |
| Tracking committee, ladder, ablations | `stage1_core`, `stage1_singles_c0`, `stage1_singles_c1`, `stage1_f7_f9`, `stage1_g_tune`, then `scripts/freeze_stage1_scales.py`, then `stage1_g` | `scripts/report_stage1.py` |
| SnapBack, first attempt (failed its development gate) | chosen step by step by `scripts/stage2_control.py` | `scripts/report_stage2.py` |
| Letter and Pendigits | `followup_letter_check`, `followup_pendigits_check`, `followup_letter`, `followup_pendigits` | `scripts/report_datasets.py` |
| SnapBack, second attempt | `stage2_second_diagnose` (then `scripts/diagnose_second.py`), gates `stage2_second_gate_1` to `_3` (evaluated by `scripts/stage2_second_control.py`), `stage2_second_confirm` | `scripts/report_stage2_second.py` |

`stage1_g` and `stage2_second_confirm` read their frozen settings from `configs/`, so the held-out runs can be repeated without redoing the development steps. `stage2_second_confirm` refuses to run unless the frozen configuration and preregistration match the committed files. That check guards against tuning on held-out seeds. `scripts/reproduce_all.sh all` chains the first three parts. It was written for the standalone repository: its SnapBack controller makes git commits, and it writes a `deliverables/` folder next to this one.

## 5. Data

- **Covertype** (UCI; Blackard & Dean 1999), the dataset of the original paper: `data/covtype.data.gz`, SHA-256 `614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771`. It has 581,012 rows and 7 classes. As in the original paper, each of the ten continuous variables becomes five equal-frequency binary indicators. With the 44 binary wilderness and soil indicators, this gives 94 binary inputs. On first use the file is decoded into a local cache, `data/covtype_raw.npz`, which git ignores.
- **Letter** (OpenML ID 6) and **Pendigits** (OpenML ID 32): cached in `data/*.npz`, with sources recorded in `logs/followup/openml_sources.json`.
- **Bandit problem:** the context is a row's feature vector, the arms are the classes, and the reward is 1 if the played arm is the row's rewarded arm and 0 otherwise. The stream visits the shuffled rows in a loop from a random start.
  - **C0** is stationary.
  - **C1** rotates the rewarded arm every 500,000 rounds: class *y* is rewarded on arm (*y* + ⌊*t*/500k⌋) mod 7, the paper's circular swap.
  - **C2–C4** (SnapBack) make earlier regimes recur.
- **Regret:** on Covertype, 0.93 × rounds − cumulative reward, as in the original paper. On Letter and Pendigits, regret is measured against a perfect classifier.
- **Licences:** the datasets remain under the terms of their sources (UCI and OpenML).

## 6. Results

**Main result: Covertype, 2.5M rounds.** Final cumulative regret in thousands (lower is better), mean ± standard deviation over seeds 10–19. `python reproduce.py` regenerates this table.

| Method | C0 (stationary) | C1 (labels rotate every 500k) |
|---|---:|---:|
| **TC (ours)** | **309.5 ± 2.1** | **431.0 ± 1.9** |
| TC with per-arm weights (post hoc) | 302.3 ± 1.8 | 420.9 ± 2.4 |
| NeuralBandit2 as printed (drawn model) | 362.0 ± 5.5 | 560.3 ± 30.6 |
| NeuralBandit3 as printed | 371.1 ± 3.1 | 526.7 ± 10.6 |
| NeuralBandit2 (T1), figure-matching | 450.8 ± 40.0 | 686.0 ± 95.1 |
| NeuralBandit3, committee-wide probability | 561.3 ± 20.6 | 697.1 ± 22.4 |
| NeuralUCB | 328.8 ± 7.8 | 785.9 ± 77.8 |
| Neural Thompson sampling | 330.7 ± 5.4 | 687.2 ± 144.1 |
| LinUCB | 527.9 ± 2.8 | 1267.8 ± 69.9 |
| LinTS | 527.6 ± 1.2 | 1299.1 ± 56.0 |
| Banditron | 891.2 ± 10.2 | 1001.8 ± 12.1 |

Accuracy over the last 100k rounds is 83.5 ± 0.2% (C0) and 78.2 ± 0.4% (C1) for TC, against 81.1 ± 0.4% and 71.6 ± 0.9% for NB2 as printed. TC has lower final regret than all 47 prespecified comparators on every seed of both streams, and all 94 paired 95% intervals exclude zero. The per-arm variant was found after the comparisons were fixed, so it is reported separately.

![Cumulative regret on Covertype](figures/tc_regret.png)

*Mean cumulative regret over seeds 10–19 (shaded: 95% intervals). TC's curve is the lowest throughout on the stationary stream. After each class rotation in C1, its regret grows less than the other methods', and the gap widens with every drift.*

**Letter and Pendigits, 1M rounds, settings frozen from Covertype.** Final regret in thousands, mean ± std over seeds 10–19:

| Dataset, stream | TC | Best of the nine comparators |
|---|---:|---:|
| Letter, stationary | **84.0 ± 1.7** | 158.5 ± 8.9 (NB2 as printed) |
| Letter, rotation | **235.2 ± 4.0** | 696.6 ± 12.6 (NB3 committee-wide) |
| Pendigits, stationary | **6.7 ± 0.1** | 39.9 ± 2.4 (NB3 as printed) |
| Pendigits, rotation | **24.2 ± 1.4** | 321.3 ± 38.7 (NB3 as printed) |

TC beats every comparator on every seed (36 of 36 comparisons).

**SnapBack, recurring regimes, 2M rounds.** When earlier regimes return, SnapBack closes 73.0% (C2) and 79.4% (C3) of the regret gap between TC and an oracle memory. On streams where nothing returns, it matches TC: 0.996 × and 0.998 × TC's regret on C0 and C1. SnapBack was chosen in a disclosed second attempt after the first design failed its development gate. The preregistered hypotheses for that attempt and for the two extra datasets are in `docs/`.

**Reproduction.** The paper prints NeuralBandit's network update in incompatible forms, and each reading was run on ten seeds:

- **Algorithm 1's importance-weighted rule:** the committees collapse to 63–64% accuracy.
- **Equation (1):** both committees beat LinUCB on every seed and agree with six of the paper's seven qualitative comparisons. They end with 21–31% less regret than the published curves.
- **Readings the paper does not state:** only these come within 10% of the published curves.

Details are in Section 3 of the paper.

## 7. Limitations

- **Only one kind of drift.** All drift in the streams permutes the rewarded arms of classification data: inputs are stationary, changes are abrupt, and exactly one arm is correct per context. Gradual drift, drift in the inputs and real logged data (e.g. Web recommendation logs) are untested.
- **SnapBack rests on one dataset** (Covertype) and on regimes that recur exactly (C2, C3) or with growing changes (C4). It was selected among 14 configurations over two attempts; its evidence is one confirmation on ten held-out seeds, and it has no regret guarantee.
- **Neural baselines are not drift-aware.** NeuralUCB and neural Thompson sampling use the diagonal approximation and one exploration scale chosen on Covertype, with no mechanism for drift, which likely explains their collapse under rotation. Drift-aware neural methods (e.g. NeuralPES) were not compared.
- **Cost.** TC takes about twice NB2's time per round, and SnapBack 1.7 times TC's.
- **Multiple comparisons.** Intervals are not adjusted for the number of comparisons. Small differences, such as SnapBack against TC on C0 and C1, should be read as ties.
- **Platform.** The paper's runs used a Linux cloud VM (Debian 12, Python 3.11.2, the versions in `requirements-lock.txt`).
  - **Windows check:** I partly reran `python reproduce.py` on Windows (Python 3.13, same numpy and numba), with 137 of its 220 runs finished. LinUCB, LinTS and Banditron matched the paper exactly. The neural methods' means differed by 0.05–0.3% for TC, the per-arm variant and the as-printed committees, and by about 2–2.5% for NB2 (T1) and NB3 committee-wide. All of these gaps are well inside seed-to-seed variation.
  - **Cause:** the network math (e.g. `exp` in the sigmoids) rounds very slightly differently on Windows and Linux, so a neural run can drift apart. For example, the stationary NB2 (T1) run on seed 10 ends 16 rewards from the archived run out of 1.86 million.
  - **Conclusions unchanged:** TC still had lower regret than every comparator on every completed seed.
  - **Exact replay:** use Linux with `requirements-lock.txt`.
  - **Linux-only scripts:** the overnight queue and SnapBack controller scripts, and the four tests that import them, need the POSIX-only `fcntl` module, so the full pipeline runs only on Linux or macOS. `reproduce.py` and the other 146 tests also run on Windows.

## 8. References

- Allesiardo, Féraud & Bouneffouf. A neural networks committee for the contextual bandit problem. ICONIP 2014.
- Auer, Cesa-Bianchi, Freund & Schapire. The nonstochastic multiarmed bandit problem. SIAM J. Computing, 2002 (EXP3).
- Littlestone & Warmuth. The weighted majority algorithm. Information and Computation, 1994. Vovk. Aggregating strategies. COLT 1990.
- Herbster & Warmuth. Tracking the best expert. Machine Learning, 1998 (fixed share).
- Abe & Long. Associative reinforcement learning using linear probabilistic concepts. ICML 1999. Foster & Rakhlin. Beyond UCB: optimal and efficient contextual bandits with regression oracles. ICML 2020 (inverse gap weighting).
- Li, Chu, Langford & Schapire. A contextual-bandit approach to personalized news article recommendation. WWW 2010 (LinUCB). Agrawal & Goyal. Thompson sampling for contextual bandits with linear payoffs. ICML 2013.
- Kakade, Shalev-Shwartz & Tewari. Efficient bandit algorithms for online multiclass prediction. ICML 2008 (Banditron).
- Zhou, Li & Gu. Neural contextual bandits with UCB-based exploration. ICML 2020. Zhang, Zhou, Li & Gu. Neural Thompson sampling. ICLR 2021.
- Dohare et al. Loss of plasticity in deep continual learning. Nature, 2024.
- Blackard & Dean. Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. Computers and Electronics in Agriculture, 1999. Covertype data: UCI Machine Learning Repository. Letter and Pendigits: OpenML.

The full bibliography is in `paper.pdf`. The standalone version of this code is at https://github.com/vicli20040310/neural-committee-bandits (MIT License, see `LICENSE`).
