# NeuralBandit Reproduction + Budget-Aware LLM Routing

## Overview

Deep Learning final project. We reproduce NeuralBandit (Allesiardo, Féraud & Bouneffouf, *A Neural Networks Committee for the Contextual Bandit Problem*, ICONIP 2014, [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)) on Forest Cover Type, then extend it into a budget-aware router that sends each prompt to one of three LLMs (Mistral-7B, GPT-3.5, GPT-4) while keeping the mean cost per prompt near a budget, evaluated by replaying RouterBench. The paper is [`paper/main.pdf`](paper/main.pdf) (sources in [`paper/`](paper/)). Everything runs on a CPU; no LLM is called.

## What we changed and why

The IDs in the tables (N12, X14, ...) are the ones used in the test names (`tests/test_fidelity.py`, `test_X<n>_...` in the extension tests) and in the summary files under [`paper/results/`](paper/results/).

### Reproduction: interpretations of the paper

We made no knowing deviations from what the paper states. Where the paper is silent or ambiguous we chose as follows.

| ID | Paper | Our choice | Reason |
|---|---|---|---|
| N12 | Eq. (1) and Theorem 1 update on 1[k̂_t = k] (predicted arm); the Algorithm 1 box writes 1[k_t = k] (played arm) | Follow Eq. (1): a network is updated only on rounds where the played arm is k̂_t, with weight 1/P_t(k̂_t) | Read as the played arm, exploration rounds carry weight K/γ = 1400 and saturated the networks (seed 0: NB2 60.9%, NB3 45.1%); the equation and the proof agree, so we treat the box as the typo |
| B2-3 | Which P_t(k) each NB2/NB3 model uses in its importance weight is not stated | The probability with which the arm was actually played (from the acting model) | That is the probability the observed reward was sampled with |
| B3-6 | NB3: "update each EXP3" is ambiguous | Only the played arm's EXP3 receives the reward | No reward is observed for the other arms |
| N5 | Output unit activation is implicit | Sigmoid on the output as well | The network predicts a reward probability in [0, 1] |
| N8 | Tie-break in argmax not stated | Lowest index | Deterministic; minor |
| D11 | Equal-frequency binning with heavily tied variables | Rank-based split, so every variable gets exactly 5 non-empty bins of equal size ±1 | Value-based quantiles cannot give 5 bins for tied variables, and the paper needs 94 features |
| BL3 | No settings given for the baselines | Banditron uses the paper's γ = 0.005, untuned; LinUCB α = 0.05 and CTS v = 0.05 tuned on 100k-step runs with held-out seeds 1000–1002 (`experiments/tune_baselines.py`) | Gives the baselines a fair setting without touching the reported seeds; α landed at the lower edge of its grid |
| BL4 | LinUCB / CTS model form | Disjoint per-arm linear models on the 94 binary features, no extra bias term | Standard form of Li et al. (2010) and Agrawal & Goyal (2013) |
| BL5 | CTS sampling | Each arm's score sampled from N(xᵀμ̂_k, v²·xᵀB_k⁻¹x) | Same action distribution as sampling the full parameter vector, at O(d²) per arm |
| P3 | Regret "against an offline classifier with 93% accuracy" | Expected-reward regret 0.93·t − Σ rewards | The paper defines the classifier only by its accuracy; 0.93 per step is its expected reward |
| P6 | Re-stabilization after drift (claim f) is not defined | First step after a drift where the 50k-step mean reward on the seed-mean curve is back within 0.02 of its pre-drift level; the last drift (2.0M) is censored | Gives the paper's "within 0.7 P" claim a testable meaning |
| P5 | No confidence intervals | We add mean ± 95% CI over seeds | An addition, not a change |

Two results we report without resolving: claim (e) (NB3 below NB2 under drift) fails in our runs, and our Random regret (1.771M) differs from the paper's figure (about 2.0M), although it matches the paper's stated definition. We tuned nothing to change either.

### Extension: budget-aware routing

The NeuralBandit networks in `src/algorithms/original/` are reused unchanged; everything new is in `src/algorithms/extension/`.

| ID | What we added or chose | Reason |
|---|---|---|
| X13 | **Cost-aware score** s_k = p̂_k − λ·ĉ_k: the networks still predict correctness; cost enters only through the score | λ can change at any time without making the networks' predictions stale |
| X5 | Cost estimate ĉ_k: running mean of each arm's observed cost divided by the largest running mean; an arm not yet played has ĉ = 0 | Unseen arms are not penalized before they are tried |
| X6 | **Budget controller** (dual ascent) λ ← clip(λ + η(c̄ − B), 0, λ_max), λ_0 = 0, λ_max = 2, c̄ the running mean spend; the controller is fed cost divided by the dataset's mean GPT-4 cost (the unit B is set in) | With the router's own normalization the budget was held in its units but missed in real cost (78.6–105.5% of B) |
| X14 | **Scalarized EXP3 reward** (y − λ·min(c̃, 1) + λ_max)/(1 + λ_max) for choosing committee members | Must lie in [0, 1]; correctness alone favors members that pick expensive arms; the clip stops one very expensive GPT-4 call (up to about 15× the mean) from wiping out a member's weight. The controller always gets the unclipped cost (in the ablation it made no measurable difference) |
| X15 | Networks are updated as in N12, with k̂ the argmax of the cost-aware score | Keeps the reproduction's update rule |
| X16 | **Cost-aware LinUCB and linear Thompson sampling** (CA-LinUCB, CA-LinTS) with the same features, cost estimate and controller | Strong baselines; their scores are not probabilities, but the controller sets λ per method and never reached λ_max |
| X8 | Routing context: MiniLM embedding (pinned revision) → PCA 32 dims → 5 equal-frequency bins each, plus a one-hot of the 11 task categories (171 binary features, 33 active) | The unchanged networks take binary inputs, so we use the paper's own encoding |
| X9 | **RouterBench replay**: one pass over all 36,059 prompts per run, i.i.d. order per seed, same order for every method within a seed | Paired comparisons; no LLM calls |
| X2, X4, X4b, X3 | Score ≥ 0.5 counts as correct; category = benchmark family (all MMLU subjects → `mmlu`); non-English prompts dropped (ASCII share < 0.95); categories with < 50 prompts dropped | RouterBench scores are partly graded; MMLU has 57 tiny subjects |
| X11 | Arms: Mistral-7B-chat, GPT-3.5-turbo-1106, GPT-4-1106-preview, chosen from the 15 of 165 trios with separated costs, accuracy rising with cost and no model best everywhere | In the top-ranked trio (69.3% vs 67.2%) the expensive model is barely more accurate than the middle one, leaving a controller little reason to use it |
| X1 | RouterBench pickle pinned by revision and SHA-256, loaded through an exact allowlist of pickle globals | The file is an untrusted pickle |
| X10 | Topic-shift stream: categories split greedily into two groups of similar size; the first half is 80% group A, the second half the rest | The plan names a topic shift but not the groups |
| X17 | η, LinUCB α and TS v tuned on held-out seeds 1000–1002 at q = 0.5: the most accurate setting spending 100 ± 5% of B (η = 0.01, α = 0.05, v = 0.05) | Compare at matched spend; NeuralBandit γ and γ_model keep the paper's values, untuned, so the linear baselines may be under-tuned, if anything |
| X18 | Fixed-λ ablation λ ∈ {0.25, 0.5, 1}; the fair controller-off row uses λ = 0.25 with λ_max = 2 | With λ_max = λ the EXP3 reward moves about 2.4× faster, which confounds the on/off comparison |
| X19 | Main metric: **gain over a cost-matched mix** (accuracy minus the always-GPT-3.5/GPT-4 mix that spends the same). Scalarized regret vs the Oracle (λ_eval = 1) is reported but not used for ranking | Regret with λ_eval = 1 rewards spending less (always-GPT-3.5 has the lowest) |
| X21 | Single-NB1 ablation: 25 hidden units, learning rate 0.1 | Middle of the NB2 grid, not tuned on the study data |
| X22 | Controller on/off is compared at the closest spend; only spend gaps within ±5% count as equal-spend comparisons | Fixed-λ runs spend very different amounts |

## How to run

**Prerequisites:** Python 3.11 and `make`. Developed and tested on macOS (Apple Silicon); see the Linux notes below. CPU only. No GPU, no API keys.

```bash
git clone https://github.com/y3pat/deep-learning.git
cd deep-learning
make all
```

`make all` runs the targets below in this order. Runtimes are summed from the `runtime_s` field each run saves in its `.json` (it excludes process start-up and data loading); the wall times are from our machine (10-core Apple Silicon, 9 workers).

| Target | What it does | Runtime |
|---|---|---|
| `make setup` | Creates `.venv` and installs the pinned `requirements.txt` and the `src` package (editable) | minutes |
| `make data` | Downloads Forest Cover Type (~11 MB download) into `data/raw/`, caches the 94-feature encoding in `data/processed/` | minutes |
| `make data-routerbench` | Downloads RouterBench 0-shot (~100 MB, pinned revision + SHA-256 checked), loads the pickle through an allowlist, caches clean arrays in `data/processed/` | minutes |
| `make test` | Runs `pytest` (199 tests) | ~20 s |
| `make reproduce` | 120 runs (2 streams × 6 algorithms × 10 seeds, T = 2.25M), then `results/reproduction_report.md` | ≈ 3.2 CPU-hours; ≈ 20 min wall with 9 workers |
| `make extension` | 420 routing runs (13 methods, q ∈ {0.25, 0.5, 0.75}, 20 seeds), then `results/routing/summary.md` | ≈ 0.35 CPU-hours; ≈ 2–3 min wall with 9 workers |
| `make extension-ablations` | 560 runs (7 ablation variants at q = 0.5, every main method on the topic-shift stream), then `results/routing_ablations/summary.md`; needs `make extension` first | ≈ 0.46 CPU-hours; ≈ 3 min wall with 9 workers |
| `make figures` | Figures 1–4 into `figures/`, the four paper tables into `paper/tables/`, the summary snapshot into `paper/results/` | seconds |

Wall time scales with the number of cores: the launchers use CPUs − 1 workers, so on a 4-core machine `make reproduce` takes roughly an hour. The first `make extension` (or the routing tests) also embeds the 36,059 prompts with MiniLM once and caches them in `data/processed/`.

**Quick check:** `SMOKE=1 make all` runs the same pipeline with the experiments at tiny scale (Cover Type T = 20k, 2 seeds; routing T = 2000, 2 seeds) into `results/smoke*/`, never touching `figures/` or `paper/`. Apart from the downloads and the install it finishes in minutes. `SMOKE=1` also works for each target on its own.

**Resuming.** `reproduce`, `extension` and `extension-ablations` skip runs already on disk, so they resume after an interruption. They also skip finished runs if the code changed; check the Provenance section of each summary, or delete `results/<env>/` to rerun from scratch. `make setup` reruns `venv` and `pip install` even when `.venv` exists (fast when everything is installed, but `pip install --upgrade pip` contacts PyPI); `make all` always includes it.

To watch a long run: `mkdir -p results/logs && nohup make reproduce > results/logs/reproduce.log 2>&1 &`, then `tail -f results/logs/reproduce.log` (one line per finished run).

### Single runs and tuning

```bash
.venv/bin/python experiments/run.py --env covertype --algo nb2 --seed 0 --T 100000
.venv/bin/python experiments/run_routing.py --method ca_nb2 --algo ca_nb2 --seed 0 --budget 0.5 --param controller=budget --param eta=0.01
```

Each run saves `results/.../seed_<n>.npz` and `.json` (config, seed, git commit, runtime). The tuned settings are already in `experiments/configs/`; to redo the tuning, run `experiments/tune_baselines.py` (LinUCB α, CTS v) and `experiments/tune_extension.py` (η, α, v). Both use held-out seeds 1000–1002 only and are not part of `make all`.

### Paper

- `make paper-check`: static checks of `paper/main.tex` (citations, labels, inputs, figures, empty sections); needs no LaTeX.
- `make overleaf`: runs `make figures` and the checks, then writes `paper_overleaf.zip` to upload to Overleaf (pdfLaTeX); save the compiled PDF as `paper/main.pdf`. Steps in [`paper/README.md`](paper/README.md).
- `make paper`: builds `paper/main.pdf` locally; needs a TeX install with `acmart` and `latexmk`.

### Platform notes

- **Tests without the downloads:** `.venv/bin/pytest -m "not routerbench"` (add `and not data` to skip the Cover Type tests too). The `routerbench` and `data` markers need the downloads above.
- **Linux, CPU only:** the default `torch==2.15.0` Linux wheel pulls CUDA libraries. For a smaller install, create the venv first (`python3.11 -m venv .venv`), run `.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`, then `make setup` (the pinned torch is already satisfied, so it is kept).
- If `python3.11` isn't on your `PATH`: `make setup PYTHON=/path/to/python3.11` (or `make all PYTHON=...`).
- **macOS with the python.org installer:** if `make data` fails with `CERTIFICATE_VERIFY_FAILED`, run `/Applications/Python 3.11/Install Certificates.command` once.

## Results

All numbers below are copied from the generated tables in [`paper/tables/`](paper/tables/) and the summary snapshots in [`paper/results/`](paper/results/) (mean ± 95% CI over seeds). `make figures` regenerates them from `results/`.

### Reproduction (Forest Cover Type, 10 seeds)

![Figure 1: cumulative regret, stationary and drifting](figures/fig1_reproduction.png)

Stationary stream; accuracy on the last 100k steps. The paper states no tolerance, so we report each gap rather than a verdict.

| Algorithm | Accuracy, ours (%) | Paper (%) | Gap (pts) | Regret at T, ours (×10⁶) | Paper (×10⁶, read off its Fig. 1) |
|---|---|---|---|---|---|
| Random | 14.3 ± 0.1 | — | — | 1.771 ± 0.001 | 2.00 |
| Banditron | 59.5 ± 0.8 | 57 | +2.5 | 0.799 ± 0.008 | 0.95 |
| LinUCB | 71.9 ± 0.1 | 72 | −0.1 | 0.475 ± 0.001 | 0.45–0.55 |
| CTS | 72.0 ± 0.1 | 73 | −1.0 | 0.475 ± 0.001 | 0.45–0.55 |
| NB2 | 81.1 ± 0.2 | 76 | +5.1 | 0.329 ± 0.004 | 0.45–0.55 |
| NB3 | 72.0 ± 0.7 | 73 | −1.0 | 0.533 ± 0.007 | 0.45–0.55 |

Five of the paper's six qualitative claims hold. Claim (e), that NB3 ends with lower regret than NB2 under drift, does not: on the drifting stream NB2 ends at 0.525 ± 0.021M and NB3 at 0.689 ± 0.023M. NB2 and NB3 re-stabilize within 0.7 P after each of the three drifts we can evaluate (NB2 231,400–327,635 steps, NB3 150,518–334,911). Full report: [`paper/results/reproduction_report.md`](paper/results/reproduction_report.md).

### Budget-aware routing (RouterBench replay, i.i.d. stream, 20 seeds)

![Figure 2: accuracy vs. mean cost](figures/fig2_pareto.png)

For each budget fraction q: accuracy, spend as % of the budget, and gain in accuracy points over the always-GPT-3.5/GPT-4 mix that spends the same.

| Router | q = 0.25: Acc. (%) | Budget (%) | Gain | q = 0.5: Acc. (%) | Budget (%) | Gain | q = 0.75: Acc. (%) | Budget (%) | Gain |
|---|---|---|---|---|---|---|---|---|---|
| CA-NB2 | 72.3 ± 0.3 | 100.6 ± 1.9 | +1.5 ± 0.3 | 77.2 ± 0.2 | 99.5 ± 1.0 | +1.7 ± 0.2 | 81.0 ± 0.2 | 99.6 ± 0.4 | +0.8 ± 0.2 |
| CA-NB3 | 71.0 ± 0.4 | 100.0 ± 1.8 | +0.3 ± 0.4 | 76.1 ± 0.2 | 100.2 ± 1.1 | +0.5 ± 0.2 | 81.2 ± 0.2 | 99.8 ± 0.3 | +0.9 ± 0.2 |
| CA-LinUCB | 72.0 ± 0.2 | 101.3 ± 1.2 | +1.2 ± 0.2 | 78.2 ± 0.2 | 100.1 ± 0.7 | +2.7 ± 0.2 | 81.9 ± 0.1 | 99.8 ± 0.3 | +1.7 ± 0.1 |
| CA-LinTS | 71.9 ± 0.1 | 100.8 ± 1.8 | +1.2 ± 0.1 | 78.1 ± 0.2 | 99.9 ± 0.7 | +2.6 ± 0.2 | 81.8 ± 0.1 | 100.0 ± 0.4 | +1.6 ± 0.1 |

Budget-free references (cost normalized to always-GPT-4):

| Policy | Accuracy (%) | Mean normalized cost |
|---|---|---|
| Always Mistral-7B | 30.2 | 0.014 |
| Always GPT-3.5 | 67.2 | 0.074 |
| Always GPT-4 | 85.0 | 1.000 |
| NB2 (no budget) | 84.4 ± 0.1 | 0.979 ± 0.003 |
| NB3 (no budget) | 83.7 ± 0.1 | 0.924 ± 0.009 |
| Random | 60.7 ± 0.1 | 0.363 ± 0.002 |
| Oracle | 91.7 | 0.191 |

All four routers hold the budget (99.5–101.3%) and are above the cost-matched mix at every budget, but only by +0.3 to +2.7 points (the smallest, CA-NB3 at q = 0.25, is within its confidence interval). The cost-aware linear routers match or beat CA-NB2, and every router is far from the Oracle. Full summary: [`paper/results/routing_summary.md`](paper/results/routing_summary.md).

### Ablations and topic shift

![Figure 3: topic-shift stream](figures/fig3_shift.png)

![Figure 4: ablation deltas](figures/fig4_ablations.png)

Figure 4 is not in the paper; the same numbers are in its ablation table.

Ablations of CA-NB2 at q = 0.5 (paired change in accuracy vs the default; every variant spends 98.9–100.2% of the budget):

| Variant | Δ accuracy (pts) | Budget (%) |
|---|---|---|
| Step size η = 0.001 | +0.2 ± 0.3 | 99.6 ± 2.7 |
| Step size η = 0.1 | 0.0 ± 0.2 | 100.0 ± 0.3 |
| Single NB model (NB1) | −0.6 ± 0.4 | 98.9 ± 1.5 |
| Per-arm committees (NB3) | −1.1 ± 0.3 | 100.2 ± 1.1 |
| Category features only | 0.0 ± 0.3 | 99.8 ± 0.9 |
| Exploration γ = 0.05 | −0.8 ± 0.2 | 99.5 ± 0.9 |
| EXP3 reward: correctness | +0.2 ± 0.3 | 99.0 ± 0.7 |

- **Prompt meaning adds nothing:** the category one-hot alone gives the same accuracy as the full features (0.0 points).
- **The controller has a cost:** at q = 0.25 it reaches 72.3 ± 0.3% against 73.2 ± 0.2% for a fixed λ = 0.25 at the same EXP3 learning speed (−0.9 ± 0.4 points, paired), with the fixed λ spending slightly less. The controller's value is that it finds a price for any budget without knowing it in advance.
- **Topic shift (q = 0.5):** accuracy in the 10,000 steps after the midpoint vs before changes by −0.8 ± 0.7 (CA-NB2), −2.2 ± 0.7 (CA-NB3) and −0.9 ± 0.7 points (CA-LinUCB), while the Oracle gains +3.2 ± 0.2. CA-NB2 stays on budget in each half at q = 0.5 (99.3% / 99.6%), but at q = 0.75 it underspends in the first half and overspends in the second (90.6% / 109.8%).

Full summary: [`paper/results/routing_ablations_summary.md`](paper/results/routing_ablations_summary.md).

## Limitations

The same list as §7 of the paper.

- **Replay instead of live calls.** Correctness is a 0.5 threshold on RouterBench's logged score and costs are the logged prices; latency, rate limits and price changes are not modeled. A live router would see noisier outcomes and, for open-ended prompts, no automatic correctness signal. The router has not been deployed.
- **One dataset, one model pool.** One benchmark, one pass over 36,059 prompts and one fixed trio of models. With a trio whose most expensive model is barely better than the middle one, the value of a budget controller may differ. The router cannot add or drop a model during a run.
- **Learned features.** The category-only ablation matches the full features, so the routers appear to learn which model is best per task category, not which individual prompts a cheaper model can answer. This likely explains much of the gap to the Oracle.
- **Cost estimates and the controller.** Cost estimates are running means and the controller tracks the mean spend since the start. On the topic-shift stream at q = 0.75 spend fell behind in the first half and overshot in the second, possibly because of this cumulative target, and λ oscillates in phase across seeds. A windowed spend target or randomized initial prices may help; we have not tested either.
- **Tuning and scope.** η was tuned and shared by all routers, the NeuralBandit network settings are the paper's (untuned), and the LinUCB α and TS v landed at the edge of their grids, so the linear baselines may be under-tuned (the comparison, if anything, favors the neural router). The NB1 ablation tried one network size. The cause of the failed reproduction claim (e) is open.

## Repository layout and data notes

```
src/envs/                    Cover Type and RouterBench environments, data loading, routing features, arm selection
src/algorithms/original/     paper-faithful NB1/NB2/NB3, EXP3, Banditron, LinUCB, CTS, Random (unchanged by the extension)
src/algorithms/extension/    cost-aware score, budget controller, cost-aware linear bandits, Oracle, single-LLM policies
src/                         simulators, metrics, results I/O
experiments/                 run CLIs, launchers, configs/, summaries, reproduction check, tuning, figure and table scripts, paper check
tests/                       pytest suite (fidelity, extension, data, runners, figures, tables, paper check)
notebooks/                   01_routerbench_eda (data exploration), 02_figures (shows figures and table sources; reads results/ only)
figures/                     Figures 1–4 (.png, .pdf), generated by make figures
paper/                       ACM paper: main.tex, sections/, refs.bib, tables/ (generated), results/ (summary snapshot), main.pdf
docs/                        implementation plans (docs/superpowers/plans/)
```

- **Downloads.** `make data` fetches Forest Cover Type (~11 MB download) into `data/raw/covertype/`. `make data-routerbench` fetches the RouterBench 0-shot pickle (~100 MB) into `data/raw/routerbench/`. The first use of the routing features downloads the pinned `sentence-transformers/all-MiniLM-L6-v2` (revision-checked, `model.safetensors` ~91 MB) into the Hugging Face cache (`~/.cache/huggingface/`), reused if already present.
- **Not committed.** `data/` and `results/` are gitignored and regenerated by the scripts. `paper/results/` is the tracked snapshot of the summaries the paper quotes; `figures/` and `paper/tables/` are tracked outputs of `make figures`.
- **Disk use** on our machine after a full run: `data/` 197 MB, `results/` 1.7 GB (the reproduction runs about 0.5 GB, the routing study and ablations about 1.2 GB), `.venv` 1.4 GB on macOS.
- The original paper PDF is expected at `docs/NeuralNetCommittee.pdf`. It is gitignored and not redistributed.
