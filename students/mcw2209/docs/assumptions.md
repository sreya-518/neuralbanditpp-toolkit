# Assumptions and resolved ambiguities

Defaults below are used everywhere unless a config explicitly overrides them.
Do not change these silently; flag any change in the commit message and here.

## Data (`data/prepare_covertype.py`)

| # | Assumption | Rationale |
|---|---|---|
| D1 | Raw data is UCI `covtype.data.gz` (581,012 rows, sha256 `614360d0…5771`), verified on load. | Paper uses the UCI Forest Cover Type dataset. |
| D2 | Bin edges are the 20/40/60/80% quantiles (`np.quantile`, linear interpolation) of each continuous column over the **full** dataset, computed once offline. | Paper says "equal frequencies into five binary variables"; computing them offline over the full data is what the paper implies. This leaks marginal distribution information into the online stream, but not labels. |
| D3 | Bins are left-closed: value `v` goes to bin `#{edges ≤ v}`. | Covertype columns are integer-valued, so ties at edges are unavoidable. Bin occupancy ranges from 16.5% to 22.3% (worst case: Slope). No bin is empty. |
| D4 | Wilderness (4) and soil (40) columns are kept as-is; they are already one-hot. | 50 + 4 + 40 = 94, which matches the paper. |
| D5 | Labels 1..7 are mapped to arms 0..6. | Implementation detail. |
| D6 | Rows are shuffled once with `np.random.default_rng(0).permutation`. The permutation and seed are stored in the npz. Per-run randomness comes only from the stream's random start offset. | "It is shuffled" plus "each run began at a random position". |

## Stream (`env/stream.py`)

| # | Assumption | Rationale |
|---|---|---|
| S1 | At step t (0-based), the stream serves row `(offset + t) mod N` of the once-shuffled data. `offset` is drawn uniformly from the run's seeded RNG. | "Played in loop", plus "each run began at a random position". |
| S2 | Drift: from step t on, the label is `(y + t // drift_every) mod 7`, which is 1→2, …, 7→1 at each drift. The first drift is at t = 500,000. | Paper, Section 5. |

## Metrics (`env/metrics.py`)

| # | Assumption | Rationale |
|---|---|---|
| M1 | "Accuracy" is the mean reward of the arm actually played, exploration included. It is **not** the greedy argmax prediction. | The paper reports the "classification rate" of predictions made online. With γ = 0.005, the difference is at most about 0.5 points. |
| M2 | `regret_oracle93 = 0.93·t − cum_reward`, `regret_perfect = t − cum_reward`. | Paper (93% offline oracle), plus the perfect-oracle variant. |
| M3 | Final accuracy is the mean reward over the last 100k steps. Rolling accuracy uses a 10k window. Both use fewer steps early in a run. | Project spec. |
| M4 | Drift recovery time is the number of steps after a drift until the trailing 10k-step accuracy is ≥ (accuracy over the 10k steps before the drift) − 0.02. Only windows lying entirely after the drift count, so the minimum is 10k. It is NaN if accuracy hasn't recovered by the next drift or the end of the run. | Without the full-window rule, a window straddling the drift would count as "recovered" immediately. |

## Algorithms

### NeuralBandit1 (`bandits/nb1.py`, `bandits/mlp_bank.py`)

| # | Assumption | Rationale |
|---|---|---|
| A1 | No bias terms by default (`bias: false`). | The paper counts N = dim(X)·C + C connections per network. One-hot input groups always contain a 1, so the first layer still has an implicit bias. |
| A2 | The loss is 0.5·(out − r)². δ includes the sigmoid derivative out·(1 − out). | "Quadratic error function and a sigmoid activation function." |
| A3 | Only the played arm k̃ is updated, with its step scaled by 1/P(k̃). | Project spec: use the algorithm box, not Eq. (1). |
| A4 | When scores tie, argmax picks the lowest arm index. | Ties don't happen in practice with random init. |

### EXP3, NB2 and NB3 (`bandits/exp3.py`, `committee.py`, `nb2.py`, `nb3.py`)

| # | Assumption | Rationale |
|---|---|---|
| C1 | When importance weighting is on, each model's step uses **its own** ε-greedy probability P_m(k̃) of the played arm (`iw_prob: model`). The ablation `iw_prob: mixture` uses the committee's probability of k̃ for all models. | Project spec, ambiguity 1. |
| C2 | The 15 models are `itertools.product(hidden, lr)`: model 0 is (C=1, λ=0.01), model 1 is (C=1, λ=0.1), …, model 14 is (C=100, λ=1). | Fixed order, so the logged `exp3_w_i` columns can be interpreted. |
| C3 | NB2: the sampled model picks the arm with its own ε-greedy rule (γ = 0.005). EXP3 is updated for that model with the bandit reward. | Algorithm 2. |
| C4 | NB3: one model is drawn per arm from that arm's EXP3. ε-greedy runs over the resulting scores. **Only the played arm's EXP3** is updated, for the model sampled for that arm. The other arms' EXP3s get no feedback. | Algorithm 3 says "update each EXP3", but only the played arm's sampled model affected an observed reward. This matches the project spec. |
| C5 | The `prob` returned by `select()` is the true marginal probability of the arm for NB2 (Σ_m P(m)·P_m(k)). For NB3 it is P(arm \| sampled models). It only matters for `iw_prob: mixture`. | NB3's marginal over 15^7 model draws is too expensive to compute exactly. |
| C6 | EXP3 runs in log-space and is re-centred after every update. The logged `exp3_w_*` values are normalized weights w/Σw, row-major (arm, model) for NB3. | Avoids overflow. |
| C7 | One RNG per run drives both weight init and all sampling, seeded from `SeedSequence(seed)`, separately from the stream-offset RNG. | Determinism. |

### Finding (2026-11-16): NB3's per-arm EXP3 favours models that inflate their arm's score

Under C4, arm k's EXP3 receives reward 1 only when arm k is played **and** is correct. Plays
that come out wrong count as reward 0, which leaves the weights unchanged, so false positives
are never penalized. The EXP3 therefore maximizes the true-positive rate (play rate ×
precision), not the quality of the model's predictions.

Diagnostic (nb3.yaml, seed 0, 500k steps; counts over the last 200k steps; quality measured on
the next 20k contexts with frozen weights):

| Arm | Class freq | EXP3 favourite (weight) | Its mean score / Brier | Best-Brier model | Its mean score / Brier | False-pos rate, fav vs best |
|---|---|---|---|---|---|---|
| 0 | 0.365 | C1/λ0.01 (1.00) | 0.61 / 0.260 | C100/λ1 | 0.37 / 0.132 | 0.145 vs 0.060 |
| 1 | 0.488 | C1/λ0.01 (1.00) | 0.65 / 0.231 | C100/λ1 | 0.54 / 0.150 | 0.156 vs 0.069 |
| 2 | 0.062 | C5/λ0.01 (0.42) | 0.51 / 0.255 | C100/λ1 | 0.05 / 0.023 | 0.043 vs 0.015 |

- Spearman ρ between an arm's EXP3 weights and its models' true-positive rates: +0.97, +0.65 and +0.57 for arms 0–2.
- ρ against quality (−Brier) is only −0.08 on average over all arms.
- Rare arms (3–6) are almost never played, so their EXP3s get almost no signal and stay near-uniform.
- Effect: NB3 reaches 68.2% (last 200k steps). The best single model in the same committee scores 75.6% as a standalone greedy classifier.
- This is a property of Algorithm 3 as specified (one EXP3 per arm, bandit feedback only), not an implementation bug. It is a likely explanation for NB3 < NB2 and is relevant to H3.

### Linear baselines (`bandits/linucb.py`, `lints.py`, `banditron.py`, `linear.py`)

| # | Assumption | Rationale |
|---|---|---|
| L1 | LinUCB and linear TS use **disjoint** per-arm ridge models, with A = I prior, on the same 94 binary features. A⁻¹ is updated by Sherman–Morrison and re-inverted exactly every 50k updates per arm. | Li et al. (2010), Alg. 1. A test checks SM against the exact inverse. |
| L2 | LinUCB α = 1 + √(ln(2/δ)/2) with δ = 0.05, so **α = 2.358**. | The formula from Li et al. (2010). The Allesiardo paper gives no value. |
| L3 | **Deviation:** linear TS uses **v = 0.5**, not the theoretical v = R√(24/ε·d·ln(1/δ)) = 315 (R=1, d=94, ε=1/ln T, δ=0.05). With v = 315, 200k steps reach 14.6%, i.e. random play. v = 0.5 = R, because [0,1] rewards are ½-sub-Gaussian; the analysis's inflation factor is dropped. It was not tuned on this data. At 200k steps, v ∈ {0.25, 1} gives 71.6% / 70.8%, so results are insensitive. `v: theory` is still available. | The project spec asks for standard values from the original paper, but that paper's theoretical v cannot work here. |
| L4 | Linear TS samples x·μ̃_k ~ N(x·θ_k, v²·xᵀA_k⁻¹x) directly, one scalar per arm. | Exactly the same distribution as sampling μ̃_k and taking the dot product, and much cheaper. |
| L5 | Banditron uses γ = 0.005. W starts at zero. Ties in argmax are broken at random, in LinUCB and linear TS too. | "γ = 0.005" in Allesiardo et al. Sec. 5 applies to all of its runs. With zero init everything ties at the start. |
| L6 | `prob` is 1.0 for LinUCB and NaN for linear TS. Neither uses it. | Linear TS's marginal probability has no closed form. |

### A5 (decided 2026-11-16): reproduction baseline uses `importance_weighting: false`; the literal 1/P version is kept as a variant

With γ = 0.005, an exploration update is scaled by 1/P = K/γ = 1400. On Covertype, NB1 with
C=25 over 200k steps (seed 0), accuracy over the last 50k steps:

| λ | IW = true (paper) | IW = false | IW clipped at 10 | IW clipped at 100 |
|---|---|---|---|---|
| 0.01 | 0.363 | 0.683 | 0.684 | 0.681 |
| 0.1  | 0.363 | 0.712 | 0.709 | 0.421 |
| 1.0  | 0.388 | 0.746 | 0.746 | 0.127 |

The cause is saturation. One 1400× step pins a non-greedy arm's sigmoid output at about 0, or at about 1 if the
reward was 1. Its gradient out·(1 − out) then vanishes and the arm never recovers. Swapping δ for a
cross-entropy-style (out − r) does not help either (0.13–0.45, oscillation). The implementation
passes a finite-difference gradient check and the Theorem-1 unbiasedness test, so this looks
like a property of the specified algorithm, not a bug.

**Decision:** run both.
- The working reproduction baseline for NB1/NB2/NB3, and the "original" side of the ++
  comparisons, uses `importance_weighting: false`.
- The literal 1/P variant (`*_iwtrue` configs) is run and reported as a faithful-reproduction
  finding.
- Experiment 4 (IW ablation) covers true / false / clipped.
- This deviates from the project's reproduction spec. Say so explicitly in the paper.

## NeuralBandit++ (`bandits/nbpp.py`)

The `net:` block in a config switches the bank from `MLPBank` to `PPBank`. With every toggle
at its default (sgd, no schedule, no norm, no dropout, sigmoid), `PPBank` reproduces
`MLPBank` exactly. A test checks this, and on real data both give 71.4% at 200k steps.

| # | Assumption | Rationale |
|---|---|---|
| P1 | Implemented in NumPy with hand-written backprop, not PyTorch. A finite-difference test checks every activation × norm × bias combination. | Chosen for speed at batch size 1: all 105 networks of a committee are stored in stacked arrays and updated together. |
| P2 | Optimizer state is per network. Only the played arm's networks step, and Adam's bias correction uses that arm's own step count. | Equivalent to one optimizer per network, where networks with no gradient skip the step. |
| P3 | Adam is **dense** over the played arm's parameters (`adam_mode: dense`). Inactive input columns keep decaying their moments and moving. `lazy` (LazyAdam/SparseAdam-style) is available, but it only saved ~20% and was not more accurate (NB2++ at 200k: 73.7% vs 74.8%). | Exact Adam is the default. |
| P4 | Weight decay applies to W1 and W2 only, not to biases or LayerNorm gain/shift. `adam` couples L2 into the gradient; `adamw` decouples it; `sgd` uses L2. | Standard practice. |
| P5 | LayerNorm normalizes each network's pre-activations over **its own** hidden units, with a learned per-unit gain and shift. It is skipped (identity) for hidden size 1, where it would output a constant. | Per-network normalization. C = 1 is degenerate. |
| P6 | Dropout uses inverted dropout on hidden activations, during the update's training-mode forward pass only. Arm selection uses eval mode (no dropout). | Standard. MC-dropout exploration is a stretch goal. |
| P7 | GELU uses the tanh approximation. The output layer stays sigmoid with squared-error loss for every variant. | NumPy has no erf. Keeping the loss fixed isolates the effect of the toggles. |
| P8 | Learning-rate schedules run on the **global** update count t. cosine: lr·½(1 + cos(π·t/T)), reaching 0 at T = `schedule_horizon`. inverse_sqrt: lr/√(1 + t/τ), with τ = 10k. | Global time is what matters for drift. Cosine's LR reaches 0 by the end of the run, so it cannot adapt to late drifts. Report this. |
| P9 | The importance weight scales the loss, i.e. the gradient. Adam's first step is invariant to it, which a test checks. | This is the interaction experiment 4 studies. On real data, NB1 with Adam (lr 1e-3) and full 1/P reaches 69.8% at 200k steps, instead of collapsing to 36% as SGD does. |
| P10 | **Provisional "full ++" composition** (`configs/nb{1,2,3}pp.yaml`): AdamW (wd 0.01), inverse_sqrt schedule, LayerNorm, dropout 0.1, GELU, IW clipped at 10. Committees use C ∈ {1,5,25,50,100} × lr ∈ {1e-4, 3e-4, 1e-3}. NB1++ uses C = 25, lr = 1e-3. | Every toggle is on, so the leave-one-out ablations can remove one at a time. Not tuned. |

Cost per 2.5M-step run, single process: NB1++ ~4 min, NB2++/NB3++ ~13.5 min (322–329 µs/step).
About 45% of the committee step is dense Adam over W1.

## Experiments (`configs/experiments/`, `scripts/`)

| # | Decision | Rationale |
|---|---|---|
| E1 | Drift runs use `env.drift_every = 500000` and the suffix `_drift`. 2.5M steps gives 4 drifts. | Project spec, ambiguity 2. |
| E2 | Runs are not duplicated across experiments. Original NB2/NB3 (exp 2) come from exp 1. The "full" model in exp 3 is exp2/nb1pp. Exp 4's baseline cells come from exps 1–2. | The configs and seeds are identical, so results are too. Saves ~10 CPU-h. |
| E3 | Exp 3 (leave-one-out) runs on **NB1++** (C=25), not NB2++. "minus_adamw" means SGD at λ = 0.1 (the original NB1 LR), keeping L2 weight decay 0.01. | NB2++ would cost ~27 CPU-h, 4× more. Removing Adam has to restore an SGD-scale learning rate. |
| E4 | Exp 4 (IW) is stationary only, on NB1 and NB2, original and ++, plus the `iw_prob: mixture` variant (ambiguity 1) on NB2++. | IW is about bias in learning, which is cleanest to read without drift. Adding drift or NB3 would double the cost. |
| E5 | Exp 5 (H3): all 15 NB1++ grid cells are screened as standalone models (3 seeds, stationary). The cell with the lowest mean regret_oracle93 is rerun at 10 seeds, stationary + drift (`exp5b`, generated by `scripts/select_exp5_best.py`). **The selection uses the same stream as the evaluation. State this in the paper.** | A committee member's performance inside the committee is not its standalone performance: it learns from arms the committee chose. |
| E6 | `_iwtrue` NB2/NB3 run with 3 seeds in exp 1. | Documented finding (A5). The result does not depend on seed variance. |
| E7 | Every run saves per-step rewards, arms and labels (`<seed>.npz`), so any metric can be recomputed without rerunning. Final bandit state (`<seed>_state.pkl`) is saved for seed 0. NB3 per-arm/per-model play counts are saved per log step. `git.dirty` now includes untracked source files. | Expensive runs should never need repeating for analysis. Earlier JSONs, made before this fix, could record a commit that didn't contain the code. |


| E8 | **Post hoc (added 2026-11-21, after exp 1–5):** `exp2b_pp_no_schedule` reruns NB2++/NB3++ with `lr_schedule: none`, everything else as full ++ (10 seeds, stationary + drift). The NB1 counterpart is exp3 `minus_schedule`. | The leave-one-out showed the inverse_sqrt schedule hurt most under drift (P8 flagged the risk). The variant was chosen after seeing results, so the paper must say so. |
