# NeuralBandit Reproduction (PLAN tasks 1–6) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **`claude_instructions/CLAUDE.md` overrides any skill:** never run `git commit`/`push`/`reset`/`rebase`; every task ends at a 🔖 checkpoint where you stop and wait for the user.

**Goal:** Paper-faithful NB1/NB2/NB3 + Banditron/LinUCB/CTS/Random on Forest Cover Type (stationary + drift), a run CLI that saves reproducible results, and `make reproduce` launching the full 2.25M-step study plus an automated reproduction check.

**Architecture:** `src/envs/covertype.py` turns the 54 raw UCI features into 94 binary features (cached) and serves a seeded, looping, optionally drifting stream. Each policy exposes `select(active, x) -> int` / `update(active, x, action, reward)`. All neural networks of all models live in one `MLPBank` whose forward/backward kernels are Numba-jitted and use the 12 active feature indices of each binary context (mathematically identical to the dense product because x ∈ {0,1}). A Python step loop (`src/simulate.py`) drives policy × stream. `experiments/` holds the CLI, launcher, tuning script and reproduction check.

**Tech Stack:** Python 3.11, NumPy, Numba, scikit-learn (`fetch_covtype` only), SciPy (t-quantile for CIs), PyYAML, pytest.

**Spec:** `claude_instructions/PLAN.md` (§3, §5, §7 tasks 1–6) and `claude_instructions/REPRODUCTION.md` (IDs D*, N*, E*, B2-*, B3-*, BL*, P*). Paper: `docs/NeuralNetCommittee.pdf`.

## Global Constraints

- Python **3.11**; venv `.venv/`; must work on macOS arm64 and Linux; CPU only.
- `requirements.txt`: exact `==` pins, no unused packages; when adding a dep, regenerate with `.venv/bin/pip freeze --exclude-editable > requirements.txt` and name it at the checkpoint.
- Seeds via `np.random.default_rng` / `SeedSequence`; never `np.random.seed` or the global RNG.
- `src/algorithms/original/` and `src/envs/covertype.py` match the paper exactly; any change cites the paper section/equation and updates `claude_instructions/REPRODUCTION.md` (✅/⚠️/❌).
- Never "improve" the original algorithms (no biases, no Adam, no other init, no clipping of 1/P). Never tune toward the paper's numbers.
- Every fidelity test lives in `tests/test_fidelity.py`, is named `test_<ID>_<what>` (hyphens → underscores, e.g. `test_B2_2_…`) and its docstring starts with `REPRODUCTION <ID>`.
- Results: `results/<env>/<algo>/seed_<n>.npz` + `seed_<n>.json` (config, seed, git commit, runtime). `env ∈ {covertype, covertype_drift}`. Data in `data/` (gitignored).
- Docstrings cite equations (`# Eq. (1)`); type hints everywhere.
- **Checkpoint (replaces every commit step):** stop; print (1) 2–4 line summary + the `make test` tail, (2) files to commit and confirmation that `git status --short` shows nothing that should be ignored, (3) the Conventional Commits message given in the task. Do not start the next task until the user says continue.

## Decision needed before Task 5

**Banditron γ.** Paper §5: "averaging 10 runs of each algorithms with γ = 0.005" — Banditron has a γ, so this arguably fixes it at 0.005. REPRODUCTION BL3 instead says Banditron γ is grid-tuned. Recommendation: **use γ = 0.005 (✅, paper §5)** and grid-tune only LinUCB α and CTS v (⚠️ BL3); report the tuned-γ Banditron as a secondary check only if time permits. Task 5B is written for this recommendation; the user confirms at the Task 5A checkpoint.

## Review Focus

1. **Stream wrap-around** — T = 2.25M > n = 581,012, so every run loops ~3.9×, and a start near n−1 wraps immediately; `row(t)` must equal `perm[(start + t) % n]` across the boundary. Pinned by `test_D8_loop_wraps_from_any_start` (Task 1).
2. **Numerical blow-up from importance weights** — 1/P reaches K/γ = 1400 with λ = 1, so sigmoids saturate and EXP3 log-weights grow every step for 2.25M steps; outputs and probabilities must stay finite with no NaN. Pinned by `test_N11_extreme_updates_stay_finite` and `test_E2_log_weights_stable_over_1e6_updates` (Task 2).
3. **Drift counted in steps, not dataset rows, and wrapping after 7 drifts** — shift = ⌊t/500k⌋ mod 7 uses the global step t; at t = 3.5M the labeling returns to the original. Pinned by `test_D10_shift_by_step_and_wraps` (Task 1).
4. **Interrupted or repeated launches** — a crash mid-write must not leave a half `.npz` that later counts as done, and relaunching must skip finished runs, not overwrite them; smoke results must never mix with real results. Pinned by `test_save_run_is_atomic_and_skippable` (Task 3) and `test_smoke_plan_uses_separate_results_dir` (Task 6).
5. **Short horizons in smoke mode** — with T < 100k, "last 100k accuracy" must use the whole run rather than crash or index negatively; drift must still fire (smoke drift period 5,000). Pinned by `test_P4_window_longer_than_run` (Task 3) and `test_smoke_plan_uses_separate_results_dir` (Task 6).

---

## File Structure

```
src/envs/covertype.py               # download, 94-feature encoding, cached arrays, CovertypeStream (D1–D11)
src/algorithms/original/base.py     # Policy protocol
src/algorithms/original/common.py   # explore_probs (N8/N9), sample_index
src/algorithms/original/mlp.py      # MLPBank + numba kernels: no-bias 1-hidden-layer sigmoid nets (N1–N7, N11–N13)
src/algorithms/original/exp3.py     # Exp3 (E1–E4)
src/algorithms/original/nb1.py      # NeuralBandit1 (Alg. 1)
src/algorithms/original/nb2.py      # MODEL_GRID (E5), NeuralBandit2 (Alg. 2)
src/algorithms/original/nb3.py      # NeuralBandit3 (Alg. 3)
src/algorithms/original/random.py   # RandomPolicy
src/algorithms/original/banditron.py
src/algorithms/original/linucb.py
src/algorithms/original/cts.py
src/algorithms/registry.py          # make_policy(name, ...) — shared by CLI, launcher, later the extension
src/simulate.py                     # make_rngs, run_policy, RunResult
src/results_io.py                   # save_run (atomic), load_run, run_exists, git_info
src/metrics.py                      # cumulative_regret, last_window_accuracy, mean_ci95, stabilization_time
experiments/run.py                  # RunSpec, execute_run, CLI
experiments/tune_baselines.py       # BL3 grid
experiments/launch_reproduction.py  # parallel launcher (resume, smoke)
experiments/check_reproduction.py   # targets + qualitative claims → report
experiments/configs/reproduction.yaml
tests/conftest.py                   # session fixture `covertype_data`, marker `data`
tests/test_fidelity.py              # every REPRODUCTION-ID test
tests/test_runner.py                # simulate, results_io, CLI, launcher
tests/test_metrics.py
tests/test_check_reproduction.py
```

---

### Task 1: Covertype environment (PLAN task 1)

**Files:**
- Create: `src/envs/covertype.py`, `tests/conftest.py`, `tests/test_fidelity.py`
- Modify: `requirements.txt`, `pyproject.toml` (register marker), `Makefile` (add `data` target), `claude_instructions/REPRODUCTION.md` (D11 note), `README.md` (`make data`)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `N_ACTIONS = 7`, `DIM = 94`, `N_ACTIVE = 12`, `DRIFT_PERIOD = 500_000`, `DATA_DIR = Path("data")`
  - `equal_frequency_onehot(col: np.ndarray, n_bins: int = 5) -> np.ndarray` — uint8 (n, n_bins)
  - `encode_features(raw: np.ndarray) -> np.ndarray` — (n, 54) float → (n, 94) uint8: 10 continuous × 5 bins, then the 44 binary columns unchanged
  - `@dataclass(frozen=True) CovertypeData(X: uint8 (n,94), active: int32 (n,12), y: int8 (n,) in 0..6)`
  - `load_covertype(data_dir: Path = DATA_DIR) -> CovertypeData` — downloads via `sklearn.datasets.fetch_covtype(data_home=data_dir/"raw")`, caches `data/processed/covertype.npz` and `data/processed/covertype_bins.json` (per-variable bin counts and edges, D11)
  - `CovertypeStream(data: CovertypeData, rng: np.random.Generator, drift: bool = False, drift_period: int = DRIFT_PERIOD)` with attributes `n_actions`, `dim`, `n`, `start`, `perm` and methods `row(t) -> int`, `label_shift(t) -> int`, `label(t) -> int`, `context(t) -> tuple[np.ndarray (int32, active idx), np.ndarray (float64, dense x)]`, `reward(t, action) -> int`
  - `make_stream(env: str, data, rng, drift_period=DRIFT_PERIOD) -> CovertypeStream` — `"covertype"` → no drift, `"covertype_drift"` → drift; else `ValueError`

- [ ] **Step 1: Add deps.** Resolve a numpy version that the latest numba supports (`.venv/bin/pip install --dry-run numba numpy scikit-learn`), then `.venv/bin/pip install numpy==<that> scikit-learn` (numba itself is added in Task 2). Regenerate `requirements.txt` with `pip freeze --exclude-editable`. In `pyproject.toml` add `markers = ["data: needs the Forest Cover Type download"]`. Add Makefile target `data: ; $(BIN)/python -c "from src.envs.covertype import load_covertype; load_covertype()"`.

- [ ] **Step 2: Write the failing tests** in `tests/conftest.py` (session fixture `covertype_data` → `load_covertype()`, plus fixture `tiny` = `CovertypeData` with n = 10, X/active built from 10 rows each having 12 ones, `y = np.arange(10) % 7`) and `tests/test_fidelity.py`:

```python
# --- Data & environment (REPRODUCTION D1–D11) ---
@pytest.mark.data
def test_D1_row_count(covertype_data):
    """REPRODUCTION D1"""
    assert covertype_data.X.shape[0] == covertype_data.y.shape[0] == 581_012

def test_D2_shuffle_is_seeded_permutation(tiny):
    """REPRODUCTION D2"""
    rows = lambda s: [CovertypeStream(tiny, np.random.default_rng(s)).perm[i] for i in range(10)]
    assert sorted(rows(0)) == list(range(10))
    assert rows(0) == rows(0) and rows(0) != rows(1)

def test_D3_equal_frequency_five_bins():
    """REPRODUCTION D3"""
    col = np.random.default_rng(0).normal(size=1003)
    oh = equal_frequency_onehot(col, 5)
    assert oh.shape == (1003, 5) and oh.dtype == np.uint8 and (oh.sum(1) == 1).all()
    assert set(oh.sum(0)) <= {200, 201}
    b = oh.argmax(1)
    assert all(col[b == j].max() <= col[b == j + 1].min() for j in range(4))

def test_D4_binary_columns_passed_through():
    """REPRODUCTION D4"""
    rng = np.random.default_rng(0)
    raw = np.hstack([rng.normal(size=(50, 10)),
                     np.eye(4)[rng.integers(4, size=50)], np.eye(40)[rng.integers(40, size=50)]])
    enc = encode_features(raw)
    assert (enc[:, 50:] == raw[:, 10:]).all()
    assert (enc[:, :50].reshape(50, 10, 5).sum(2) == 1).all()

@pytest.mark.data
def test_D5_94_binary_features_12_active(covertype_data):
    """REPRODUCTION D5"""
    X, act = covertype_data.X, covertype_data.active
    assert X.shape[1] == 94 and set(np.unique(X)) <= {0, 1}
    assert (X.sum(1) == 12).all() and act.shape == (581_012, 12)
    i = np.arange(0, 581_012, 997)
    assert (np.take_along_axis(X[i], act[i].astype(np.int64), 1) == 1).all()

@pytest.mark.data
def test_D6_seven_actions(covertype_data):
    """REPRODUCTION D6"""
    assert (np.unique(covertype_data.y) == np.arange(7)).all()
    assert make_stream("covertype", covertype_data, np.random.default_rng(0)).n_actions == 7

def test_D7_reward_is_correct_class(tiny):
    """REPRODUCTION D7"""
    s = CovertypeStream(tiny, np.random.default_rng(0))
    for t in range(20):
        assert [s.reward(t, a) for a in range(7)] == [int(a == s.label(t)) for a in range(7)]

def test_D8_loop_wraps_from_any_start(tiny):
    """REPRODUCTION D8 — also Review Focus 1"""
    for seed in range(20):
        s = CovertypeStream(tiny, np.random.default_rng(seed))
        for t in range(25):
            assert s.row(t) == s.perm[(s.start + t) % 10] == s.row(t + 10)

def test_D9_random_start_from_seed(tiny):
    """REPRODUCTION D9"""
    starts = {CovertypeStream(tiny, np.random.default_rng(s)).start for s in range(30)}
    assert len(starts) > 1 and starts <= set(range(10))

def test_D10_shift_by_step_and_wraps(tiny):
    """REPRODUCTION D10 — also Review Focus 3"""
    s = CovertypeStream(tiny, np.random.default_rng(0), drift=True)
    assert [s.label_shift(t) for t in (0, 499_999, 500_000, 1_000_000, 3_499_999, 3_500_000)] == [0, 0, 1, 2, 6, 0]
    for t in (0, 499_999, 500_000, 2_250_000):
        assert s.label(t) == (tiny.y[s.row(t)] + t // 500_000) % 7
    st = CovertypeStream(tiny, np.random.default_rng(0), drift=False)
    assert st.label_shift(2_000_000) == 0

def test_D11_heavy_ties_still_five_nonempty_bins():
    """REPRODUCTION D11"""
    col = np.r_[np.zeros(900), np.arange(1, 101)].astype(float)
    oh = equal_frequency_onehot(col, 5)
    assert (oh.sum(0) == 200).all()
    b = oh.argmax(1)
    assert all(col[b == j].max() <= col[b == j + 1].min() for j in range(4))
```

- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_fidelity.py -q` → FAIL (`ImportError: cannot import name 'equal_frequency_onehot'`).

- [ ] **Step 4: Implement `src/envs/covertype.py`.** Binning (D11 ⚠️, rank-based, ties broken by stable original order): `order = np.argsort(col, kind="stable"); bins[order] = np.arange(n) * n_bins // n`. Binning is computed once on the full unshuffled dataset (seed-independent). Raw labels 1..7 → 0..6. `active[i] = np.flatnonzero(X[i])` (assert exactly 12 per row; if not, stop and report — D5 assumption broken). Stream: `perm = rng.permutation(n)` (D2) then `start = int(rng.integers(n))` (D9), in that order; `label(t) = (y[row(t)] + label_shift(t)) % 7` with `label_shift(t) = (t // drift_period) % 7 if drift else 0` (D10). `context(t)` returns `active[row]` and `X[row].astype(np.float64)`. Docstrings cite paper §5.

- [ ] **Step 5: Run** `make data && make test` → all pass (first run downloads ~11 MB).

- [ ] **Step 6: Update REPRODUCTION.md** D11 note with the ties rule ("stable-order rank split; bins exactly equal size ±1; per-var edges in `data/processed/covertype_bins.json`") and add the README `make data` line.

- [ ] **Step 7: 🔖 Checkpoint** — files: `src/envs/covertype.py`, `tests/conftest.py`, `tests/test_fidelity.py`, `requirements.txt`, `pyproject.toml`, `Makefile`, `README.md`, `claude_instructions/REPRODUCTION.md`. Message:
```
feat(covertype): add 94-feature encoding and looping drift stream

- Equal-frequency 5-bin one-hot for 10 continuous vars (D3, D11 ties)
- Cached 94-dim binary features + 12 active indices per row (D5)
- Seeded shuffle, random start, looping index, cyclic relabel drift (D2, D8–D10)
- Pin numpy, scikit-learn; add `make data`; tests D1–D11
```

---

### Task 2: NB1 and EXP3 (PLAN task 2)

**Files:**
- Create: `src/algorithms/original/{base,common,mlp,exp3,nb1}.py`
- Modify: `tests/test_fidelity.py`, `requirements.txt`, `claude_instructions/REPRODUCTION.md`

**Interfaces:**
- Consumes: none (tests use synthetic binary contexts).
- Produces:
  - `base.Policy` (Protocol): `select(active: np.ndarray, x: np.ndarray) -> int`; `update(active: np.ndarray, x: np.ndarray, action: int, reward: float) -> None`
  - `common.explore_probs(scores: np.ndarray, gamma: float) -> np.ndarray` — `best = int(np.argmax(scores))` (lowest index on ties, N8); returns `(1−γ)·onehot(best) + γ/K` (N9)
  - `common.sample_index(probs: np.ndarray, rng) -> int` — inverse CDF on one `rng.random()`
  - `mlp.MLPBank(dim: int, n_actions: int, hidden_sizes: Sequence[int], lrs: Sequence[float], rng)`; attrs `n_models`; methods `n_params(m) -> int`, `predict(models: np.ndarray[int64] (K,), active) -> np.ndarray (K,)` (net k evaluated in model `models[k]`), `update(action: int, active, reward: float, inv_prob: float) -> None` (Eq. (1) on net `action` in **every** model, step `lrs[m] * inv_prob`), `get_weights(m, k) -> (W1 (dim, C), w2 (C,))` copies, `set_weights(m, k, W1, w2)`
  - `exp3.Exp3(n_arms: int, gamma: float, rng)`; attrs `gamma`, `log_weights`; `probs() -> np.ndarray`, `draw() -> int`, `update(arm: int, reward: float) -> None`
  - `nb1.NeuralBandit1(dim, n_actions, hidden: int, lr: float, rng, gamma: float = 0.005)`; implements Policy; attrs `gamma`, `bank`, `last_probs`

- [ ] **Step 1: Add numba** (`pip install numba`, regenerate `requirements.txt`; numpy pin must not change — if it does, stop and report).

- [ ] **Step 2: Write the failing tests** (append to `tests/test_fidelity.py`). Shared test helpers at the top of the section:

```python
sig = lambda z: 1.0 / (1.0 + np.exp(-z))
def ref_forward(W1, w2, x): return sig(sig(x @ W1) @ w2)          # no biases (N3), sigmoid both layers (N4, N5)
def ref_loss(W1, w2, x, r): return 0.5 * (r - ref_forward(W1, w2, x)) ** 2   # N6
def bin_x(rng, d=6): x = (rng.random(d) < 0.5).astype(float); x[0] = 1; return x
```

```python
def test_N1_N2_N3_one_hidden_net_per_action_no_bias():
    """REPRODUCTION N1, N2, N3"""
    bank = MLPBank(94, 7, (1, 5, 25, 50, 100), (0.1,) * 5, np.random.default_rng(0))
    for m, C in enumerate((1, 5, 25, 50, 100)):
        assert bank.n_params(m) == 94 * C + C
        for k in range(7):
            W1, w2 = bank.get_weights(m, k)
            assert W1.shape == (94, C) and w2.shape == (C,)

def test_N4_N5_forward_is_sigmoid_sigmoid():
    """REPRODUCTION N4, N5"""
    rng = np.random.default_rng(1); bank = MLPBank(6, 3, (4,), (0.1,), rng); x = bin_x(rng)
    out = bank.predict(np.zeros(3, np.int64), np.flatnonzero(x).astype(np.int32))
    assert np.allclose(out, [ref_forward(*bank.get_weights(0, k), x) for k in range(3)])

def test_N6_N11_update_is_importance_weighted_sgd():
    """REPRODUCTION N6, N11 — Δ = −(λ/P)·∇½(y−ŷ)² (Eq. (1)), checked by central differences"""
    rng = np.random.default_rng(2); bank = MLPBank(6, 3, (4,), (0.5,), rng); x = bin_x(rng)
    W1, w2 = bank.get_weights(0, 1); P, r, eps = 0.25, 1.0, 1e-6
    g1 = np.zeros_like(W1); g2 = np.zeros_like(w2)
    for idx in np.ndindex(W1.shape):
        d = np.zeros_like(W1); d[idx] = eps
        g1[idx] = (ref_loss(W1 + d, w2, x, r) - ref_loss(W1 - d, w2, x, r)) / (2 * eps)
    for i in range(len(w2)):
        d = np.zeros_like(w2); d[i] = eps
        g2[i] = (ref_loss(W1, w2 + d, x, r) - ref_loss(W1, w2 - d, x, r)) / (2 * eps)
    bank.update(1, np.flatnonzero(x).astype(np.int32), r, 1 / P)
    nW1, nw2 = bank.get_weights(0, 1)
    assert np.allclose(nW1 - W1, -(0.5 / P) * g1, atol=1e-7)
    assert np.allclose(nw2 - w2, -(0.5 / P) * g2, atol=1e-7)

def test_N7_init_uniform_half():
    """REPRODUCTION N7"""
    bank = MLPBank(94, 7, (100,), (0.1,), np.random.default_rng(3))
    w = np.concatenate([np.r_[W1.ravel(), w2] for W1, w2 in (bank.get_weights(0, k) for k in range(7))])
    assert w.min() > -0.5 and w.max() < 0.5 and abs(w.mean()) < 0.01 and abs(w.std() - 12 ** -0.5) < 0.01

def test_N8_N9_explore_probs_exact():
    """REPRODUCTION N8, N9"""
    p = explore_probs(np.array([0.2, 0.9, 0.9, 0.1, 0, 0, 0]), 0.005)
    assert p[1] == pytest.approx(0.995 + 0.005 / 7)
    assert np.allclose(np.delete(p, 1), 0.005 / 7) and p.sum() == pytest.approx(1.0)

def test_N10_default_gamma():
    """REPRODUCTION N10"""
    assert NeuralBandit1(6, 3, 4, 0.1, np.random.default_rng(0)).gamma == 0.005

def test_N11_extreme_updates_stay_finite():
    """REPRODUCTION N11 — 1/P up to K/γ=1400 with λ=1 (Review Focus 2)"""
    rng = np.random.default_rng(4); bank = MLPBank(94, 7, (100,), (1.0,), rng)
    act = rng.choice(94, 12, replace=False).astype(np.int32)
    for i in range(10_000):
        bank.update(i % 7, act, float(i % 2), 1400.0)
    out = bank.predict(np.zeros(7, np.int64), act)
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()

def test_N12_only_played_network_changes():
    """REPRODUCTION N12 — update the played arm k̃_t (Alg. 1), not k̂_t"""
    rng = np.random.default_rng(5); bank = MLPBank(6, 3, (4, 2), (0.1, 1.0), rng); x = bin_x(rng)
    before = {(m, k): bank.get_weights(m, k) for m in range(2) for k in range(3)}
    bank.update(2, np.flatnonzero(x).astype(np.int32), 1.0, 2.0)
    for (m, k), (W1, w2) in before.items():
        changed = not np.allclose(bank.get_weights(m, k)[1], w2)
        assert changed == (k == 2)

def test_N13_lr_must_be_in_0_1():
    """REPRODUCTION N13"""
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            MLPBank(6, 3, (4,), (bad,), np.random.default_rng(0))

def test_E1_E3_initial_probs_uniform_and_formula():
    """REPRODUCTION E1, E3 — Eq. (2), weights init 1"""
    e = Exp3(4, 0.1, np.random.default_rng(0))
    assert np.allclose(e.log_weights, 0) and np.allclose(e.probs(), 0.25)

def test_E2_update_exact():
    """REPRODUCTION E2 — Eq. (3)"""
    e = Exp3(3, 0.1, np.random.default_rng(0)); e.update(0, 1.0)
    assert e.log_weights[0] == pytest.approx(0.1 * 1.0 / ((1 / 3) * 3)) and np.allclose(e.log_weights[1:], 0)
    w = np.exp(e.log_weights)
    assert np.allclose(e.probs(), 0.9 * w / w.sum() + 0.1 / 3)

def test_E2_log_weights_stable_over_1e6_updates():
    """REPRODUCTION E2 — log-weight form never overflows (Review Focus 2)"""
    e = Exp3(15, 0.1, np.random.default_rng(0))
    for _ in range(1_000_000):
        e.update(e.draw(), 1.0)
    p = e.probs()
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0) and p.min() >= 0.1 / 15 - 1e-12
```

(E4, γ_model = 0.1, is tested through the NB2/NB3 defaults in Task 4.)

Also add a non-ID test `test_nb1_select_update_roundtrip` in `tests/test_fidelity.py`'s NB1 section: on a 2-action toy problem where action 0 is always rewarded, `NeuralBandit1(6, 2, 4, 0.5, rng)` reaches ≥ 0.95 mean reward over steps 4000–5000.

- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_fidelity.py -q -k "N or E or nb1"` → FAIL on imports.

- [ ] **Step 4: Implement `common.py`, `exp3.py`** (log-weights; `probs()` = `(1−γ)·softmax(log_weights) + γ/M` with max-subtraction; `update` uses `probs()` evaluated before changing weights — E2 ⚠️ "log-weights, mathematically identical").

- [ ] **Step 5: Implement `mlp.py`.** Storage: flat float64 arrays `W1` (Σ_m K·dim·C_m) and `W2` (Σ_m K·C_m) with int64 offsets `off1[m]`, `off2[m]`; element `W1[off1[m] + (k*dim + d)*C_m + c]`, `W2[off2[m] + k*C_m + c]`. Init: for each m, for each k, `rng.uniform(-0.5, 0.5)` for W1 then w2 (N7; open interval is a measure-zero detail). Two `@njit(cache=True)` kernels taking the flat arrays: `_predict(W1, W2, off1, off2, Cs, dim, models, active) -> out (K,)` and `_update(W1, W2, off1, off2, Cs, lrs, dim, k, active, reward, inv_prob)`. Hidden pre-activation sums the 12 active rows of W1 (exact for binary x). Backprop with quadratic loss: `δo = (r − ŷ)·ŷ(1−ŷ)`; `δh_c = δo·w2_c·h_c(1−h_c)` computed **with the pre-update w2**; `w2_c += λ·inv_prob·δo·h_c`; `W1[d, c] += λ·inv_prob·δh_c` for active d. Sigmoid as `1/(1+exp(-z))` (inf-safe in float64). Validate `0 < lr <= 1` and `C >= 1`.

- [ ] **Step 6: Implement `nb1.py`** (Alg. 1): `select` → `scores = bank.predict(zeros(K), active)`, `p = explore_probs(scores, γ)`, `k = sample_index(p, rng)`, store `last_probs`; `update` → `bank.update(k, active, reward, 1 / last_probs[k])`.

- [ ] **Step 7: Run** `make test` → all pass.

- [ ] **Step 8: Update REPRODUCTION.md:** N7 note "uniform on [−0.5, 0.5); order per model→action→(W1, w2)"; add implementation note under NeuralBandit1: "forward/backward computed over the 12 active inputs; identical to the dense product because x ∈ {0,1} (verified by N4–N6 tests)".

- [ ] **Step 9: 🔖 Checkpoint** — files: the five `src/algorithms/original/*.py`, `tests/test_fidelity.py`, `requirements.txt`, `claude_instructions/REPRODUCTION.md`. Message:
```
feat(original): add NeuralBandit1 network bank and EXP3

- No-bias 1-hidden-layer sigmoid nets, U(-0.5,0.5) init, Eq. (1) update (N1–N13)
- Numba kernels over active binary inputs; finite-difference gradient test
- EXP3 with log-weights, Eqs. (2)–(3) (E1–E4)
- Pin numba
```

---

### Task 3: Run CLI, result saving, NB1 benchmark (PLAN task 3)

**Files:**
- Create: `src/algorithms/registry.py`, `src/simulate.py`, `src/results_io.py`, `src/metrics.py`, `experiments/run.py`, `tests/test_runner.py`, `tests/test_metrics.py`
- Modify: `pyproject.toml` (`include = ["src*", "experiments*"]`), `requirements.txt` (pyyaml, scipy pinned as a direct dep), `tests/test_fidelity.py` (P1, P3, P4), `README.md` (single-run command)

**Interfaces:**
- Consumes: `make_stream`, `load_covertype` (Task 1); `NeuralBandit1`, `Policy` (Task 2).
- Produces:
  - `registry.make_policy(name: str, dim: int, n_actions: int, rng, **hparams) -> Policy`; `registry.ALGOS: tuple[str, ...]` (Task 3: `("nb1",)`; Tasks 4–5 append). Unknown name or missing required hparam → `ValueError`.
  - `simulate.make_rngs(seed: int) -> tuple[Generator, Generator]` — `SeedSequence(seed).spawn(2)` → (env_rng, policy_rng); same env stream for every algo at a given seed.
  - `simulate.RunResult(rewards: uint8 (T,), actions: int8 (T,), seconds: float)`; `simulate.run_policy(policy, stream, T: int) -> RunResult`
  - `results_io.result_paths(results_dir: Path, env, algo, seed) -> tuple[Path, Path]` (`.npz`, `.json`); `save_run(results_dir, env, algo, seed, result, meta: dict) -> None` (write `*.tmp` then `os.replace`, npz first, json last); `run_exists(results_dir, env, algo, seed) -> bool` (json exists); `load_run(results_dir, env, algo, seed) -> tuple[RunResult, dict]`; `git_info() -> dict` (`commit`, `dirty`)
  - `metrics.OFFLINE_ACCURACY = 0.93`; `cumulative_regret(rewards, offline_accuracy=0.93) -> float64 (T,)`; `last_window_accuracy(rewards, window=100_000) -> float`; `mean_ci95(values) -> tuple[float, float]` (t-distribution half-width); `stabilization_time(rewards, drift_t: int, window: int = 50_000, tol: float = 0.02) -> int | None`
  - `experiments.run.RunSpec(env: str, algo: str, seed: int, T: int, hparams: dict, drift_period: int = 500_000)` (frozen); `execute_run(spec, results_dir: Path, data: CovertypeData | None = None) -> dict` (returns meta); CLI `python experiments/run.py --env {covertype,covertype_drift} --algo NAME --seed N --T N [--config YAML] [--param k=v ...] [--drift-period N] [--results-dir results]`. Hparams = `config["algos"][algo]` overridden by `--param` (values parsed with `yaml.safe_load`).
  - meta keys: `env, algo, seed, T, hparams, drift_period, start_index, git_commit, git_dirty, runtime_s, us_per_step, python, numpy, numba, created_utc`.

- [ ] **Step 1: Add deps** pyyaml (scipy already present via scikit-learn; keep its pin, now used directly). Regenerate `requirements.txt`. Update pyproject `include`. Re-run `make setup`.

- [ ] **Step 2: Write failing tests.** `tests/test_fidelity.py`:

```python
def test_P3_regret_vs_93pct_offline():
    """REPRODUCTION P3"""
    assert np.allclose(cumulative_regret(np.array([1, 0, 1], np.uint8)), [0.93 - 1, 1.86 - 1, 2.79 - 2])

def test_P4_last_100k_accuracy():
    """REPRODUCTION P4"""
    r = np.r_[np.zeros(50_000), np.ones(100_000)].astype(np.uint8)
    assert last_window_accuracy(r) == 1.0 and last_window_accuracy(r, 150_000) == pytest.approx(2 / 3)

def test_P4_window_longer_than_run():
    """REPRODUCTION P4 — smoke horizons (Review Focus 5)"""
    assert last_window_accuracy(np.array([1, 0, 1, 1], np.uint8)) == 0.75
```

`tests/test_metrics.py`: `mean_ci95([1,2,3])` == `(2.0, scipy.stats.t.ppf(0.975, 2) * 1 / sqrt(3))`; `stabilization_time` on synthetic rewards (accuracy 0.8 for 50k before drift at 100k, 0.0 for 20k after, then 0.8) returns a value in `[20_000, 70_000]` and returns `None` if accuracy never recovers.

`tests/test_runner.py`:
```python
def test_run_policy_shapes_and_determinism(tiny): # nb1 on tiny, T=500, seed 3 twice → identical rewards/actions, dtypes uint8/int8
def test_make_rngs_env_stream_independent_of_algo(): # make_rngs(7)[0] draws equal across two calls
def test_save_run_is_atomic_and_skippable(tmp_path):
    """Review Focus 4"""
    # save_run then run_exists True and load_run round-trips arrays + meta;
    # a leftover seed_0.npz.tmp alone → run_exists False; no *.tmp remains after save_run
def test_cli_writes_results_with_meta(tmp_path, covertype_data):  # @pytest.mark.data
    # subprocess: sys.executable experiments/run.py --env covertype --algo nb1 --seed 0 --T 2000
    #   --param hidden=5 --param lr=0.1 --results-dir tmp_path
    # → npz rewards.shape == (2000,), json has every meta key, git_commit is 40 hex chars
def test_make_policy_unknown_or_missing_hparam_raises():  # ValueError both cases
```

- [ ] **Step 3: Run** `make test` → new tests FAIL on imports.

- [ ] **Step 4: Implement** `metrics.py`, `simulate.py` (Python loop: `active, x = stream.context(t); a = policy.select(active, x); r = stream.reward(t, a); policy.update(active, x, a, r)`; timing with `time.perf_counter`), `results_io.py` (`git_info` via `git rev-parse HEAD` and `git status --porcelain`, read-only), `registry.py` (`nb1` requires `hidden`, `lr`; optional `gamma`), `experiments/run.py`.

- [ ] **Step 5: Run** `make test` → all pass.

- [ ] **Step 6: Benchmark NB1** (worst-case size):
Run: `.venv/bin/python experiments/run.py --env covertype --algo nb1 --seed 0 --T 100000 --param hidden=100 --param lr=0.1 --results-dir results/benchmarks`
Expected: finishes; `results/benchmarks/covertype/nb1/seed_0.json` has `us_per_step`. Report it at the checkpoint with the projection `us_per_step × 2.25e6 / 1e6` seconds per full run. If > 100 µs/step, stop and report before Task 4 (the loop may need to move into numba).

- [ ] **Step 7: 🔖 Checkpoint** — files: `src/algorithms/registry.py`, `src/simulate.py`, `src/results_io.py`, `src/metrics.py`, `experiments/run.py`, tests, `pyproject.toml`, `requirements.txt`, `README.md`. Include the benchmark number. Message:
```
feat(experiments): add run CLI with reproducible result saving

- run.py: --env/--algo/--seed/--T/--config/--param; saves npz + meta json
- Meta: config, seed, git commit/dirty, runtime, µs/step, lib versions
- Atomic writes; regret vs 93% offline and last-100k accuracy (P3, P4)
- NB1 benchmark: <X> µs/step (hidden=100, 100k steps); pin pyyaml, scipy
```

---

### Task 4: NB2 and NB3 (PLAN task 4)

**Files:**
- Create: `src/algorithms/original/nb2.py`, `src/algorithms/original/nb3.py`
- Modify: `src/algorithms/registry.py`, `tests/test_fidelity.py`, `claude_instructions/REPRODUCTION.md` (P2 decision)

**Interfaces:**
- Consumes: `MLPBank`, `Exp3`, `explore_probs`, `sample_index` (Task 2); registry (Task 3).
- Produces:
  - `nb2.MODEL_GRID: tuple[tuple[int, float], ...]` = `tuple(itertools.product((1, 5, 25, 50, 100), (0.01, 0.1, 1.0)))` (hidden-major, 15 entries)
  - `nb2.NeuralBandit2(dim, n_actions, rng, gamma=0.005, gamma_model=0.1, grid=MODEL_GRID)`; attrs `gamma`, `gamma_model`, `bank`, `exp3`, `last_model: int`, `last_probs`
  - `nb3.NeuralBandit3(dim, n_actions, rng, gamma=0.005, gamma_model=0.1, grid=MODEL_GRID)`; attrs `gamma`, `gamma_model`, `bank`, `exp3s: list[Exp3]` (len K), `last_models: np.ndarray[int64] (K,)`, `last_probs`
  - registry names `nb2`, `nb3` (no required hparams).

- [ ] **Step 1: Write failing tests** (append to `tests/test_fidelity.py`):

```python
def test_E4_E5_grid_and_gamma_model_defaults():
    """REPRODUCTION E4, E5"""
    assert len(MODEL_GRID) == 15 and set(MODEL_GRID) == {(h, l) for h in (1, 5, 25, 50, 100) for l in (0.01, 0.1, 1.0)}
    for cls in (NeuralBandit2, NeuralBandit3):
        p = cls(6, 3, np.random.default_rng(0))
        assert p.gamma == 0.005 and p.gamma_model == 0.1 and p.bank.n_models == 15

def test_B2_1_chosen_model_picks_action():
    """REPRODUCTION B2-1 — with γ=0 the action is the argmax of the EXP3-chosen model"""
    rng = np.random.default_rng(1); p = NeuralBandit2(6, 3, rng, gamma=0.0); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    for _ in range(50):
        a = p.select(act, x)
        assert a == int(np.argmax(p.bank.predict(np.full(3, p.last_model), act)))
        p.update(act, x, a, 1.0)

def test_B2_2_B3_5_played_net_updated_in_every_model():
    """REPRODUCTION B2-2, B3-5"""
    for cls in (NeuralBandit2, NeuralBandit3):
        rng = np.random.default_rng(2); p = cls(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
        before = [[p.bank.get_weights(m, k)[1] for k in range(3)] for m in range(15)]
        a = p.select(act, x); p.update(act, x, a, 1.0)
        for m in range(15):
            for k in range(3):
                assert (not np.allclose(p.bank.get_weights(m, k)[1], before[m][k])) == (k == a)

def test_B2_3_importance_weight_is_actual_play_probability():
    """REPRODUCTION B2-3 — every model uses 1/P_t(k̃) of the acting model"""
    rng = np.random.default_rng(3); p = NeuralBandit2(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    a = p.select(act, x); ref = copy.deepcopy(p.bank)
    ref.update(a, act, 1.0, 1.0 / p.last_probs[a]); p.update(act, x, a, 1.0)
    for m in range(15):
        assert np.allclose(p.bank.get_weights(m, a)[0], ref.get_weights(m, a)[0])

def test_B2_4_exp3_receives_observed_reward():
    """REPRODUCTION B2-4 — Eq. (3) with y ∈ {0,1}"""
    rng = np.random.default_rng(4); p = NeuralBandit2(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    a = p.select(act, x); m = p.last_model; P = p.exp3.probs()[m]; lw = p.exp3.log_weights.copy()
    p.update(act, x, a, 1.0)
    expected = lw.copy(); expected[m] += 0.1 * 1.0 / (P * 15)
    assert np.allclose(p.exp3.log_weights, expected)

def test_B3_1_B3_4_one_exp3_per_action():
    """REPRODUCTION B3-1, B3-4"""
    p = NeuralBandit3(6, 7, np.random.default_rng(5))
    assert len(p.exp3s) == 7 and all(e.gamma == 0.1 and len(e.log_weights) == 15 for e in p.exp3s)

def test_B3_2_B3_3_action_scored_by_its_drawn_model():
    """REPRODUCTION B3-2, B3-3"""
    rng = np.random.default_rng(6); p = NeuralBandit3(6, 3, rng, gamma=0.0); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    for _ in range(50):
        a = p.select(act, x)
        s = p.bank.predict(p.last_models, act)
        assert a == int(np.argmax(s)) and np.allclose(p.last_probs, explore_probs(s, 0.0))
        p.update(act, x, a, 0.0)

def test_B3_6_only_played_action_exp3_updated():
    """REPRODUCTION B3-6"""
    rng = np.random.default_rng(7); p = NeuralBandit3(6, 3, rng); x = bin_x(rng); act = np.flatnonzero(x).astype(np.int32)
    a = p.select(act, x); before = [e.log_weights.copy() for e in p.exp3s]
    p.update(act, x, a, 1.0)
    for k, e in enumerate(p.exp3s):
        assert (not np.allclose(e.log_weights, before[k])) == (k == a)
```

Plus non-ID learning sanity tests: NB2 and NB3 on the 2-action toy problem from Task 2 reach ≥ 0.9 mean reward over steps 8000–10000.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_fidelity.py -q -k "B2 or B3 or E4"` → FAIL on imports.

- [ ] **Step 3: Implement `nb2.py`** (Alg. 2): `select`: `m = exp3.draw()`; `s = bank.predict(np.full(K, m), active)`; `p = explore_probs(s, γ)`; `k = sample_index(p, rng)`; store `last_model`, `last_probs`. `update`: `bank.update(k, active, r, 1 / last_probs[k])` (B2-2, B2-3) then `exp3.update(last_model, r)` (B2-4).

- [ ] **Step 4: Implement `nb3.py`** (Alg. 3): `select`: `last_models[k] = exp3s[k].draw()` for each k; `s = bank.predict(last_models, active)`; mix and sample as NB2. `update`: bank update as NB2; `exp3s[k̃].update(last_models[k̃], r)` only (B3-6). Register both in the registry.

- [ ] **Step 5: Run** `make test` → all pass.

- [ ] **Step 6: Benchmark NB2 and NB3** with `experiments/run.py --algo nb2|nb3 --env covertype --seed 0 --T 100000 --results-dir results/benchmarks`. Compute wall-clock estimate for the full study: `W = Σ_algo us_per_step × 2.25e6 × seeds × 2 envs / 1e6 / 3600 / 9 workers` hours, using max(NB2, NB3) as a stand-in for each of the 4 baselines (re-checked in Task 5). **Rule:** 10 seeds if `W ≤ 24 h`, else 5 seeds and add ❌ row to REPRODUCTION.md Deviations: "P2: 5 runs instead of 10 — runtime (W h at 10 seeds)". Record the measured µs/step and decision under P2 either way.

- [ ] **Step 7: 🔖 Checkpoint** — files: `nb2.py`, `nb3.py`, `registry.py`, `tests/test_fidelity.py`, `claude_instructions/REPRODUCTION.md`. Message:
```
feat(original): add NeuralBandit2 and NeuralBandit3 committees

- 15-model grid hidden{1,5,25,50,100} x lr{0.01,0.1,1} (E5)
- NB2: one EXP3 over models; NB3: one EXP3 per action (B2-*, B3-*)
- Played net updated in every model with acting-model 1/P (B2-3 ⚠️)
- Benchmark: NB2 <X> µs/step, NB3 <Y> µs/step → <10|5> seeds (P2)
```

---

### Task 5A: Baselines (PLAN task 5, part 1)

**Files:**
- Create: `src/algorithms/original/{random,banditron,linucb,cts}.py`
- Modify: `src/algorithms/registry.py`, `tests/test_fidelity.py`, `claude_instructions/REPRODUCTION.md` (BL4–BL6)

**Interfaces:**
- Consumes: `explore_probs`, `sample_index`, registry.
- Produces:
  - `RandomPolicy(n_actions, rng)` — uniform `rng.integers(K)`
  - `Banditron(dim, n_actions, gamma, rng)` — attrs `W` (K, dim) zeros, `last_best`, `last_probs` (Kakade et al. 2008)
  - `LinUCB(dim, n_actions, alpha)` — attrs `A_inv` (K, d, d) = I, `b` (K, d) = 0; `scores(x) -> np.ndarray (K,)` (Li et al. 2010, Alg. 1, disjoint)
  - `ContextualTS(dim, n_actions, v, rng)` — attrs `B_inv` (K, d, d) = I, `f` (K, d) = 0; `mean(k) -> np.ndarray (d,)`; `sample_scores(x) -> np.ndarray (K,)` (Agrawal & Goyal 2013)
  - registry: `random` (no hparams), `banditron` (`gamma` required), `linucb` (`alpha` required), `cts` (`v` required)

- [ ] **Step 1: Write failing tests:**

```python
def test_BL1_BL2_baselines_registered():
    """REPRODUCTION BL1, BL2"""
    assert {"random", "banditron", "linucb", "cts"} <= set(ALGOS)

def test_BL6_banditron_update_exact():
    """REPRODUCTION BL6 — Kakade et al. 2008: W += x ⊗ (1[y=ỹ]·e_ỹ/P(ỹ) − e_ŷ)"""
    b = Banditron(2, 3, 0.3, np.random.default_rng(0)); x = np.array([1.0, 0.0]); act = np.array([0], np.int32)
    a = b.select(act, x); P = b.last_probs[a]; assert b.last_best == 0
    b.update(act, x, a, 1.0)
    expected = np.zeros((3, 2)); expected[a] += x / P; expected[0] -= x
    assert np.allclose(b.W, expected)

def test_BL4_linucb_matches_closed_form():
    """REPRODUCTION BL4 — disjoint LinUCB, A_k = I + Σ x xᵀ (Sherman–Morrison exact)"""
    rng = np.random.default_rng(1); p = LinUCB(5, 3, alpha=0.7); xs = rng.random((20, 5)); rs = rng.integers(0, 2, 20)
    for x, r in zip(xs, rs): p.update(None, x, 1, float(r))
    A = np.eye(5) + xs.T @ xs; theta = np.linalg.solve(A, xs.T @ rs)
    x = rng.random(5)
    assert np.allclose(p.scores(x)[1], theta @ x + 0.7 * np.sqrt(x @ np.linalg.solve(A, x)))
    assert np.allclose(p.scores(x)[0], 0.7 * np.sqrt(x @ x))

def test_BL5_cts_score_distribution():
    """REPRODUCTION BL5 — score_k ~ N(xᵀμ̂_k, v² xᵀB_k⁻¹x)"""
    rng = np.random.default_rng(2); p = ContextualTS(4, 2, v=0.5, rng=rng); xs = rng.random((10, 4))
    for x in xs: p.update(None, x, 0, 1.0)
    x = rng.random(4); B = np.eye(4) + xs.T @ xs
    draws = np.array([p.sample_scores(x)[0] for _ in range(20_000)])
    assert np.allclose(p.mean(0), np.linalg.solve(B, xs.sum(0)))
    assert draws.mean() == pytest.approx(x @ p.mean(0), abs=0.01)
    assert draws.var() == pytest.approx(0.25 * x @ np.linalg.solve(B, x), rel=0.05)
```

Plus a non-ID test: each baseline on the 2-action toy problem (dense x) runs 2000 steps and returns valid actions; Banditron, LinUCB, CTS reach ≥ 0.9 mean reward over the last 500.

- [ ] **Step 2: Run** `-k BL` → FAIL on imports.

- [ ] **Step 3: Implement** the four classes. LinUCB/CTS: Sherman–Morrison update of the played arm's inverse; NumPy vectorised over arms (`np.einsum`); ties → lowest index. CTS samples each arm's **score** from its exact marginal (one normal draw per arm, `rng.standard_normal(K)`), equivalent in distribution to sampling μ̃_k because only xᵀμ̃_k enters the argmax. Features: the 94 binary features as-is (the one-hot groups already contain a constant direction; no extra bias). Banditron prediction `ŷ = argmax W x`, probabilities via `explore_probs(W @ x, γ)`.

- [ ] **Step 4: Run** `make test` → all pass. Benchmark `linucb` and `cts` at 100k steps as in Task 4 Step 6; recompute `W`; if the 10-vs-5 seed decision flips, update P2 and report.

- [ ] **Step 5: Update REPRODUCTION.md** — add rows: BL4 ⚠️ "LinUCB/CTS as disjoint per-arm models on the 94 binary features (= Li et al./Agrawal–Goyal with block contexts e_k ⊗ x); no extra bias term"; BL5 ⚠️ "CTS samples each arm's score from N(xᵀμ̂_k, v²xᵀB_k⁻¹x) — identical action distribution, O(d²) per arm"; BL6 ✅ "Banditron W init 0, update per Kakade et al. 2008 Alg. 1". Record the Banditron-γ decision (from the "Decision needed" section) under BL3.

- [ ] **Step 6: 🔖 Checkpoint** — ask the user to confirm the Banditron γ decision. Files: four baseline modules, `registry.py`, `tests/test_fidelity.py`, `claude_instructions/REPRODUCTION.md`. Message:
```
feat(original): add Random, Banditron, LinUCB and CTS baselines

- Banditron per Kakade et al. 2008 (BL6); disjoint LinUCB (BL4)
- Contextual TS with exact per-arm score sampling (BL5)
- Benchmarks: LinUCB <X> µs/step, CTS <Y> µs/step
```

### Task 5B: Baseline hyperparameter grid (PLAN task 5, part 2)

**Files:**
- Create: `experiments/tune_baselines.py`, `experiments/configs/reproduction.yaml`
- Modify: `tests/test_runner.py`, `claude_instructions/REPRODUCTION.md` (BL3 values)

**Interfaces:**
- Consumes: `execute_run`, `RunSpec`, `load_run`, `metrics`.
- Produces: `tune_baselines.GRID = {"linucb": {"alpha": [0.05, 0.1, 0.25, 0.5, 1.0]}, "cts": {"v": [0.01, 0.05, 0.1, 0.25, 0.5]}}`, `TUNING_SEEDS = (1000, 1001, 1002)`, `TUNING_T = 100_000`; `select_best(scores: dict[float, list[float]]) -> float` (max mean total reward; ties → smaller value). Writes `results/tuning/<algo>.json` and prints a table. `experiments/configs/reproduction.yaml`:

```yaml
T: 2250000
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # or [0..4] per the Task 4 P2 decision
envs: [covertype, covertype_drift]
drift_period: 500000
algos:
  random: {}
  banditron: {gamma: 0.005}
  linucb: {alpha: <tuned>}
  cts: {v: <tuned>}
  nb2: {gamma: 0.005, gamma_model: 0.1}
  nb3: {gamma: 0.005, gamma_model: 0.1}
smoke: {T: 20000, seeds: [0, 1], drift_period: 5000, results_dir: results/smoke}
```

- [ ] **Step 1: Failing test** in `tests/test_runner.py`: `select_best({0.1: [5, 7], 0.5: [6, 6], 1.0: [1, 2]}) == 0.1`; and the tuning seeds are disjoint from `range(10)`.
- [ ] **Step 2: Run** → FAIL; **implement** `tune_baselines.py` (runs on stationary `covertype`, held-out seeds, parallel with `ProcessPoolExecutor`, results under `results/tuning/`); **run** tests → PASS.
- [ ] **Step 3: Run the grid:** `.venv/bin/python experiments/tune_baselines.py` (≈ 30 runs × 100k steps). Expected: prints a table of mean reward per value and the chosen value per algo.
- [ ] **Step 4: Write `reproduction.yaml`** with the chosen values and seeds; fill BL3 in REPRODUCTION.md with the grid, seeds, criterion, the mean-reward table and the chosen values.
- [ ] **Step 5: 🔖 Checkpoint** — files: `experiments/tune_baselines.py`, `experiments/configs/reproduction.yaml`, `tests/test_runner.py`, `claude_instructions/REPRODUCTION.md`. Message:
```
exp(baselines): tune LinUCB alpha and CTS v on held-out seeds

- 100k-step stationary runs, seeds 1000–1002, max mean reward (BL3 ⚠️)
- Chosen: alpha=<a>, v=<v>; Banditron gamma=0.005 per paper §5
- Add experiments/configs/reproduction.yaml
```

---

### Task 6: `make reproduce`, reproduction check, launch full runs (PLAN task 6)

**Files:**
- Create: `experiments/launch_reproduction.py`, `experiments/check_reproduction.py`, `tests/test_check_reproduction.py`
- Modify: `Makefile` (`reproduce`), `tests/test_runner.py`, `README.md`, `claude_instructions/REPRODUCTION.md` (targets pointer)

**Interfaces:**
- Consumes: `RunSpec`, `execute_run`, `run_exists`, `load_run`, all metrics, `reproduction.yaml`.
- Produces:
  - `launch_reproduction.plan_runs(config: dict, smoke: bool) -> tuple[Path, list[RunSpec]]` — returns the results dir (`results` or `config["smoke"]["results_dir"]`) and specs for envs × algos × seeds, slowest algos first (nb2, nb3, cts, linucb, banditron, random). CLI `--config PATH [--smoke] [--workers N]`; `--smoke` also on when env `SMOKE=1`; skips specs where `run_exists`; `ProcessPoolExecutor(workers default os.cpu_count() - 1)` with `NUMBA_NUM_THREADS=1`; one log line per finished run to stdout.
  - `check_reproduction.ACCURACY_TARGETS = {"nb2": 0.76, "nb3": 0.73, "cts": 0.73, "linucb": 0.72, "banditron": 0.57}`, `ACCURACY_TOL = 0.03`; `REGRET_TARGETS = {("covertype","random"): 2.0e6, ("covertype","banditron"): 0.95e6, ("covertype_drift","linucb"): 1.5e6, ("covertype_drift","cts"): 1.5e6, ("covertype_drift","banditron"): 1.05e6, ("covertype_drift","nb2"): 0.75e6, ("covertype_drift","nb3"): 0.65e6}` (±20%, eyeballed) and `REGRET_RANGE = (0.45e6, 0.55e6)` for stationary linucb/cts/nb2/nb3 (widened ±10%).
  - `evaluate(curves: dict[tuple[str, str], np.ndarray], drift_period: int) -> dict` where `curves[(env, algo)]` is a (seeds, T) uint8 reward array; returns `{"accuracy": ..., "regret": ..., "claims": {"a": bool, ..., "f": bool}, "details": ...}`. All time points scale with `drift_period` (P = 500k in the real study) so the synthetic test can use P = 500. Claims at final step T unless stated: (a) stationary: NB2 lowest mean regret at T **and** at P/2 (= 250k); (b) stationary: Banditron regret > LinUCB, CTS, NB2, NB3; (c) drift: LinUCB and CTS below Banditron at t = P and above it at T; (d) drift: NB2 and NB3 below Banditron; (e) drift: NB3 below NB2; (f) drift: for NB2 and NB3, every drift's seed-mean `stabilization_time(window=P // 10, tol=0.02)` is ≤ 0.7·P (= 350k) and not `None`.
  - CLI `--config PATH [--smoke]` → writes `<results_dir>/reproduction_report.md` and `.json` (mean ± 95% CI per metric, target, pass/fail; smoke mode marks targets "n/a (smoke)").

- [ ] **Step 1: Failing tests.** `tests/test_runner.py`:
```python
def test_smoke_plan_uses_separate_results_dir():
    """Review Focus 4 & 5"""
    cfg = yaml.safe_load(Path("experiments/configs/reproduction.yaml").read_text())
    d, specs = plan_runs(cfg, smoke=True)
    assert d == Path("results/smoke") and {s.T for s in specs} == {20_000} and {s.drift_period for s in specs} == {5_000}
    d, specs = plan_runs(cfg, smoke=False)
    assert d == Path("results") and len(specs) == 2 * 6 * len(cfg["seeds"]) and specs[0].algo == "nb2"

def test_P1_P2_config_horizon_and_seeds():
    """REPRODUCTION P1, P2"""
    cfg = yaml.safe_load(Path("experiments/configs/reproduction.yaml").read_text())
    assert cfg["T"] == 2_250_000 and cfg["drift_period"] == 500_000 and len(cfg["seeds"]) in (10, 5)
```
(`test_P1_P2_…` goes in `tests/test_fidelity.py`.) `tests/test_check_reproduction.py`: build synthetic `curves` (T = 1,500 with drift_period = 500, 3 seeds, Bernoulli rewards with per-algo rates chosen so every claim holds) → all claims True; flip NB3/NB2 rates → claim (e) False; NB2 never recovering after a drift → (f) False.

- [ ] **Step 2: Run** → FAIL; **implement** both scripts; Makefile:
```make
reproduce:
	$(BIN)/python experiments/launch_reproduction.py --config experiments/configs/reproduction.yaml
	$(BIN)/python experiments/check_reproduction.py --config experiments/configs/reproduction.yaml
```
(`SMOKE` is already exported by the Makefile.) **Run** `make test` → PASS.

- [ ] **Step 3: Smoke end-to-end:** `SMOKE=1 make reproduce` → `results/smoke/reproduction_report.md` exists with all 6 algos × 2 envs and targets marked n/a; rerunning prints "skipped" for all 24 runs.

- [ ] **Step 4: Launch the full study in the background:** `mkdir -p results/logs && nohup make reproduce > results/logs/reproduce.log 2>&1 &` (Bash `run_in_background`). Tell the user how to monitor: `tail -f results/logs/reproduce.log`, progress `ls results/covertype*/*/seed_*.json | wc -l` vs expected `2 × 6 × len(seeds)`, and the projected wall time `W`.

- [ ] **Step 5: Update README** (`make reproduce`, `SMOKE=1`, monitoring) and REPRODUCTION.md "Targets" section pointing to `check_reproduction.py` constants and the regret tolerance choice (±20% / range ±10%, because Figure 1 values are eyeballed).

- [ ] **Step 6: 🔖 Checkpoint** — runs started (report PID and log path). Files: `experiments/launch_reproduction.py`, `experiments/check_reproduction.py`, tests, `Makefile`, `README.md`, `claude_instructions/REPRODUCTION.md`. Message:
```
exp(reproduce): add parallel launcher and reproduction check

- make reproduce: resumable launcher (envs x algos x seeds) + report
- check_reproduction: accuracy ±3 pts, Fig. 1 regret, claims (a)–(f)
- SMOKE=1 writes to results/smoke with T=20k, drift every 5k
- Full 2.25M-step runs launched in background (results/logs/reproduce.log)
```

Task 12 (later) reads the finished report; do not iterate on the reproduction beyond the top ⚠️ alternative (PLAN §3.4 timebox).
