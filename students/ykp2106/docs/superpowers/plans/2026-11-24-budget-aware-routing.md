# Budget-Aware NeuralBandit Routing (PLAN tasks 7–11) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **`claude_instructions/CLAUDE.md` overrides any skill:** never run `git commit`/`push`/`reset`/`rebase`/`add`; every task ends at a 🔖 checkpoint where the controller stops and waits for the user. Commit messages at checkpoints are written in plain language.

**Goal:** Replay RouterBench to route each question to one of three LLMs, comparing a cost-aware NeuralBandit with an online budget controller against the original NeuralBandit, single-LLM, fixed-λ, cost-aware LinUCB/TS, Random and Oracle baselines — headline: accuracy vs. cost at three budgets, plus ablations and a category-shift stream.

**Architecture:** `src/envs/routerbench_data.py` downloads the pinned 0-shot pickle, loads it through a restricted unpickler, cleans it and caches plain arrays. `src/envs/routerbench_features.py` embeds prompts with MiniLM, reduces to 32 PCA dims and **binarizes** them with the paper's 5-bin equal-frequency encoding plus a category one-hot (user decision), so the frozen `MLPBank` takes them unchanged. `src/envs/routerbench.py` is a single-pass replay stream (i.i.d. or shift) exposing correctness and cost of the played arm. `src/algorithms/extension/` composes the frozen `original/` building blocks (MLPBank, Exp3, explore_probs, update_predicted_arm, LinUCB, ContextualTS) with a cost estimator and a dual-ascent budget controller. `experiments/` gets a routing runner, launcher (same pattern as the reproduction), summary report and ablation configs.

**Tech Stack:** Python 3.11, NumPy, Numba (via original/), scikit-learn (PCA), pandas (unpickling only), sentence-transformers + torch CPU (MiniLM), huggingface_hub, PyYAML, matplotlib, pytest.

**Spec:** `claude_instructions/PLAN.md` §4 (4.1–4.5), §5, §7 tasks 7–11; `claude_instructions/CLAUDE.md`. User decision (2026-11-24): routing contexts are **binarized** (32 PCA dims × 5 equal-frequency bins + category one-hot); `original/` is not modified. Extension design decisions are logged in a new `claude_instructions/EXTENSION.md` (✅ specified by PLAN / ⚠️ our choice), mirroring REPRODUCTION.md.

## Global Constraints

- Python **3.11**, `.venv/`, macOS arm64 + Linux, CPU only. `requirements.txt` exact `==` pins regenerated with `.venv/bin/pip freeze --exclude-editable > requirements.txt`; name every new dependency at the checkpoint.
- **No live LLM API calls** — RouterBench replay only (CLAUDE.md rule 3).
- **The extension imports `src/algorithms/original/` and `src/envs/covertype.py`; it never edits them** (rule 2). The golden test `test_D2_D9_golden_seed0_nb2_prefix` must keep passing.
- Seeds via `simulate.make_rngs(seed)` → (env_rng, policy_rng): the **same prompt order for every method within a seed**. No global RNG.
- Downloads are pinned: dataset revision + file SHA-256; MiniLM model revision. A mismatch raises.
- **Pickle safety:** the RouterBench pickle is untrusted input. Before loading, list its globals with `pickletools` (no execution); load only through a restricted unpickler that allows `pandas.*`, `numpy.*` and a fixed set of harmless builtins; convert once to `.npz` + `.jsonl`; never unpickle again.
- Every run saves config, seed, git commit/dirty, versions; results under `results/routing/…` (gitignored). Notebooks read only `results/` (rule 5) and are saved with outputs cleared.
- Every design choice the PLAN leaves open gets a row in `claude_instructions/EXTENSION.md` with ✅/⚠️ and a one-line reason; tests for those choices are named `test_X<n>_…` with docstring starting `EXTENSION X<n>`.
- Never tune toward a desired result; tuning only on held-out seeds 1000–1002 with the criterion written below.

## Review Focus

1. **Costs before any observation** — at t = 0 no arm cost has been seen; normalized cost estimates must be 0 (optimistic), never NaN or a division by zero, and the controller must not move λ on a NaN. Pinned by `test_X5_cost_estimator_unseen_arms_are_zero` (Task 9A).
2. **Unreachable budgets** — if B is below the cheapest arm's mean cost, λ must saturate at `lambda_max` (not grow without bound) and the policy should then mostly pick the cheapest arm; if B is above the most expensive, λ stays at 0. Pinned by `test_X6_controller_saturates_and_floors` and `test_X6_unreachable_budget_prefers_cheapest` (Task 9A/9B).
3. **Prompts no model answers correctly** — the Oracle then picks the cheapest arm; scalarized regret stays defined. Pinned by `test_X7_oracle_cheapest_correct_else_cheapest` (Task 9A).
4. **Dirty data** — continuous scores (MT-Bench, MBPP), NaN costs or scores, odd prompt encodings. Cleaning binarizes ≥ 0.5, drops NaN rows, parses `str(list)` prompts, and reports every count. Pinned by `test_X2_clean_binarizes_and_drops_nan` and `test_X2_prompt_text_parses_list_strings` (Task 7A).
5. **Single-pass horizon & shift composition** — a stream has exactly n steps (t ≥ n raises), each prompt appears once, and the shift stream's halves have the stated group mix. Pinned by `test_X9_iid_is_permutation_single_pass` and `test_X10_shift_halves_have_target_mix` (Task 8).

---

## File Structure

```
src/envs/routerbench_data.py        # pinned download, pickle scan + restricted load, cleaning, cached arrays
src/envs/routerbench_features.py    # MiniLM embeddings (cached), PCA→32, [0,1] scaling, binarized context
src/envs/routerbench_select.py      # per-model summary, trio evaluation and ranking (arm selection)
src/envs/routerbench.py             # RoutingStream (iid / shift), budget_target
src/algorithms/extension/costs.py           # CostEstimator
src/algorithms/extension/budget_controller.py  # BudgetController, FixedLambda
src/algorithms/extension/cost_aware.py      # CostAwareNeuralBandit (nb1/nb2/nb3 bases)
src/algorithms/extension/linear.py          # CostAwareLinear (LinUCB / linear TS)
src/algorithms/extension/single_llm.py      # AlwaysArm
src/algorithms/extension/oracle.py          # oracle_choice
src/algorithms/extension/registry.py        # make_routing_policy
src/simulate_routing.py             # RoutingResult, run_routing
src/routing_metrics.py              # accuracy, cost, budget %, rolling accuracy, scalarized regret
experiments/select_arms.py          # writes results/routerbench/{model_summary,arm_selection}.json
experiments/run_routing.py          # RoutingSpec, execute_routing_run, CLI
experiments/launch_extension.py     # parallel launcher (resume, smoke, failure-tolerant)
experiments/tune_extension.py       # η and α/v on held-out seeds
experiments/summarize_extension.py  # results/routing/summary.md (+ .json)
experiments/configs/extension.yaml           # main study
experiments/configs/extension_ablations.yaml # ablations + shift
notebooks/01_routerbench_eda.ipynb  # displays results/routerbench/*.json (no logic)
claude_instructions/EXTENSION.md    # X-rows: extension design decisions
tests/test_routerbench_data.py  tests/test_routerbench_features.py  tests/test_routing_env.py
tests/test_extension.py  tests/test_routing_runner.py
```

---

### Task 7A: RouterBench download, safe load, cleaning (PLAN task 7, part 1)

**Files:** Create `src/envs/routerbench_data.py`, `tests/test_routerbench_data.py`, `claude_instructions/EXTENSION.md`. Modify `requirements.txt` (pandas, huggingface_hub), `pyproject.toml` (marker `routerbench`), `Makefile` (`data-routerbench`), `.gitignore` if needed, `README.md`.

**Interfaces — Produces:**
- Constants `REPO_ID = "withmartian/routerbench"`, `FILENAME = "routerbench_0shot.pkl"`, `REVISION: str` and `SHA256: str` (pinned in Step 4), `ALLOWED_PICKLE_MODULES = ("pandas", "numpy", "copyreg", "_codecs", "datetime", "collections")`, `ALLOWED_BUILTINS = {"list","dict","tuple","set","frozenset","slice","range","int","float","complex","str","bytes","bytearray","bool","object"}`, `MIN_CATEGORY_SIZE = 50`, `BINARIZE_AT = 0.5`.
- `download_routerbench(data_dir: Path = Path("data")) -> Path` → `data/raw/routerbench/routerbench_0shot.pkl` via `huggingface_hub.hf_hub_download(repo_type="dataset", revision=REVISION)`; verifies SHA-256; raises `ValueError` on mismatch.
- `scan_pickle_globals(path: Path) -> set[str]` — `module.name` strings from `GLOBAL`/`STACK_GLOBAL` opcodes via `pickletools.genops` (for `STACK_GLOBAL`, the two most recent string pushes); never executes.
- `safe_load_pickle(path: Path) -> pandas.DataFrame` — `pickle.Unpickler` subclass whose `find_class` allows a module only if it equals or starts with an `ALLOWED_PICKLE_MODULES` entry + ".", or `builtins` with a name in `ALLOWED_BUILTINS`; anything else → `pickle.UnpicklingError` naming the global.
- `prompt_text(raw: str) -> str` — if `raw` parses with `ast.literal_eval` to a list, join its items (strings as-is; dicts by their `"content"` value) with `"\n"`; otherwise return `raw`.
- `category_of(eval_name: str) -> str` — `re.split(r"[-.]", eval_name)[0].lower()` (benchmark family; verified in Step 6).
- `is_english(text: str) -> bool` — share of ASCII characters among non-whitespace ≥ 0.95.
- `@dataclass(frozen=True) RouterBenchData(sample_ids: tuple[str, ...], prompts: tuple[str, ...], category: np.ndarray (int16, n), category_names: tuple[str, ...], models: tuple[str, ...], correct: np.ndarray (uint8, n×M), cost: np.ndarray (float64, n×M))`
- `clean_routerbench(df: pandas.DataFrame) -> tuple[RouterBenchData, dict]` — models = columns `c` such that `f"{c}|total_cost"` exists; drop rows with any NaN score or cost among models (count); binarize scores `>= BINARIZE_AT` (count of non-binary values); drop non-English prompts (count); drop categories with < `MIN_CATEGORY_SIZE` rows (names + counts); report dict keys `n_raw, n_nan_dropped, n_nonbinary_scores, n_non_english_dropped, categories_dropped, n_final, per_category_counts`.
- `load_routerbench(data_dir: Path = Path("data")) -> RouterBenchData` — on first call: download → scan (log globals) → safe load → clean → atomically write `data/processed/routerbench.npz`, `routerbench_prompts.jsonl` (one `{"sample_id", "prompt"}` per line), `routerbench_clean_report.json`; later calls read only those files.

- [ ] **Step 1: Failing tests** (synthetic frames; no download):
```python
def _frame():
    return pd.DataFrame({
        "sample_id": ["mmlu-a.val.0", "mmlu-a.val.1", "gsm8k.test.0", "mtbench.0", "mmlu-a.val.2"],
        "prompt": ["['What is 2+2?']", "plain text", "['Q', 'A']", "[{'role': 'user', 'content': 'Hi'}]", "日本語の質問です"],
        "eval_name": ["mmlu-a", "mmlu-a", "gsm8k", "mtbench", "mmlu-a"],
        "m1": [1.0, 0.0, 0.7, 0.4, 1.0], "m1|total_cost": [1e-4, 1e-4, 2e-4, np.nan, 1e-4],
        "m1|model_response": ["x"] * 5,
        "m2": [0.0, 1.0, 1.0, 0.9, 0.0], "m2|total_cost": [3e-3] * 5, "m2|model_response": ["y"] * 5,
        "oracle_model_to_route_to": ["m1"] * 5})

def test_X2_clean_binarizes_and_drops_nan(monkeypatch):
    """EXTENSION X2 — binarize ≥ 0.5, drop NaN-cost rows, drop non-English, report counts"""
    monkeypatch.setattr(rbd, "MIN_CATEGORY_SIZE", 1)
    data, rep = rbd.clean_routerbench(_frame())
    assert data.models == ("m1", "m2")
    assert rep["n_raw"] == 5 and rep["n_nan_dropped"] == 1 and rep["n_non_english_dropped"] == 1
    assert rep["n_nonbinary_scores"] == 1  # only 0.7 (gsm8k, m1); counted after the NaN-row drop
    assert data.correct.tolist() == [[1, 0], [0, 1], [1, 1]] and data.correct.dtype == np.uint8
    assert data.category_names == ("gsm8k", "mmlu") and rep["n_final"] == 3

def test_X2_prompt_text_parses_list_strings():
    """EXTENSION X2"""
    assert rbd.prompt_text("['Q', 'A']") == "Q\nA"
    assert rbd.prompt_text("[{'role': 'user', 'content': 'Hi'}]") == "Hi"
    assert rbd.prompt_text("not a list [") == "not a list ["

def test_X3_small_categories_dropped():
    """EXTENSION X3 — PLAN 4.1: keep categories with ≥ 50 prompts"""
    _, rep = rbd.clean_routerbench(_frame())  # default MIN_CATEGORY_SIZE = 50 drops everything here
    assert rep["n_final"] == 0 and set(rep["categories_dropped"]) == {"mmlu", "gsm8k"}

def test_X1_restricted_unpickler_blocks_unsafe_globals(tmp_path):
    """EXTENSION X1 — pickle safety"""
    import os
    class Evil:
        def __reduce__(self): return (os.system, ("echo pwned",))
    p = tmp_path / "evil.pkl"; p.write_bytes(pickle.dumps(Evil()))
    assert any(g.endswith("system") for g in rbd.scan_pickle_globals(p))
    with pytest.raises(pickle.UnpicklingError):
        rbd.safe_load_pickle(p)
    ok = tmp_path / "ok.pkl"; _frame().to_pickle(ok)
    assert rbd.safe_load_pickle(ok).shape == (5, 10)
```
Order of operations in `clean_routerbench` (the test pins it): drop NaN rows → count and binarize non-binary scores → drop non-English → drop small categories → sort `category_names` alphabetically.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_routerbench_data.py -q` → FAIL (import). Record RED.
- [ ] **Step 3: Implement** the module (pandas imported only inside `safe_load_pickle`/`clean_routerbench`). Add pandas + huggingface_hub; regenerate `requirements.txt`. Run tests → PASS.
- [ ] **Step 4: Pin and download** (the controller asks the user to approve this ~100 MB download first): resolve `HfApi().dataset_info(REPO_ID).sha` → `REVISION`; download; compute SHA-256 → `SHA256`; write both constants into the module. Run `scan_pickle_globals` and paste the full globals list into the report; if any global falls outside the allowlist, **stop and report BLOCKED** with the list (do not widen the allowlist without the user).
- [ ] **Step 5: Real-data tests** (marker `routerbench`): `test_X4_real_data_loads` — 11 models, `n_final` > 30,000, every category ≥ 50 rows, correct ∈ {0,1}, cost > 0, prompts non-empty; `load_routerbench()` twice returns equal arrays (second call reads the cache).
- [ ] **Step 6: Inspect** — print models, `eval_name` → `category_of` mapping counts, and the clean report; write `EXTENSION.md` with header (same legend as REPRODUCTION.md) and rows: **X1** ⚠️ pickle safety (scan + allowlist, globals found), **X2** ✅/⚠️ cleaning (binarize ≥ 0.5 per PLAN; NaN rows dropped; counts), **X3** ✅ category ≥ 50, **X4** ⚠️ category = benchmark family via `category_of` (mapping table), **X4b** ⚠️ non-English heuristic (ASCII ≥ 0.95; rows dropped). Add `make data-routerbench`; README line.
- [ ] **Step 7: 🔖 Checkpoint.** Message (plain): `feat(routerbench): download and clean the RouterBench data safely` — pinned download with checksum; pickle checked and loaded with an allowlist; scores turned into right/wrong; counts logged; data cached as plain arrays.

---

### Task 7B: Prompt embeddings and binary routing context (PLAN task 7, part 2)

**Files:** Create `src/envs/routerbench_features.py`, `tests/test_routerbench_features.py`. Modify `requirements.txt` (sentence-transformers, torch CPU wheel), `claude_instructions/EXTENSION.md`, `claude_instructions/PLAN.md` §4.1 (context bullet).

**Interfaces — Consumes:** `RouterBenchData`, `load_routerbench` (7A); `covertype.equal_frequency_onehot(col, n_bins=5) -> uint8 (n,5)`.
**Produces:**
- `EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"`, `EMBED_REVISION: str` (pinned in Step 4), `N_PCA = 32`, `N_BINS = 5`
- `embed_prompts(prompts: Sequence[str], batch_size: int = 128) -> np.ndarray` (float32, n×384), normalized embeddings; cached at `data/processed/routerbench_minilm.npy` keyed by the prompt list's SHA-256 (stored beside it).
- `reduce_and_scale(emb: np.ndarray, n_components: int = N_PCA, seed: int = 0) -> np.ndarray` (float64, n×32) — `PCA(random_state=seed)` fit on all prompts (unsupervised), then per-column min-max to [0, 1].
- `binarize_context(z: np.ndarray | None, category: np.ndarray, n_categories: int) -> tuple[np.ndarray, np.ndarray]` → `(X uint8 n×D, active int32 n×A)`. With `z`: D = 32·5 + C, A = 33 (each dim's bin one-hot via `equal_frequency_onehot`, then category one-hot). With `z=None` (category-only ablation): D = C, A = 1.
- `@dataclass(frozen=True) RoutingFeatures(X: np.ndarray, active: np.ndarray, dim: int, kind: str)`; `build_features(data: RouterBenchData, kind: str = "embed+cat") -> RoutingFeatures` (`kind ∈ {"embed+cat", "cat"}`), cached `data/processed/routerbench_features_<kind>.npz`.

- [ ] **Step 1: Failing tests** (synthetic, no model download):
```python
def test_X8_binarized_context_shape_and_one_hot():
    """EXTENSION X8 — 32 dims × 5 equal-frequency bins + category one-hot; binary; 33 active"""
    rng = np.random.default_rng(0); z = rng.random((200, 32)); cat = rng.integers(0, 4, 200)
    X, act = rbf.binarize_context(z, cat, 4)
    assert X.shape == (200, 164) and X.dtype == np.uint8 and set(np.unique(X)) <= {0, 1}
    assert (X.sum(1) == 33).all() and act.shape == (200, 33)
    assert (X[np.arange(200)[:, None], act] == 1).all()
    assert (X[:, :160].reshape(200, 32, 5).sum(0) >= 39).all()  # equal frequency: 40 ± 1 per bin
    assert (X[:, 160:].argmax(1) == cat).all()

def test_X8_category_only_context():
    """EXTENSION X8 (ablation)"""
    X, act = rbf.binarize_context(None, np.array([0, 2, 1]), 3)
    assert X.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]] and act.ravel().tolist() == [0, 2, 1]

def test_X8_reduce_and_scale_range_and_determinism():
    """EXTENSION X8"""
    e = np.random.default_rng(1).normal(size=(300, 384)).astype(np.float32)
    a, b = rbf.reduce_and_scale(e), rbf.reduce_and_scale(e)
    assert a.shape == (300, 32) and np.allclose(a, b) and a.min() == 0.0 and a.max() == 1.0
```
- [ ] **Step 2: RED**, then implement; add sentence-transformers (and its torch CPU wheel) — check `pip install` resolves without changing numpy==2.4.6 or numba; if it would, stop and report BLOCKED. GREEN.
- [ ] **Step 3: Golden guard** — `make test` including `test_D2_D9_golden_seed0_nb2_prefix` still passes (new deps must not change the reproduction).
- [ ] **Step 4: Pin and embed** (controller asks the user to approve the ~90 MB model download): resolve `HfApi().model_info(EMBED_MODEL).sha` → `EMBED_REVISION`; run `build_features` for both kinds; report wall time and the PCA explained-variance ratio of 32 components.
- [ ] **Step 5: Real-data test** (marker `routerbench`): `test_X8_real_features` — `embed+cat` dim = 160 + C and 33 active per row; `cat` dim = C; second `build_features` call reads cache.
- [ ] **Step 6: Docs** — EXTENSION.md rows **X8** ⚠️ binarized context (user decision 2026-11-24: paper's own encoding, keeps `original/` frozen; PCA fit on all prompts, unsupervised; explained variance); edit PLAN.md §4.1 context bullet to: "MiniLM prompt embedding → PCA to 32 dims → min-max to [0,1] → each dim 5 equal-frequency bins (one-hot), concatenated with one-hot task category (binary context, EXTENSION X8)".
- [ ] **Step 7: 🔖 Checkpoint.** Message: `feat(routerbench): turn each question into a binary context the networks can read` — MiniLM embedding, 32 PCA dims, 5 bins each like the paper's Cover Type encoding, plus the task category.

---

### Task 7C: Choose the three LLMs and the EDA notebook (PLAN task 7, part 3)

**Files:** Create `src/envs/routerbench_select.py`, `experiments/select_arms.py`, `notebooks/01_routerbench_eda.ipynb`, tests in `tests/test_routerbench_data.py`. Modify `claude_instructions/PLAN.md` §4.1 (record trio), `claude_instructions/EXTENSION.md`.

**Interfaces — Produces:**
- `model_summary(data) -> dict[str, dict]` per model: `accuracy`, `mean_cost`, `per_category_accuracy: dict[str, float]`.
- `evaluate_trio(data, trio: tuple[str, str, str]) -> dict` — trio sorted by mean cost; keys `models, accuracy, mean_cost, cost_ratios (mid/cheap, exp/mid), accuracy_increasing: bool, best_model_per_category: dict, n_categories_best_by: dict[model, int], oracle_accuracy, oracle_mean_cost, best_single_accuracy, headroom (oracle − best single), oracle_cost_vs_exp (oracle mean cost / exp mean cost)`. Oracle per prompt = cheapest correct arm in the trio, else cheapest arm.
- `rank_trios(data, min_cost_ratio: float = 3.0) -> list[dict]` — all C(M,3) trios passing: both cost ratios ≥ `min_cost_ratio`; accuracy strictly increasing with cost; no model best in every category (ties → cheaper model counted). Sorted by `headroom` desc, then `oracle_cost_vs_exp` asc.
- `experiments/select_arms.py` → `results/routerbench/model_summary.json`, `results/routerbench/arm_selection.json` (top 10 trios + the recommended first one).

- [ ] **Step 1: Failing tests** on a synthetic `RouterBenchData` with 4 models / 2 categories where exactly one trio passes the filters: `test_X11_rank_trios_filters_and_orders` (passing trio first; a trio with non-increasing accuracy excluded; a trio where one model wins every category excluded); `test_X11_oracle_cheapest_correct` (hand-computed oracle accuracy and mean cost).
- [ ] **Step 2: RED → implement → GREEN.**
- [ ] **Step 3: Run** `.venv/bin/python experiments/select_arms.py`; print the top 5 trios with accuracy, mean cost, ratios, headroom.
- [ ] **Step 4: Notebook** — `01_routerbench_eda.ipynb` loads only the two JSON files and shows: per-model accuracy vs. mean cost (log-x scatter), per-category accuracy table, top trios table, chosen trio's oracle vs. single-model numbers. Write it with `nbformat`-free JSON (cells as plain JSON) and **no outputs**.
- [ ] **Step 5: 🔖 Checkpoint — the user chooses the trio.** Show the top 5 trios. After the user confirms one, record it in PLAN.md §4.1 ("Chosen trio: …, with per-model accuracy, mean cost, oracle accuracy/cost and headroom") and EXTENSION.md **X11** (selection rule, min cost ratio 3×, ranking). Message: `feat(routerbench): pick three LLMs at cheap, mid and expensive price tiers` — list the trio and why.

---

### Task 8: Routing replay environment (PLAN task 8)

**Files:** Create `src/envs/routerbench.py`, `tests/test_routing_env.py`. Modify `claude_instructions/EXTENSION.md`.

**Interfaces — Consumes:** `RouterBenchData`, `RoutingFeatures`, the trio (strings). **Produces:**
- `shift_groups(data) -> tuple[frozenset[int], frozenset[int]]` — categories sorted by size desc, each assigned greedily to the group with the smaller running total; group A gets the first.
- `RoutingStream(data, features, arms: tuple[str, ...], rng, mode: str = "iid", shift_frac: float = 0.8)`; the given arms are **reordered cheapest → most expensive** by dataset mean cost and stored as `arms` (so action 0 = cheap, 2 = expensive). Attrs `n_actions`, `dim`, `n`, `order` (row indices, length n), `arm_idx`, `cost_scale` (max over arms of dataset mean cost; used only for normalizing reported cost and B — never seen by policies), `mode`, `achieved_first_half_frac` (shift only). Methods `context(t) -> (active int32, x float64)`, `reward(t, a) -> int` (correct of arm a), `cost(t, a) -> float` (raw $), `correct_all(t) -> uint8 (K,)`, `cost_all(t) -> float64 (K,)`. `t >= n` → `IndexError`.
  - `iid`: `order = rng.permutation(n)`.
  - `shift`: A, B = `shift_groups(data)`. Shuffle A-rows and B-rows separately with `rng`. First half (h = ⌊n/2⌋ steps): take `min(round(shift_frac·h), |A|)` rows from the front of A and fill the rest of h from the front of B; permute these h rows with `rng`. Second half: all remaining rows, permuted with `rng`. Store the first half's actual A-share as `achieved_first_half_frac`.
- `make_routing_stream(mode, data, features, arms, rng, shift_frac=0.8) -> RoutingStream`
- `budget_target(stream, q: float) -> float` — with c̄_k = mean cost of arm k over the stream / `cost_scale`: `c̄_cheap + q·(c̄_exp − c̄_cheap)` (cheap/exp = lowest/highest c̄).

- [ ] **Step 1: Failing tests** on a synthetic dataset (n = 100, 3 arms, 4 categories of sizes 40/30/20/10):
  - `test_X9_iid_is_permutation_single_pass` — `sorted(order) == range(n)`; `context`/`reward`/`cost` agree with `data` at `order[t]`; `t = n` raises `IndexError`; same seed → same order; reward is correct[order[t], arm].
  - `test_X10_shift_halves_have_target_mix` — groups {0,3} (50 rows) and {1,2} (50 rows); first 50 steps contain exactly 40 group-A rows, last 50 contain exactly 10; every row appears once.
  - `test_X12_budget_target_interpolates` — q = 0 → cheapest normalized mean cost, q = 1 → 1.0 (most expensive), q = 0.5 midpoint.
  - `test_X9_same_order_across_methods` — two streams from `make_rngs(5)[0]` (fresh calls) have identical `order`.
- [ ] **Step 2: RED → implement → GREEN.** Real-data test (marker `routerbench`): streams of both modes over the chosen trio have `n == data n`, `dim == features.dim`.
- [ ] **Step 3: Docs** — EXTENSION.md **X9** ✅ single pass, i.i.d. per seed; **X10** ⚠️ shift stream definition (groups by greedy size balance, 80/20 → 20/80 at the midpoint, achieved fraction reported); **X12** ✅ budget interpolation (PLAN 4.5).
- [ ] **Step 4: 🔖 Checkpoint.** Message: `feat(routing): replay RouterBench one question at a time` — each step reveals only the chosen LLM's correctness and cost; shuffled stream and a stream whose topic mix shifts halfway.

---

### Task 9A: Costs, budget controller, Oracle, single-LLM policies (PLAN task 9, part 1)

**Files:** Create `src/algorithms/extension/{costs,budget_controller,oracle,single_llm}.py`, `tests/test_extension.py`. Modify `claude_instructions/EXTENSION.md`.

**Interfaces — Produces:**
- `CostEstimator(n_arms)`: `update(arm: int, cost: float)`; `means() -> ndarray (K,)` raw running means (0 if unseen); `normalized() -> ndarray (K,)` = means / max(means) (all zeros if no observation); `normalize(cost: float) -> float` = cost / max(means) (0.0 if no observation).
- `BudgetController(target: float, eta: float, lambda_max: float = 2.0, lambda0: float = 0.0, ema: float | None = None)`: attr `lam`, `mean_cost`; `update(c_norm: float)` → `mean_cost` = running mean (or EMA with weight `ema`) of `c_norm`; then `lam = clip(lam + eta·(mean_cost − target), 0, lambda_max)` (PLAN 4.2). NaN input → `ValueError`.
- `FixedLambda(lam: float)`: same interface, `update` is a no-op.
- `oracle_choice(correct: ndarray (K,), cost: ndarray (K,)) -> int` — cheapest correct arm; if none, cheapest arm.
- `AlwaysArm(n_arms, arm)`: `select` → `arm`; `update(active, x, action, reward, cost)` no-op; `uses_cost = True`.

- [ ] **Step 1: Failing tests:**
```python
def test_X5_cost_estimator_unseen_arms_are_zero():
    """EXTENSION X5 — optimistic 0 before observations; normalized by the most expensive running mean"""
    ce = CostEstimator(3)
    assert ce.normalized().tolist() == [0, 0, 0] and ce.normalize(1.0) == 0.0
    ce.update(0, 1.0); ce.update(2, 4.0); ce.update(2, 2.0)
    assert np.allclose(ce.means(), [1.0, 0.0, 3.0]) and np.allclose(ce.normalized(), [1/3, 0, 1])
    assert ce.normalize(1.5) == pytest.approx(0.5)

def test_X6_controller_dual_update_exact():
    """EXTENSION X6 — λ ← clip(λ + η(c̄ − B), 0, λ_max), c̄ running mean (PLAN 4.2)"""
    bc = BudgetController(target=0.5, eta=0.1)
    bc.update(1.0); assert bc.mean_cost == 1.0 and bc.lam == pytest.approx(0.05)
    bc.update(0.0); assert bc.mean_cost == 0.5 and bc.lam == pytest.approx(0.05)

def test_X6_controller_saturates_and_floors():
    """EXTENSION X6 — Review Focus 2"""
    hi = BudgetController(target=0.1, eta=1.0, lambda_max=2.0); lo = BudgetController(target=0.9, eta=1.0)
    for _ in range(100): hi.update(1.0); lo.update(0.0)
    assert hi.lam == 2.0 and lo.lam == 0.0
    with pytest.raises(ValueError): hi.update(float("nan"))

def test_X7_oracle_cheapest_correct_else_cheapest():
    """EXTENSION X7 — Review Focus 3"""
    assert oracle_choice(np.array([0, 1, 1]), np.array([1.0, 5.0, 2.0])) == 2
    assert oracle_choice(np.array([0, 0, 0]), np.array([3.0, 1.0, 2.0])) == 1
```
plus `test_X6_ema_variant` (EMA with weight 0.5 after inputs 1, 0 → mean 0.5 then 0.25) and `test_always_arm`.
- [ ] **Step 2: RED → implement → GREEN.** Docs: EXTENSION.md **X5** ⚠️ cost normalization online (running means, optimistic zeros), **X6** ✅ controller form (PLAN 4.2) with ⚠️ defaults `lambda_max = 2`, running mean by default, **X7** ✅ Oracle (PLAN 4.3).
- [ ] **Step 3: 🔖 Checkpoint.** Message: `feat(routing): add the budget controller, cost tracking and simple baselines` — controller raises the cost penalty when spending is above budget and lowers it when below; Oracle and always-one-LLM baselines.

### Task 9B: Cost-aware NeuralBandit (PLAN task 9, part 2)

**Files:** Create `src/algorithms/extension/cost_aware.py`. Modify `tests/test_extension.py`, `claude_instructions/EXTENSION.md`.

**Interfaces — Consumes (frozen, import only):** `original.mlp.MLPBank`, `original.exp3.Exp3`, `original.nb2.MODEL_GRID`, `original.common.explore_probs`, `sample_index`, `update_predicted_arm(bank, active, action, best, reward, probs)`; `CostEstimator`, `BudgetController`/`FixedLambda`.
**Produces:** `CostAwareNeuralBandit(dim, n_arms, rng, controller, base: str = "nb2", exp3_reward: str = "scalarized", gamma: float = 0.005, gamma_model: float = 0.1, grid=MODEL_GRID, hidden: int | None = None, lr: float | None = None)`; attrs `uses_cost = True`, `bank`, `costs: CostEstimator`, `controller`, `last_best`, `last_probs`, `last_lam`, and `last_model` (nb2) / `last_models` (nb3).
- `select(active, x)`: p̂ = `bank.predict(models, active)` (nb1: single model 0 for every arm; nb2: `np.full(K, exp3.draw())`; nb3: each arm's Exp3 draws its model); `lam = controller.lam` (stored as `last_lam`); scores s = p̂ − lam·`costs.normalized()`; `best = argmax s`; `probs = explore_probs(s, gamma)`; sample.
- `update(active, x, action, reward, cost)`: `update_predicted_arm(bank, active, action, best, reward, probs)` (networks learn correctness — PLAN 4.2 "cost kept separate"); `costs.update(action, cost)`; `c_tilde = costs.normalize(cost)`; EXP3 reward: `"scalarized"` → `(reward − last_lam·c_tilde + lambda_max) / (1 + lambda_max)` with `lambda_max` = controller's (FixedLambda: its λ) — in [0, 1]; `"correctness"` → `reward`; nb2: `exp3.update(last_model, r)`; nb3: `exp3s[action].update(last_models[action], r)`; finally `controller.update(c_tilde)`.
- Validation: `base` ∈ {nb1, nb2, nb3} (nb1 requires `hidden`, `lr`); `exp3_reward` ∈ {scalarized, correctness}.
- Construction order: build the `MLPBank` and then the Exp3 instance(s) from `rng` in exactly the order `original.nb2.NeuralBandit2` / `original.nb3.NeuralBandit3` do, and draw from `rng` in `select` in the same order (EXP3 draw(s), then `sample_index`), so that with λ = 0 the action sequence is identical to the original (test X13).

- [ ] **Step 1: Failing tests:**
  - `test_X13_zero_lambda_matches_original_nb2` — `EXTENSION X13`: with `FixedLambda(0.0)`, `exp3_reward="correctness"`, same rng seed and the same contexts/rewards, `CostAwareNeuralBandit(base="nb2")` chooses the identical action sequence as `original.nb2.NeuralBandit2` over 300 steps (proves the extension adds only the cost term).
  - `test_X13_cost_term_shifts_choice` — bank predictions equal across arms (set weights), costs observed [1, 2, 3], FixedLambda(1.0), γ = 0 → selects arm 0; λ = 0 → ties → arm 0 anyway; with predictions favouring arm 2 by 0.1 and λ = 1, normalized costs [1/3, 2/3, 1] → arm 0.
  - `test_X14_scalarized_exp3_reward_in_unit_interval` — for reward ∈ {0,1}, c̃ ∈ {0, 1}, λ ∈ {0, 2}: the value passed to Exp3 is in [0, 1] and equals the formula (spy via `exp3.log_weights` change from Eq. (3)).
  - `test_X15_network_update_follows_n12` — after `select`, `update` with action ≠ `last_best` leaves the bank unchanged; with action == `last_best` it equals `bank.update(best, active, reward, 1/probs[best])` on a deep copy.
  - `test_X6_unreachable_budget_prefers_cheapest` — toy stream (3 arms, all always correct, costs 1/10/100), BudgetController(target = 0.001, eta = 0.5): after 2,000 steps λ == λ_max and ≥ 90% of the last 500 picks are arm 0.
  - `test_ca_nb3_and_nb1_run` — both bases run 500 toy steps; nb1 without hidden/lr raises.
- [ ] **Step 2: RED → implement → GREEN.** Also run the golden reproduction test.
- [ ] **Step 3: Docs** — EXTENSION.md **X13** ✅ scoring s = p̂ − λĉ (PLAN 4.2), **X14** ✅ scalarized EXP3 reward, rescaled to [0,1] by `(r + λ_max)/(1 + λ_max)` (⚠️ rescaling choice), **X15** ✅ network update keeps N12 with k̂ = argmax of the cost-aware score (⚠️).
- [ ] **Step 4: 🔖 Checkpoint.** Message: `feat(routing): add the cost-aware NeuralBandit router` — networks still predict "will this LLM get it right"; the router subtracts a cost penalty set by the budget controller.

### Task 9C: Cost-aware LinUCB / linear TS and the routing registry (PLAN task 9, part 3)

**Files:** Create `src/algorithms/extension/linear.py`, `src/algorithms/extension/registry.py`. Modify `tests/test_extension.py`, `claude_instructions/EXTENSION.md`.

**Interfaces — Produces:**
- `CostAwareLinear(kind: str, dim, n_arms, rng, controller, alpha: float | None = None, v: float | None = None)` — composes `original.linucb.LinUCB` (`scores(x)`) or `original.cts.ContextualTS` (`sample_scores(x)`); `select`: argmax(base scores − λ·ĉ) (no γ-mixing, as the originals); `update(active, x, action, reward, cost)`: `base.update(active, x, action, reward)`, cost estimator, controller (c̃). `uses_cost = True`.
- `make_routing_policy(name: str, dim: int, n_arms: int, rng, budget: float | None, **hp) -> policy`. Names and allowed hp:
  - `random` (original RandomPolicy), `nb2`, `nb3` (original, accuracy-only; hp: none) — `uses_cost` absent;
  - `always_cheap`, `always_mid`, `always_exp` (arms 0/1/2; the stream orders arms by mean cost);
  - `ca_nb1` (hidden, lr, gamma, controller, eta, lambda_max, lam, exp3_reward), `ca_nb2`, `ca_nb3` (gamma, gamma_model, controller, eta, lambda_max, lam, exp3_reward);
  - `ca_linucb` (alpha, controller, eta, lambda_max, lam), `ca_lints` (v, controller, eta, lambda_max, lam).
  - `controller ∈ {"budget", "fixed"}`; `"budget"` requires `budget` (B) and `eta`; `"fixed"` requires `lam`. Unknown name or key → `ValueError`.
  - The stream's `arms` must be given cheapest → most expensive (Task 8 sorts them).

- [ ] **Step 1: Failing tests:** `test_X16_linear_zero_lambda_matches_original` (FixedLambda(0) LinUCB picks = original LinUCB picks over 300 toy steps; CTS same with same rng), `test_X16_cost_penalty_applies`, `test_registry_builds_every_name` (all names with minimal valid hp; `uses_cost` correct), `test_registry_rejects_unknown_and_missing` (typo key, budget controller without B).
- [ ] **Step 2: RED → implement → GREEN.** Docs: **X16** ✅ cost-aware LinUCB/TS share the same scoring and controller (PLAN 4.3 item 5).
- [ ] **Step 3: 🔖 Checkpoint.** Message: `feat(routing): add cost-aware LinUCB and Thompson Sampling routers` — same cost penalty and budget controller as our router, so the comparison is fair.

---

### Task 10: Main routing experiments (PLAN task 10)

**Files:** Create `src/simulate_routing.py`, `src/routing_metrics.py`, `experiments/run_routing.py`, `experiments/launch_extension.py`, `experiments/tune_extension.py`, `experiments/summarize_extension.py`, `experiments/configs/extension.yaml`, `tests/test_routing_runner.py`. Modify `Makefile` (`extension`), `README.md`, `claude_instructions/EXTENSION.md`.

**Interfaces — Consumes:** `make_rngs`; `results_io` (save/load/atomic/git_info patterns — reuse `save_run`/`load_run` if their array keys are generic, otherwise add `save_arrays`/`load_arrays` there); `launch_reproduction.progress_line`; everything above.
**Produces:**
- `RoutingResult(correct uint8 (T,), cost float64 (T,), cost_norm float64 (T,), actions int8 (T,), lam float32 (T,) [NaN if no controller], oracle_correct uint8 (T,), oracle_cost_norm float64 (T,), seconds: float)`; `run_routing(policy, stream, T: int | None = None) -> RoutingResult` — calls `update(active, x, a, y, cost)` if `getattr(policy, "uses_cost", False)` else `update(active, x, a, y)`; oracle via `oracle_choice(stream.correct_all(t), stream.cost_all(t))`.
- `routing_metrics`: `accuracy(correct) -> float`, `mean_cost(cost_norm) -> float`, `budget_spent_pct(cost_norm, budget) -> float` (100·mean/B), `rolling_accuracy(correct, window=1000) -> ndarray`, `scalarized_regret(correct, cost_norm, oracle_correct, oracle_cost_norm, lam_eval: float = 1.0) -> ndarray` (cumulative Σ[(y* − λ_e c*) − (y − λ_e c)]).
- `RoutingSpec(stream: str, method: str, algo: str, seed: int, budget_q: float | None, hparams: dict, features: str = "embed+cat", T: int | None = None)`; `execute_routing_run(spec, results_dir, cache=None) -> dict` → `results/routing/<stream>/<method>/<b0.50|nobudget>/seed_<n>.npz|json` (meta: spec fields, arms, B, git, versions, runtime).
- `extension.yaml`:
```yaml
arms: [<cheap>, <mid>, <exp>]          # from Task 7C
seeds: [0, …, 19]
streams: [iid]
budgets: [0.25, 0.5, 0.75]
controller: {eta: <tuned>, lambda_max: 2.0}
methods:                                # label: {algo, hp}; budget-free ones run once (nobudget)
  random: {algo: random}
  nb2: {algo: nb2}
  nb3: {algo: nb3}
  always_cheap: {algo: always_cheap}
  always_mid: {algo: always_mid}
  always_exp: {algo: always_exp}
  ca_nb2_fixed_0.25: {algo: ca_nb2, controller: fixed, lam: 0.25}
  ca_nb2_fixed_0.5: {algo: ca_nb2, controller: fixed, lam: 0.5}
  ca_nb2_fixed_1.0: {algo: ca_nb2, controller: fixed, lam: 1.0}
  ca_nb2: {algo: ca_nb2, controller: budget}
  ca_nb3: {algo: ca_nb3, controller: budget}
  ca_linucb: {algo: ca_linucb, controller: budget, alpha: <tuned>}
  ca_lints: {algo: ca_lints, controller: budget, v: <tuned>}
smoke: {seeds: [0, 1], T: 2000, results_dir: results/smoke_routing}
```
- Launcher: same behaviour as `launch_reproduction` (slowest first, resume with stale check on T/hparams/arms/B, progress lines, failures reported, non-zero exit after loop, `NUMBA_NUM_THREADS=1`, data+features loaded once per worker).
- `tune_extension.py`: held-out seeds 1000–1002, stream iid, q = 0.5, full T. `eta ∈ {0.001, 0.01, 0.1}` for `ca_nb2` (shared by all controller methods); `alpha ∈ {0.05, 0.1, 0.5}` (ca_linucb), `v ∈ {0.05, 0.1, 0.5}` (ca_lints). **Criterion:** among settings whose mean `budget_spent_pct` is within 100 ± 5, the highest mean accuracy; if none qualifies, the one with spend closest to 100. Ties → smaller value. Writes `results/routing_tuning/*.json`.
- `summarize_extension.py` → `results/routing/summary.md` + `.json`: per stream and budget, rows for every method (budget-free methods repeated in every budget table) and an Oracle row: Accuracy % (mean ± 95% CI) | Mean normalized cost (± CI) | % of budget | Scalarized regret vs Oracle at T (λ_eval = 1) | Seeds. Provenance section like the reproduction report.
- `Makefile`: `extension: data-routerbench` → launcher then summary (checker runs even if launcher fails, status propagated).

- [ ] **Step 1: Failing tests** (synthetic stream, no real data): `run_routing` shapes/dtypes, original policies get 4-arg updates and extension policies 5-arg; oracle columns equal `oracle_choice`; metrics on hand-built arrays (`budget_spent_pct([0.2,0.4], 0.3) == 100`, scalarized regret hand-computed); `execute_routing_run` writes npz+json with every meta key and resumes/skips; same `order` for two methods at one seed (`test_X9_same_prompt_order_across_methods`); `select_best_setting` criterion (inside ±5 wins over higher accuracy outside; none inside → closest spend).
- [ ] **Step 2: RED → implement → GREEN; `SMOKE=1 make extension`** succeeds and renders a smoke summary.
- [ ] **Step 3: Tune** (`tune_extension.py`); fill `eta`, `alpha`, `v` into `extension.yaml`; EXTENSION.md **X17** ⚠️ tuning grid, seeds, criterion, table, chosen values; **X18** ⚠️ λ_max = 2, fixed-λ grid {0.25, 0.5, 1.0}; **X19** ⚠️ scalarized regret uses λ_eval = 1; **X20** ✅ 20 seeds, mean ± 95% CI, same prompt order within a seed (PLAN 4.5).
- [ ] **Step 4: 🔖 Checkpoint (tuning + code).** Message: `feat(routing): run the routing study and summarize it`. After the user commits, **the controller** launches `make extension` in a visible Terminal tab (expected runtime from a 1-seed timing printed at the checkpoint) and shows the summary tables when done.

---

### Task 11: Ablations and the shift stream (PLAN task 11)

**Files:** Create `experiments/configs/extension_ablations.yaml`. Modify `experiments/summarize_extension.py` (ablation section), `tests/test_routing_runner.py`, `README.md`, `claude_instructions/EXTENSION.md`.

**Interfaces — Consumes:** launcher/summary from Task 10 (`--config` selects the YAML; results dir `results/routing_ablations`).
**Produces:** `extension_ablations.yaml` — stream `iid`, q = 0.5, seeds 0–19, default = `ca_nb2` with tuned η. "Controller on/off" needs no new runs: the summary reads the main study's `ca_nb2` (controller) and `ca_nb2_fixed_*` (no controller) results and shows them side by side. New variants (label → change from default):
  - `eta_small` / `eta_large` → η one grid step below / above the tuned value (from {0.001, 0.01, 0.1}; if tuned is at an edge, use ×0.1 / ×10).
  - `single_nb1` → `ca_nb1` hidden 25, lr 0.1 (⚠️ X21: mid-grid single model).
  - `committee_nb3` → the main study's `ca_nb3` at q = 0.5 (read from main results, not rerun).
  - `cat_only` → `ca_nb2`, `features: cat`.
  - `gamma_0.05` → `ca_nb2`, gamma 0.05.
  - `exp3_correctness` → `ca_nb2`, exp3_reward correctness.
  - Shift: every main method on `streams: [shift]` at all three budgets (separate block in the same file).
- Summary: "Ablations (iid, q = 0.5)" table — Variant | Accuracy % ± CI | Δ accuracy vs default (pts) | % of budget | Δ spend (pts); "Shift stream" tables per budget like the main ones, plus rolling-accuracy at the midpoint ±10k for `ca_nb2`, `ca_nb3`, `ca_linucb`.

- [ ] **Step 1: Failing tests:** ablation plan expands to the right specs (labels, features, hp) and never re-runs labels that exist in the main results; summary renders Δ columns from synthetic results.
- [ ] **Step 2: RED → implement → GREEN; smoke run of the ablation config.**
- [ ] **Step 3: Docs** — EXTENSION.md **X21** ⚠️ single-NB1 config; **X22** ✅ ablation list (PLAN 4.5).
- [ ] **Step 4: 🔖 Checkpoint.** Message: `exp(routing): add ablations and the topic-shift test`. After commit, the controller launches the ablation config in a Terminal tab and shows the tables.

Figures (Pareto plot, learning curves) are PLAN task 13 and are not in this plan.
