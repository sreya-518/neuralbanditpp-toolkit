# Write-up, Figures, Paper and Release Check — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **`claude_instructions/CLAUDE.md` overrides any skill:** never run `git commit`/`push`/`reset`/`rebase`/`add`; every task ends at a 🔖 checkpoint where the controller stops and waits for the user. Commit messages at checkpoints are written in plain language.

**Goal:** Turn the finished reproduction and routing results into the REPRODUCTION.md summary, all paper figures and tables (one command), a 6–8 page ACM `sigconf` paper, and a verified fresh-clone reproduction path — PLAN.md tasks 12–15.

**Architecture:** Nothing new is run except smoke checks. `experiments/plot_routing.py` draws the routing figures from `results/routing*/summary.json` and the per-run `.npz` files; `experiments/make_tables.py` turns the three summary JSONs into LaTeX tables in `paper/tables/` (so no number in a table is typed by hand) and snapshots the summaries into `paper/results/`. `make figures` runs both plus the existing Figure 1. The paper lives in `paper/` (LaTeX, `acmart` `sigconf`), compiled locally with `latexmk` or on Overleaf.

**Tech Stack:** Python 3.11, numpy, matplotlib 3.11.2 (already pinned), PyYAML; LaTeX `acmart` + BibTeX (`ACM-Reference-Format`).

**Spec:** `claude_instructions/PLAN.md` §2 (P5), §4.4–4.5, §6 (paper outline), §7 rows 12–15; `claude_instructions/REPRODUCTION.md`; `claude_instructions/EXTENSION.md`; real results in `results/reproduction_report.json`, `results/routing/summary.json`, `results/routing_ablations/summary.json`.

## Global Constraints

- Python **3.11**, `.venv/`; no new Python dependencies (matplotlib, numpy, scipy, PyYAML are pinned already).
- **No new experiment runs.** Figures and tables read `results/` only (CLAUDE.md rule 5). Never edit `src/algorithms/original/` or `src/envs/covertype.py`.
- **No git writes** (`add`, `commit`, `push`, `reset`, `checkout`, `stash`). Each task ends at a 🔖 checkpoint; the controller gives the user the file list and a plain-language commit message.
- **Honesty (CLAUDE.md rule 4):** report results as they are. The extension's main findings include negative ones (linear methods match or beat the neural router; meaning features add nothing; the controller costs ~0.9 pts vs a well-chosen fixed λ; reproduction claim (e) fails). The paper states them plainly; no wording that implies a win the tables don't show.
- **Every number in the paper** comes from a generated table in `paper/tables/` or is quoted from one of the three summary JSONs/MD files; the reviewer of each paper task checks each in-text number against them.
- **Figures** follow the dataviz skill and the existing Figure 1 style (`experiments/plot_fig1.py`): one entity → one color across every figure, line styles as a second channel, direct labels, recessive grid, PNG (dpi 200) + PDF, white background. Shared method colors (extend Figure 1's map): `ca_nb2`/`nb2` blue `#2a78d6`, `ca_nb3`/`nb3` pink `#e87ba4`, `ca_linucb` aqua `#1baf7a`, `ca_lints` yellow `#eda100`, `random` gray `#8a8984`, single-LLM references and the mix line neutral dark gray `#4a4945`, Oracle ink `#0b0b0b`.
- **Citations:** only references whose title, authors, venue and year were checked against arXiv, DBLP or the publisher page in this session. No invented citations.
- Paper: ACM `sigconf`, **6–8 pages** including references, sections per PLAN §6.
- Downloads need the user's approval (the controller asks): installing `acmart` locally, and the fresh-clone data downloads in Task 15.

## Review Focus

1. **Figures or tables built from incomplete or smoke results** — a summary JSON with `missing` non-empty, `smoke: true`, or fewer than 20 seeds in a row must make `plot_routing.py` / `make_tables.py` print a visible warning in the output and never silently plot a partial mean. (Test in Task 13A and 13B.)
2. **The same method drawn in different colors in different figures** — all figures import one shared style map. (Test in Task 13A.)
3. **A paper number that disagrees with the results** (rounded differently, wrong budget, iid vs shift mixed up) — tables are generated; in-text numbers are checked by each paper task's reviewer against the JSON.
4. **A citation that doesn't exist or has wrong details** — every bib entry has a verified source (URL and what was checked) recorded in `paper/CITATIONS.md`; unverifiable entries are dropped. (Task 14A.)
5. **Fresh clone depends on something only on this machine** (results needed by `make figures`, the HF cache, `acmart`, a local path) — Task 15 runs from an empty clone and documents every requirement in README.

---

### Task 12: Reproduction results summary in REPRODUCTION.md (PLAN task 12)

**Files:** Modify `claude_instructions/REPRODUCTION.md` (new section `## Results summary (Task 12)` before `## Deviations (❌)`), `README.md` (remove the stale "Coming in later tasks" block, which now refers to finished work).

**Interfaces — Consumes:** `results/reproduction_report.json` (keys `accuracy`, `regret`, `claims`, `details`, `provenance`), `results/reproduction_report.md`. **Produces:** the section the paper's §4 summarizes.

- [ ] **Step 1: Write the section** from the report JSON (no hand-computed numbers): (a) stationary accuracy table — ours ± CI vs paper vs difference for NB2, NB3, CTS, LinUCB, Banditron; (b) drift accuracy; (c) claims (a)–(f) with PASS/FAIL and one sentence each; for (e) the measured numbers and that NB2 is more robust than NB3 under drift, the opposite of the paper; (d) the N12 update-rule decision and its effect (Eq. (1) reading: NB2 81.2% / NB3 71.6% vs played-arm reading 60.9% / 45.1%), citing the existing N12 row; (e) **Random regret note:** our Random regret is 1.77M vs the paper's ≈2.0M; with regret = 0.93·t − Σr (P3) and Random accuracy 14.3%, the expected value is (0.93 − 0.143)·2.25M ≈ 1.77M, so the paper's ≈2.0M is inconsistent with its own definition at T = 2.25M (state as our reading, ⚠️, not as the paper's error); (f) provenance: 120 runs, commit 20ef8d9, 0 dirty.
- [ ] **Step 2: Verify** every number in the new section appears in `results/reproduction_report.json` / `.md` (the controller spot-checks five). `.venv/bin/pytest -q -o addopts=""` still passes (no code changed).
- [ ] **Step 3: 🔖 Checkpoint.** Message: `docs(reproduction): summarize how our reproduction compares with the paper`.

---

### Task 13A: Routing figures (PLAN task 13, part 1)

**Files:** Create `experiments/plot_style.py`, `experiments/plot_routing.py`, `tests/test_plot_routing.py`. Modify `experiments/plot_fig1.py` (import colors from `plot_style`; output unchanged), `Makefile` (`figures`), `README.md`.

**Interfaces — Consumes:** `results/routing/summary.json` (`tables`, `missing`, `smoke`, `arms`), `results/routing_ablations/summary.json` (`ablation_rows`, `controller_on_off`, `shift_windows`, `shift_tables`), per-run arrays via `experiments.run_routing.load_routing_run` / `src.results_io.load_arrays` for the shift curves; `src.routing_metrics.rolling_accuracy`. **Produces:**
- `plot_style.py`: `METHOD_STYLE: dict[str, dict]` (keys: every main method label plus `oracle`, `mix`; values `color`, `ls`, `marker`, `label`), `INK, MUTED, GRID, AXIS`, `apply_rc()`, `save(fig, out_base) -> list[Path]` (PNG dpi 200 + PDF).
- `plot_routing.py`: `plot_pareto(summary: dict, out_base: Path) -> list[Path]`, `plot_shift(runs_dir: Path, cfg: dict, out_base: Path) -> list[Path]`, `plot_ablations(abl: dict, out_base: Path) -> list[Path]`, `check_complete(summary: dict, expected_seeds: int) -> list[str]` (warnings), CLI `--smoke`.

Figures (all from the iid stream unless stated):
- **Fig. 2 `fig2_pareto`** — accuracy (%) vs mean normalized cost (fraction of always-GPT-4 cost). Two panels sharing y: (a) full range with always_cheap/mid/exp, random, plain nb2/nb3, Oracle (star), fixed-λ ca_nb2 points (hollow blue), the dashed always_mid→always_exp mix line, and the four budget routers as lines through their q = 0.25/0.5/0.75 points; (b) zoom on cost 0.2–0.8 showing the routers against the mix line. 95% CI as error bars on both axes. Direct labels; legend once.
- **Fig. 3 `fig3_shift`** — shift stream, mean over 20 seeds with 95% CI bands: (a) rolling accuracy (window 1,000) vs step at q = 0.5 for ca_nb2, ca_linucb and Oracle, midpoint marked; (b) cumulative % of budget spent vs step for ca_nb2 at q = 0.25/0.5/0.75 (shows the q = 0.75 lag), 100% reference line. Plot every 100th step to keep PDFs small.
- **Fig. 4 `fig4_ablations`** — horizontal dot plot of Δ accuracy vs default (paired, 95% CI) for eta_small, eta_large, single_nb1, committee_nb3, cat_only, gamma_0.05, exp3_correctness; zero line; % of budget printed beside each row. Controller rows are excluded (unequal spend; reported in Table 4 and text).

- [ ] **Step 1: Failing tests** (synthetic dicts/arrays shaped like the real JSON; no real data): `test_style_one_color_per_entity` (every method used by fig1/2/3/4 resolves through `METHOD_STYLE`; `plot_fig1.STYLE` colors equal `METHOD_STYLE` for shared entities); `test_check_complete_flags_missing_smoke_and_short_seeds` (each of `missing` non-empty, `smoke: true`, a row with 19/20 seeds yields a warning string); `test_pareto_shift_ablation_render` (each function writes `.png` and `.pdf` > 5 kB to `tmp_path`); `test_fig1_unchanged` (existing `tests/test_plot_fig1.py` still passes).
- [ ] **Step 2: RED → implement → GREEN.** Load the dataviz skill before writing chart code; run `scripts/validate_palette.js` on the categorical colors used (`--mode light`) and record PASS/WARN in the report.
- [ ] **Step 3: `Makefile` `figures`** runs `plot_fig1.py`, then `plot_routing.py`, then `make_tables.py` (added in 13B; until then guarded so the target still works), all with the same `SMOKE` handling (smoke outputs go under `results/smoke*/`, never `figures/`). Run `make figures` on the real results and `SMOKE=1 make figures`; both exit 0; real run prints no completeness warning.
- [ ] **Step 4: Look at every figure** (open the PNGs) for label collisions, clipped labels and overflow; fix; attach the PNGs to the report. README: one paragraph on `make figures` outputs.
- [ ] **Step 5: 🔖 Checkpoint.** Message: `feat(figures): draw the accuracy-vs-cost, topic-shift and ablation figures`.

---

### Task 13B: Paper tables and results snapshot (PLAN task 13, part 2)

**Files:** Create `experiments/make_tables.py`, `tests/test_make_tables.py`, `paper/tables/` (generated `.tex`, tracked), `paper/results/` (snapshot copies, tracked), `notebooks/02_figures.ipynb`. Modify `Makefile` (`figures` calls `make_tables.py`), `.gitignore` (LaTeX build files under `paper/` if not already covered), `README.md`.

**Interfaces — Consumes:** the three summary JSONs; `plot_routing.check_complete`. **Produces:** `make_tables.py` with `table_reproduction(rep: dict) -> str`, `table_routing_main(summ: dict) -> str`, `table_ablations(abl: dict) -> str`, `table_shift(abl: dict) -> str`, `fmt_pm(mean, half, nd) -> str`, CLI writing `paper/tables/{reproduction,routing_main,ablations,shift}.tex` and copying `results/reproduction_report.md`, `results/routing/summary.md`, `results/routing_ablations/summary.md` to `paper/results/` (smoke: everything under `results/smoke_tables/` instead).

Table contents (booktabs, `\small`, numbers formatted `77.2 {\scriptsize$\pm$0.2}`):
- **Table 1 reproduction:** algorithm | ours acc. (last 100k) | paper | Δ | ours regret at T | paper regret — stationary; Random included.
- **Table 2 routing (iid):** rows ca_nb2, ca_nb3, ca_linucb, ca_lints; for each q ∈ {0.25, 0.5, 0.75}: Acc. %, % of budget, Gain over mix (pts). A second block lists references once (budget-free): always_cheap/mid/exp, nb2, nb3, random, Oracle with Acc. % and mean normalized cost.
- **Table 3 ablations (iid, q = 0.5):** variant | Δ acc. (paired) | % of budget; plus the two controller on/off rows at closest spend (`ca_nb2_fixed_0.25` and `controller_off_fair` vs ca_nb2 q = 0.25) with both costs.
- **Table 4 shift:** ca_nb2, ca_nb3, ca_linucb, Oracle at q = 0.5: accuracy before / after the midpoint and change; and ca_nb2 % of budget per half at q = 0.25/0.5/0.75.

- [ ] **Step 1: Failing tests:** `test_fmt_pm` (rounding and LaTeX escaping, e.g. `fmt_pm(77.163, 0.171, 1) == "77.2 {\\scriptsize$\\pm$0.2}"`); `test_tables_match_json` (synthetic JSON → each table string contains the expected rounded values in the expected row); `test_incomplete_results_warn` (reuses `check_complete`; warning line written as a LaTeX comment `% WARNING:` at the top of the table and printed); `test_snapshot_copies` (tmp dirs).
- [ ] **Step 2: RED → implement → GREEN.** Run `make figures` (real) → 4 tables + 3 snapshots; `SMOKE=1 make figures` writes nothing under `paper/`.
- [ ] **Step 3: Notebook** `02_figures.ipynb`: plain JSON, outputs cleared, reads only `results/` and `figures/`: displays the four figures and prints the four tables' source; no plotting logic of its own (imports from `experiments/`).
- [ ] **Step 4: 🔖 Checkpoint.** Message: `feat(figures): generate the paper's tables from the saved results`.

---

### Task 14A: Paper skeleton, references, background and reproduction (PLAN task 14, part 1)

**Files:** Create `paper/main.tex`, `paper/sections/{abstract,intro,related,background,reproduction,method,experiments,limitations,conclusion}.tex` (placeholders except those written here), `paper/refs.bib`, `paper/CITATIONS.md`, `paper/README.md` (how to build). Modify root `Makefile` (`paper`: `make figures` then `latexmk -pdf -cd paper/main.tex`), `.gitignore`.

**Before starting, the controller asks the user:** compile locally (user installs `acmart`, e.g. `sudo tlmgr install acmart`; nothing is downloaded by Claude) or on Overleaf (user uploads `paper/` + `figures/`). The plan works either way; the length check in 14C needs one of them.

- [ ] **Step 1: Skeleton** — `\documentclass[sigconf,nonacm]{acmart}`, title, author block left for the user to fill (`% TODO(user): names, affiliations`), `\input` of each section, figures via `\graphicspath{{../figures/}}`, tables via `\input{tables/...}`, `\bibliographystyle{ACM-Reference-Format}`.
- [ ] **Step 2: References** — `refs.bib` with entries for: Allesiardo et al. 2014 (arXiv:1409.8191 / ICONIP); Li et al. 2010 (LinUCB, WWW); Agrawal & Goyal 2013 (TS for contextual bandits, ICML); Kakade et al. 2008 (Banditron, ICML); Auer et al. 2002 (EXP3, SIAM J. Comput.); Zhou et al. 2020 (NeuralUCB, ICML); Badanidiyuru et al. 2013 (bandits with knapsacks, FOCS); Agrawal & Devanur 2016 (linear contextual BwK, NeurIPS); Hu et al. 2024 (RouterBench, arXiv:2403.12031); Ong et al. 2024 (RouteLLM, arXiv:2406.18665); Chen et al. 2023 (FrugalGPT, arXiv:2305.05176); Reimers & Gurevych 2019 (Sentence-BERT, EMNLP); Wang et al. 2020 (MiniLM, NeurIPS); Blackard & Dean 1999 (Covertype). **Verify each** against arXiv/DBLP/publisher (WebFetch read-only) and record the URL and what was checked in `paper/CITATIONS.md`; drop any entry that cannot be verified.
- [ ] **Step 3: §3 Background (≈0.5 p)** — the contextual bandit protocol, NB1 (per-arm MLP, γ-mixing, Eq. (1) importance-weighted update with our N12 reading), NB2/NB3 (EXP3 over 15 models). Notation used later: x_t, k̂_t, P_t(k), γ, γ_model, p̂_k.
- [ ] **Step 4: §4 Reproduction (≈1.5 p)** — setup (data, 94 features, looping stream, drift every 500k, T = 2.25M, 10 seeds, tuned LinUCB/CTS on held-out seeds 1000–1002), Table 1, Figure 1, the ⚠️/❌ summary (a compact table of the most consequential rows: N12 update rule, Banditron γ, baseline tuning, regret definition), claims (a)–(f) with (e) failing, the Random-regret note. Source: Task 12's section.
- [ ] **Step 5: Compile** (local or Overleaf per the user's choice) with no undefined references or missing figures. If no compile is available yet, check by script that every `\cite{key}` exists in `refs.bib` and every `\ref{label}` has a matching `\label`, and that every `\includegraphics` / `\input` file exists.
- [ ] **Step 6: 🔖 Checkpoint.** Message: `docs(paper): start the paper with references, background and the reproduction`.

---

### Task 14B: Method and experiments sections (PLAN task 14, part 2)

**Files:** Modify `paper/sections/{method,experiments}.tex`.

- [ ] **Step 1: §5 Method (≈1 p)** — routing as a contextual bandit (context = 171 binary features: MiniLM → PCA 32 → 5 bins + category; arms = the chosen trio; reward = correctness; cost observed for the played arm only); score s_k = p̂_k − λ_t ĉ_k; dual controller λ ← clip(λ + η(c̄ − B), 0, λ_max) fed cost/cost_scale (X6); scalarized EXP3 reward with the min(c̃,1) clip (X14); cost kept separate from the predictor; cost-aware LinUCB/TS with the same score and controller and the score-scale caveat (X16). Cite EXTENSION rows by content, not ID.
- [ ] **Step 2: §6 Experiments (≈2 p)** — data and trio selection (EXTENSION X11, perfect-router 91.7% at 19% of GPT-4 cost), streams, budgets (B interpolation, X12), methods (PLAN §4.3), metrics (lead with accuracy at matched spend and gain over the cost-matched mix; regret caveat X19), tuning (X17 incl. grid-edge caveat), 20 seeds; results: Table 2 + Figure 2 (budget held within ~1%; accuracy rises with budget; gain over mix +0.3–2.7 pts; linear ≥ neural; far from Oracle); ablations: Table 3 + Figure 4 (meaning features add nothing; committee small gain; NB3 worse; more exploration hurts; EXP3 reward definition doesn't matter; controller costs ≈0.9 pts vs a well-chosen fixed λ after removing the EXP3-speed confound); shift: Table 4 + Figure 3 (short dip and recovery; Oracle rises 3.2 pts; spend lag at q = 0.75).
- [ ] **Step 3: Number audit** — list every number in §5–6 with its source (table cell or JSON key) in the report; the reviewer re-checks them.
- [ ] **Step 4: 🔖 Checkpoint.** Message: `docs(paper): describe the budget-aware router and its results`.

---

### Task 14C: Introduction, related work, limitations, conclusion, final pass (PLAN task 14, part 3)

**Files:** Modify `paper/sections/{abstract,intro,related,limitations,conclusion}.tex`, `paper/main.tex`; add `paper/main.pdf` (tracked deliverable) if compiled locally.

- [ ] **Step 1: §1 Intro (≈0.75 p)** — LLM routing cost/quality trade-off; research question (PLAN §1, answered honestly); contributions: (1) faithful reproduction with documented interpretations and one failed claim, (2) budget-aware NeuralBandit router, (3) evaluation showing budget adherence and what limits accuracy, (4) open, reproducible code.
- [ ] **Step 2: §2 Related work (≈0.75 p)** — contextual bandits (LinUCB, TS, Banditron, NeuralBandit, NeuralUCB), bandits with budgets/knapsacks, LLM routing (RouterBench, RouteLLM, FrugalGPT). Only verified citations from 14A.
- [ ] **Step 3: §7 Limitations (≈0.5 p)** — replay data (no live calls, logged costs), fixed 3-model pool, cost estimated online, topic-level learning only (cat_only result), asymmetric tuning, single dataset, no deployment. **§8 Conclusion + reproducibility statement** (repo URL, `make setup data data-routerbench reproduce extension extension-ablations figures`, runtimes, pinned versions). **Abstract** (≤ 200 words).
- [ ] **Step 4: Final pass** — compile; total 6–8 pages incl. references (report the count); no overfull boxes that clip text; every figure/table referenced in text; every in-text number re-audited against tables/JSON; `% TODO(user)` left only for author names.
- [ ] **Step 5: 🔖 Checkpoint.** Message: `docs(paper): complete the paper draft`.

---

### Task 15: Fresh-clone reproducibility check and final README (PLAN task 15)

**Files:** Modify `README.md` (final), `Makefile` (new `all` target, plus anything the check finds missing).

**Course deliverables (given 2026-12-01):** code, `requirements.txt`, a filled-in README (what we changed, why, how to run it with one command, results, limitations), and the paper PDF. The README must therefore have these sections, in this order:
1. **Overview** (2–3 sentences, with a link to `paper/main.pdf`).
2. **What we changed and why**, in two parts:
   - Reproduction: the ⚠️/❌ choices from REPRODUCTION.md, each with its reason (for example the N12 update rule).
   - Extension: cost-aware scoring, the budget controller, scalarized EXP3, RouterBench replay.
3. **How to run.** List each `make` target in order: setup, data, data-routerbench, test, reproduce, extension, extension-ablations, figures. Give each a short description and its runtime. Then give the single command `make all`, which runs all of them in that order. Note that `SMOKE=1 make all` finishes in minutes.
4. **Results**:
   - the reproduction table with Figure 1;
   - the routing table (accuracy at each budget, gain over a cost-matched mix) with Figures 2–4;
   - the ablation and shift headlines.

   Take the numbers from `paper/tables`/`paper/results`, not typed by hand.
5. **Limitations**, the same list as paper §7.
6. **Repository layout and data notes.**

`paper/main.pdf` is tracked in every case. With the Overleaf route, the user downloads the PDF and saves it there.

**Before starting, the controller asks the user** to approve the downloads the fresh clone needs (Cover Type ~11 MB, RouterBench ~100 MB; MiniLM ~90 MB reused from the HF cache if present) and the pip install into a new venv.

- [ ] **Step 1: Clone** the pushed `main` into a new scratchpad directory (`git clone <origin> <scratch>/fresh`), then in it: `make setup`, `make data`, `make data-routerbench`, `.venv/bin/pytest -q`, `SMOKE=1 make reproduce extension extension-ablations figures`. Record each command's exit status and wall time.
- [ ] **Step 2: Fix gaps** found (missing target dependency, undocumented step, absolute path, file only on the dev machine) in this repo, not the clone; rerun the failing step in the clone after the user commits the fix if needed.
- [ ] **Step 3: README final** — one ordered path from `git clone` to every figure, table and the paper PDF; expected runtimes (reproduction hours, routing ~5 min, ablations ~5–10 min); disk use; what downloads where; the `-m "not routerbench"` and Linux CPU torch notes; remove anything stale.
- [ ] **Step 4: 🔖 Checkpoint.** Message: `docs: confirm the project reproduces from a fresh clone and finalize the README`.
