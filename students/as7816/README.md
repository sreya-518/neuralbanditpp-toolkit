# Ahad Anjum Sadaqat (as7816): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [`NeuralBandit++.pdf`](NeuralBandit%2B%2B.pdf)  
**Full project repository** (research log, LaTeX source, every experiment): https://github.com/aanjum01/Deep-Learning-for-DS/tree/main/neuralbandit-plus

## 1. Summary
NeuralBandit++ (the full model) makes NB1, the simplest NeuralBandit, recover after the users' tastes change. It adds three pieces to NB1: gradual forgetting (its weights fade slowly back toward their initial values), a Page-Hinkley alarm on NB1's prediction errors, and an LLM controller (Claude Haiku 5.5) that decides at each alarm whether NB1 should forget faster for a while. On MIND news clicks, the full model loses about half as many clicks as NB1 after the second and third planted shifts, and forgetting does most of that work.

## 2. What I changed vs. NeuralBandit
- **Gradual forgetting (added).** At every step, every arm's network fades toward its initial weights: θ ← θ − ρ(θ − θ₀), with a slow base rate ρ = 1/987k on MIND. Based on L2 Init (Kumar, Marklund & Van Roy, 2024).
  Files: `nonstationary/forgetting.py`, `algorithms/neuralbandit.py` (`NeuralBandit1Fade`).
- **Alarm (added).** A one-sided Page-Hinkley test on NB1's surprise (reward minus NB1's own estimate for the arm it played). It fires when the surprise drops.
  Files: `nonstationary/drift.py`, `algorithms/neuralbandit.py` (`NeuralBandit1Ctrl`).
- **LLM controller (added).** Called only at an alarm. It sees aggregate numbers only (a summary of the drop and a per-arm table of recent and earlier click rates), never the step number, category names or dataset. It returns one action: no change; fade faster (1/10k for 10k steps, 1/20k for 20k or 1/50k for 50k); or look again in 3k steps. NB1 still chooses every action.
  Files: `llm/controller.py`, `llm/client.py` (cached calls), `llm/prompts/controller_v3.txt` (the frozen prompt).
- **Rule-based controllers for comparison (added).** *Boost every alarm* and the *wait-and-recheck rule*, which use the same alarm without the LLM.
  File: `nonstationary/controller.py`.
- **Unchanged:** NB1's network (one small network per arm), its update rule (Eq. 1 of the original paper as printed) and its exploration rate (γ = 0.005). NB1, NB2 and NB3 are reimplemented from the paper in `algorithms/neuralbandit.py` and `models/mlp.py`.

## 3. Why I expected it to help
NB1 trains an arm's network only when that arm was the greedy choice and was played. Exploration plays therefore never correct the other arms' outdated estimates, so after a change NB1 notices a better arm only once its favorite's estimate falls below that arm's old one. In our replication on Forest Cover, NB1 recovered more slowly after each successive drift.

- **Forgetting:** untrained networks predict about 0.51, above the favorite's estimate (0.46) on MIND, while the other arms sit far lower (0.19). Fading lifts arms that nothing has reinforced lately until they outrank the favorite and get tried again.
- **Alarm:** a slow fixed fade is safe in a normal week but slow after a real change. Page-Hinkley (Page, 1954; Gama et al., 2014) flags when NB1's predictions suddenly become too optimistic, so NB1 can fade faster only then.
- **LLM controller:** news changes naturally, and about half of the alarms in a week without planted shifts come with no drop in clicks. An LLM can weigh several signals at once (how many arms dropped, how far, and whether the drop follows a recent alarm) to tell a passing news spike from a lasting change, which a single threshold cannot.

## 4. Setup and how to run my code
- Python version and dependencies: Python 3.11; see `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces the main result, the NB1 and full-model rows of the table in §6):
  ```bash
  bash scripts/reproduce_main.sh
  ```
  It downloads and prepares MIND (about 700 MB), runs NB1 and the full model on the real week and on the week with planted shifts, and prints their rows of the table. No API key is needed: every LLM answer is cached in `results/llm_cache/` and replayed.
- The whole table in §6 (all eight versions) in one command:
  ```bash
  bash scripts/reproduce_table.sh
  ```
- Random seed(s) used: 0–9 for all main results and ablations; 10–19 for the LLM follow-up (paper §8). Settings were tuned on separate seeds (100 and up).
- Approximate run time on an 8-core laptop, after the download: about 30 minutes for `reproduce_main.sh` (28 minutes measured); about 5–6 hours for `reproduce_table.sh` (NB2 and NB3 take about 50 minutes per run).
- Platform: results were produced on macOS (Apple silicon). On other systems, tiny floating-point differences can change the runs slightly. If an LLM run then meets an alarm that isn't in the cache, it stops with an error unless `ANTHROPIC_API_KEY` is set (each new call costs about $0.0007).

The other experiments in the paper (ablations, the LLM follow-up, Forest Cover) run one config at a time:
```bash
python scripts/run_experiment.py --config configs/<name>.yaml
```
The full list of configs, the commands that build every figure and table, and the paper-to-code map are in the project repository's README (§8).

## 5. Data
- **MIND** (Microsoft News, Nov 9–15, 2019; main dataset). Arms = the 16 news categories shown in impressions; only categories shown in the current impression can be picked. Reward = 1 if the user clicked any shown article in the chosen category. Context (19 numbers) = the category shares of the user's past clicks, updated with their earlier clicks during the week, plus a constant 1. Settings were tuned on MIND-small; results are on MIND-large without MIND-small's users (2.27M impressions). Each run keeps a random 90% of users (2.04M steps) in one chronological pass. Changes are planted by relabeling the arms at 300k, 1M and 1.5M steps, so everything learned about each arm suddenly applies to a different category.
- **Forest Cover Type** (UCI, 581k rows; replication of the original paper). 7 arms (cover types); reward 1 for the correct class; 94 binary features (10 continuous features in 5 bins each, plus 4 wilderness and 40 soil indicators). Drift = the class labels rotate every 500k steps.

MIND is used under the Microsoft Research License and is not included here; `scripts/download_mind.py` downloads it. Forest Cover is downloaded through scikit-learn (`scripts/preprocess_forest_cover.py`).

## 6. Results
MIND, seeds 0–9 (Table 1 of the paper). Lost = clicks lost in the 500k steps after each planted shift, compared with the same seed's run without shifts. Normal week = click rate on the real week. Recovery = steps until the 10-seed mean curve stays above 95% of the no-shift run, averaged over shifts 1–3. Pays off at = changes per 1M steps above which the version beats NB1; a MIND week is about 2M steps. Values are means over seeds; † = clearly different from NB1 (the mean of the 10 seed-paired differences is more than 2 standard errors from zero).

| Method | Lost, shift 1 | Lost, shift 2 | Lost, shift 3 | Normal week (%) | Recovery (k steps) | Pays off at ≥ (per 1M steps) |
|---|---|---|---|---|---|---|
| NeuralBandit NB1 (baseline) | 3,443 | 5,544 | 6,180 | 45.97 | 56 | – |
| NB2 | 3,129 | 6,017 | 6,515 | 45.62† | 60 | never |
| NB3 | 3,186 | 14,238† | 13,894† | 43.57† | 108 | never |
| LinUCB | −2,546† | 24,288† | 29,487† | 44.72† | 157 | never |
| Slow fade | 2,552† | 3,171† | 3,794† | 45.97 | 23 | 0.05 |
| Boost every alarm | 1,932† | 3,195† | 1,884† | 45.74† | 16 | 0.85 |
| Wait-and-recheck rule | 2,424† | 2,467† | 3,180† | 45.87† | 17 | 0.42 |
| **My Neural Bandit++ (full model)** | **2,087†** | **2,760†** | **2,965†** | **45.88†** | **19** | **0.38** |

LinUCB's −2,546 at shift 1 is an artifact: its no-shift run handled a natural news spike badly in that window.

![After a change](figures/fig3_after_a_change.png)

The figure shows each version's reward after a change divided by the same seeds' reward without it (1.0 = no damage). On MIND, the full model's curve recovers in 10k, 11k and 37k steps after shifts 1–3, against NB1's 11k, 45k and 113k.

- The full model gives up 0.09 points of normal-week click rate. Against NB1 it pays off if shifts happen more often than once every 1.29 weeks.
- Forgetting does most of the work: the slow fade alone saves 1,883 clicks per shift over NB1 with no clear normal-week cost. Over the slow fade, the alarm and controller pay off only at about three shifts a week.
- The LLM controller matched the wait-and-recheck rule on seeds 0–9. On new seeds 10–19 it was clearly, but slightly, ahead at shift 3 and in normal weeks.
- Forest Cover: NB1 loses 2.3× and 3.0× as many correct answers as the full model at drifts 2 and 3, but forgetting costs 1.14 points of accuracy without drift (78.05% vs. 79.19%).
- Replication (Forest Cover, accuracy over the last 100k steps): LinUCB 71.9% (original paper: 72%), NB3 72.5% (73%), NB2 80.8% (76%), NB1 82.0% (not reported).
- All LLM calls together cost $3.46.

## 7. Limitations
- **Normal-week cost:** the full model gives up 0.09 points of click rate on MIND's real week. On Forest Cover, forgetting costs 1.14 points of accuracy without drift.
- **The LLM adds little:** it never clearly beat the wait-and-recheck rule on seeds 0–9, and its edge on seeds 10–19 is small. Of the 32 pre-set tests in the follow-up, 7 were clear, and one or two of those could be chance.
- **One alarm, one LLM, one prompt:** we tested only Page-Hinkley with one threshold per dataset, and only Claude Haiku 5.5 with one prompt style. When Claude Sonnet 5.5 re-answered 50 saved alarms, it chose the same action in 35.
- **Planted shifts are extreme:** each relabels every arm at once, the largest possible change, so the break-even points may be optimistic for smaller real changes. We did not test smaller shifts, other timings, or a change to one topic.
- **Data:** MIND's clicks are logged, not from live users, and cover one week; slower changes over months are untested.
- **Scope:** the full model is built only on NB1. NeuralUCB was tried only in short tuning runs, and building the full model on NB2 or NeuralUCB is untested. Only part of the ablations ran on Forest Cover.
- **Seeds:** 10 seeds per result; on Forest Cover a few bad drifts move the averages strongly.

## 8. References
- Elys Allesiardo, Raphaël Féraud, Djallel Bouneffouf. *A Neural Networks Committee for the Contextual Bandit Problem.* ICONIP 2014, LNCS, Springer, pp. 374–381. [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)
- Peter Auer, Nicolò Cesa-Bianchi, Yoav Freund, Robert E. Schapire. *The Nonstochastic Multiarmed Bandit Problem* (EXP3, used by NB2 and NB3). SIAM Journal on Computing 32(1):48–77, 2002.
- Wang Chi Cheung, David Simchi-Levi, Ruihao Zhu. *Learning to Optimize under Non-Stationarity.* AISTATS 2019.
- Shibhansh Dohare et al. *Loss of Plasticity in Deep Continual Learning.* Nature 632:768–774, 2024.
- João Gama, Indrė Žliobaitė, Albert Bifet, Mykola Pechenizkiy, Abdelhamid Bouchachia. *A Survey on Concept Drift Adaptation.* ACM Computing Surveys 46(4), 2014.
- Aurélien Garivier, Eric Moulines. *On Upper-Confidence Bound Policies for Switching Bandit Problems.* ALT 2011.
- Akshay Krishnamurthy, Keegan Harris, Dylan J. Foster, Cyril Zhang, Aleksandrs Slivkins. *Can Large Language Models Explore In-Context?* NeurIPS 2024.
- Saurabh Kumar, Henrik Marklund, Benjamin Van Roy. *Maintaining Plasticity in Continual Learning via Regenerative Regularization* (L2 Init). CoLLAs 2024.
- Lihong Li, Wei Chu, John Langford, Robert E. Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation.* WWW 2010.
- E. S. Page. *Continuous Inspection Schemes.* Biometrika 41(1–2):100–115, 1954.
- Ammar Shaker, Eyke Hüllermeier. *Recovery Analysis for Adaptive Learning from Non-stationary Data Streams.* Neurocomputing 150:250–264, 2015.
- Fangzhao Wu et al. *MIND: A Large-scale Dataset for News Recommendation.* ACL 2020.
- Dongruo Zhou, Lihong Li, Quanquan Gu. *Neural Contextual Bandits with UCB-based Exploration.* ICML 2020.

Code: a partial implementation by the original first author ([TheAmazingElys/NeuralBandit](https://github.com/TheAmazingElys/NeuralBandit)) was consulted as a reference only; no code is copied from it. This project was developed with the help of Claude Code (Anthropic), with the professor's permission; every result, citation and paper change was reviewed and approved by the author.
