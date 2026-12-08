# Rahima Abbasova (ra3531): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [`paper/main.pdf`](paper/main.pdf) (ACM sigconf format; LaTeX source in `paper/`)  
**Track:** 8 (LLM agents + bandits)

## 1. Summary
**Part 1** reproduces *A Neural Networks Committee for the Contextual Bandit Problem* on the Forest Cover Type data set.
**Part 2** finds the weak points of that method and proposes **NeuralBandit++**: a neural bandit that is much more accurate, recovers from label drift in a few thousand steps, and can call tools, including a real LLM, while staying robust when a tool changes what its outputs mean. It is also applied to EV battery-pack fault diagnosis.

## 2. What I changed vs. NeuralBandit

| Weak point | Change | Code |
|---|---|---|
| Continuous features cut into only 5 bins: even supervised learning stops at 87.6% | Multi-resolution encoding (5, 10, 20 and 40 bins at once): ceiling 92.9% | `neuralbandit_pp/data.py` |
| Seven per-arm networks that share nothing, the EXP3 committees (NB2/NB3) are worse than one network | One shared network with a softmax over the arms, complementary-label loss, importance-weight cap 3 | `models/shared_trunk.py`, `algorithms/nbpp.py` |
| ~28k steps to recover from the paper's label drift | Latent label map: stable internal labels + a 7x7 table that follows the drift | `nonstationary/latent_map.py` |
| No tools or LLMs | Cost-aware router over the own network, classical tools and an LLM, hybrid label maps, UCB and abandonment-aware re-probing for tools whose outputs change meaning | `llm/` |

Files:
```
NeuralBandit_Reproduction.ipynb   Part 1: reproduction of NB1/NB2/NB3 and the baselines
02_neuralbandit_pp.ipynb          Part 2: all NeuralBandit++ code with explanations, demos, final tables and figures
neuralbandit_pp/                  the Part 2 code as a Python package (the notebook writes these files)
  data.py                         Covertype, encodings, label drift
  algorithms/                     NeuralBandit 1/2/3 (+ ladder steps), LinUCB, NeuralBandit++
  models/                         shared network and its loss
  exploration/                    exploration schedule
  nonstationary/                  latent label map
  llm/                            router, tool agent, tools, LLM answers
  ev_battery.py                   second data set: EV battery-pack fault diagnosis (CH-BatteryGen)
  routing.py                      LLM routing on saved answers (RouteLLM MMLU)
  evaluation/                     metrics (regret, held-out accuracy, adaptation time, cost)
experiments/                      one script per experiment, run_all.sh, aggregate.py, make_figures.py
llm_tool/llm_tool.py              calls Claude (Batch API) to produce the LLM tool's answers
results/                          Part 1 saved results + Part 2 per-run results, tables, cached LLM and tool answers
figures/                          all figures (Part 1: figure1_reproduction.png, regret_vs_paper.png,
                                  recovery_after_drift.png; Part 2: fig1-fig6)
paper/                            the paper (LaTeX source, references, figures, PDF)
data/                             data sets (downloaded automatically; only the EV battery features are stored)
```

## 3. Why I expected it to help
- **Encoding:** with only 5 bins per feature, even a model trained with all labels stops at 87.6%, so no bandit can do better. Coarse bins generalise early and fine bins allow precise decisions later.
- **Shared network:** what one action learns about the context is then available to all actions. A wrong answer is a *complementary label* (Ishida et al., 2017): it says which class the context does *not* belong to, so every failure updates all outputs. Capping the importance weight stops rare exploration rounds from producing very large steps.
- **Latent label map:** under the paper's drift the classes are renamed but the data does not change, so the network's knowledge is still correct and only the names of its outputs are wrong. Relearning a small table of names is much faster than relearning the whole network.
- **Tool agent (Track 8):** an LLM or a classical tool can be more accurate than the own network but costs money, so the agent should learn when it is worth paying for. A tool can also change what its outputs mean (e.g. a renumbered class list); per-tool label maps and re-probing let the agent keep using it instead of abandoning it.

## 4. Setup and how to run my code
- Python version and dependencies: Python 3.10+, see `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces my main result: NeuralBandit++ on Covertype under the paper's label drift, held-out accuracy 91.7% for seed 0):
  ```bash
  python experiments/run_main.py NBPP_final drift 0
  ```
  Replace `drift` with `stat` for the stationary stream, and `NBPP_final` with `NB1_paper`, `NB2`, `NB3` or `LinUCB` for the baselines.
- Everything in the paper (all methods, seeds, Track 8, LLM tool, EV battery data), then the tables and figures:
  ```bash
  cd experiments
  python build_tool_bank.py                     # frozen tools for Track 8
  python prepare_llm_data.py                    # knowledge base and retrieval for the LLM tool
  bash run_all.sh                               # every run in the paper
  python aggregate.py && python make_figures.py # tables (results/tables) and figures (figures/)
  ```
- Code walkthrough with short demo runs: `jupyter notebook 02_neuralbandit_pp.ipynb`
- Part 1: `jupyter notebook NeuralBandit_Reproduction.ipynb`, set `MODE` in the first code cell:

  | `MODE` | What happens | Time |
  |---|---|---|
  | `"load"` (default) | loads the saved results (10 runs × 2.3M steps, `results/precomputed_results.npz`) and draws all plots | seconds |
  | `"quick"` | re-runs everything on a short stream (200k steps, 2 runs) to check the code | ~2 min |
  | `"full"` | re-runs the whole experiment with the paper's protocol | ~1-2 h |

- Random seed(s) used: 0-9 for the main methods, 0-4 for intermediate ladder steps and the EV battery data, 0-2 for the remove-one ablations. The data is shuffled once with seed 0.
- Approximate run time: the one command above about 2 minutes on one CPU core; everything (`run_all.sh`) about 5 hours on 2 CPU cores.

**LLM answers.** The answers used in the paper are saved in `results/llm_results.csv` (zero-shot, RAG, renamed RAG) and `results/llm_results2.csv` (RAG with better retrieval), so no API key is needed to rerun the experiments. To regenerate them (about $6 in total) you need your own Anthropic API key:

```bash
pip install anthropic pandas
export ANTHROPIC_API_KEY=...                   # input your API key
python experiments/prepare_llm_data.py         # creates llm_tool/knowledge_base.csv and stream_rows.csv
cd llm_tool
python llm_tool.py estimate zs rag rag_v2      # example prompt + expected cost, no API calls
python llm_tool.py test     zs rag rag_v2      # 10 rows per version with the normal API (a few cents)
python llm_tool.py submit   zs rag rag_v2      # submits Message Batches (50% cheaper)
python llm_tool.py status   zs rag rag_v2      # progress of the batches
python llm_tool.py collect  zs rag rag_v2      # writes llm_results_zs_rag_rag_v2.csv
```
The paper used `zs rag rag_v2` (-> `results/llm_results.csv`) and `rag2 rag2_v2` (-> `results/llm_results2.csv`). New accounts can have at most ~100k batch requests in progress, so submit the versions in two groups if needed.

## 5. Data
- **Forest Cover Type** (UCI, 581,012 rows; downloaded automatically, or put `covtype.data` in `data/`). Context = the plot's features, action = one of the 7 cover types, reward = 1 if it is the right one. Stream: the shuffled data set. The agent learns online on the first 80% (played in a loop, 2.3M steps), held-out accuracy is measured on the last 20%. Label drift: every 500k steps all labels rotate by one (the paper's protocol). Feature drift (not a relabelling) is used to show the limit of the latent map.
- **Track 8 tools:** reward = correct - cost of the call. The LLM tool costs 0.05 per call (zero-shot 0.02).
- **EV battery faults** (CH-BatteryGen, Liu et al., ICLR 2026; 1,000 electric vehicles, LFP and NCM packs, 19,478 charging/discharging segments). One round = one segment, context = 21 physics-based features of how the most deviant cell's voltage differs from the pack median (offset, slope vs current = extra resistance, slope vs SOC = capacity, values at high and low SOC, spread, SOC range, current, temperature, duration) + charge/discharge and chemistry flags, 4 arms (normal, self-discharge, high internal resistance, low capacity), split by vehicle, 500k steps, drift = labels rotate every 125k steps, chemistry switch = 250k steps on LFP packs, then 250k on NCM packs. NeuralBandit++'s step size is scaled by 42 / (active inputs per round), 42 being Covertype's, because this data has 86 active inputs, without it the network diverges and always answers "normal". Downloaded automatically from the CH-BatteryGen GitHub release (https://github.com/CH-BatteryGen/dataset-warehouse, `V1.0.7z`, 369 MB; 8.7 GB unpacked) the first time it is needed. The computed segment features are stored in `data/ev_battery_features.npz`, so the experiments run without the download.
- **LLM routing** (RouteLLM: 14k MMLU questions answered by GPT-4 and Mixtral-8x7B, cloned automatically from https://github.com/lm-sys/RouteLLM): context = TF-IDF of the question -> 10 SVD components (binned like Covertype) + subject, the first 10% of questions are used only to fit these features, each question is seen once, price = LAMBDA x the model's mean cost/the most expensive model's.

## 6. Results

**Part 1, reproduction.** Accuracy of the last 100k predictions, stationary stream (paper vs. reproduction):

| Method | Paper | Reproduction |
|---|---|---|
| NB2 | 76% | ≈ 75% |
| NB3 | 73% | ≈ 71% |
| LinUCB | 72% | 72% |
| CTS | 73% | 72% |
| Banditron | 57% | 59% |
| NB1 (not in the paper's figure) | - | ≈ 78% |

The ranking of the methods and NB3's regret under drift match the paper, the differences and the implementation choices the paper does not specify are listed at the end of the notebook.

![Part 1](figures/figure1_reproduction.png)

**Part 2, Covertype.** Held-out accuracy = the final model on 20% of rows never used for training (mean ± std over 10 seeds, 2.3M steps). "Drift" = all class labels rotate every 500k steps, as in the paper.

| Method | no drift | label drift | steps to recover after a drift |
|---|---|---|---|
| NB1 (paper) | 78.5 ± 0.4 | 73.6 ± 0.6 | 28,235 |
| NB2 (paper) | 75.9 ± 2.7 | 72.2 ± 1.7 | 28,283 |
| NB3 (paper) | 71.0 ± 0.7 | 62.7 ± 12.6 | 50,023 |
| LinUCB | 72.0 ± 0.0 | 38.4 ± 0.0 | never (within 200k) |
| **NeuralBandit++** | **91.7 ± 0.1** | **91.4 ± 0.3** | **4,348** |

With full labels (supervised learning, same features) the ceiling is 92.9%. Measured as in the original paper (against an offline classifier with 93% accuracy), the cumulative regret falls by 80% without drift and by 81% with drift.

![main comparison](figures/fig1_main_comparison.png)

**Track 8: tools and a real LLM**
* **Frozen tools** (random forest 92.0%, cost 0.05; kNN 75.0%, cost 0.01; logistic regression 71.9%, cost 0.004): the final agent (hybrid label maps, UCB, re-probing) loses nothing without drift, recovers 83k of the 91k reward lost under label drift, and keeps calling the strong tool after it renames its outputs (68% of rounds vs 1% without the maps).
* **Real LLM tool** (Claude Haiku 5.5 with a retrieval-augmented prompt, 86.8% accurate): when its class numbering is changed halfway through, a naive agent drops to 2.6% accuracy, the proposed agent learns the new numbering, keeps using the LLM and ends at 84.9%.
* **Routing among real LLMs** on saved answers (RouteLLM: 14k MMLU questions, GPT-4 vs Mixtral-8x7B): the online router matches the best single model and, when the strong model is silently downgraded, cuts its calls from 46% to 10% within 2k questions.

![LLM tool](figures/fig5_llm_tool.png)

**EV battery-pack fault diagnosis.** Held-out = 200 vehicles never seen online, 5 seeds, same method and settings as on Covertype.

| Method | accuracy | macro-F1 | macro-F1, label drift | accuracy on NCM after an LFP -> NCM switch |
|---|---|---|---|---|
| NB1 / NB2 / NB3 (paper) | 90.4 / 88.7 / 89.5 | 76.2 / 68.5 / 73.2 | 63.9 / 54.6 / 65.1 | 88.7 / 87.7 / 87.1 |
| LinUCB | 89.4 | 71.8 | 59.3 | 85.7 |
| **NeuralBandit++** | **91.8** | **80.8** | **81.3** | **91.0** |

A random forest trained with full labels on the same features reaches 92.4% (macro-F1 81.6), trained on LFP packs only it gets 81.1% on NCM packs (macro-F1 30.3). Always answering "normal" gives 80.0%.

![EV battery faults](figures/fig6_ev_battery.png)

Every number is in `results/tables/tables.md`.

## 7. Limitations
* The latent label map helps when classes are renamed; it does not help (and slightly hurts) when the features themselves change meaning. Its Thompson-sampling remapping costs up to 0.6 points when nothing drifts.
* On short streams where the LLM tool is much better than the own network, always calling the LLM (through the proposed label maps) beats routing.
* EV battery faults: the data is generated by a model calibrated on real fleet data, not raw telemetry. NeuralBandit++ is close to the full-label random forest on the same features (macro-F1 80.8 vs 81.6), so the features, not the learner, are now the limit, mild self-discharge and low-capacity packs are still often diagnosed as normal.
* LLM routing: the router matches the best single model but stays far from the per-question oracle, RouteLLM has only two models.
* The LLM experiments use one model (Claude Haiku 5.5) and one kind of prompt change (a reordered class list).

## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- L. Li, W. Chu, J. Langford, R. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation (LinUCB). WWW 2010.
- S. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction (Banditron). ICML 2008.
- S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013.
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. Schapire. The Nonstochastic Multiarmed Bandit Problem (EXP3). SIAM J. Computing 2002.
- T. Ishida, G. Niu, W. Hu, M. Sugiyama. Learning from Complementary Labels. NeurIPS 2017.
- I. Ong et al. RouteLLM: Learning to Route LLMs with Preference Data. ICLR 2025.
- Q. Liu et al. Battery Fault: A Comprehensive Dataset and Benchmark for Battery Fault Diagnosis. ICLR 2026.
- J. Blackard, D. Dean. Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types from Cartographic Variables. Computers and Electronics in Agriculture 1999.
- Full list: `paper/refs.bib`.
