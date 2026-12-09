# Jiayi Wu (jw4785): Tracking committees for NeuralBandit

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [`paper.pdf`](paper.pdf) (ACM sigconf, LaTeX sources in `paper/`)

## 1. Summary
Implemented as printed, NeuralBandit's importance-weighted update (each gradient step divided by the probability of the played action) multiplies exploratory steps by about 1,400 at the paper's exploration rate and saturates the networks; the committees reach 61–63% on Forest Cover Type instead of the published 73–76%. My extension, the **tracking committee**, trains the members without that weight and replaces EXP3 member selection with loss-based exponential weights plus fixed share, so every member is scored on every round. It improves accuracy on the stationary stream and recovers much faster after concept drift. I also apply it to routing questions among four language models with a mid-stream price change.

## 2. What I changed vs. NeuralBandit
Networks, the 15-configuration committee (hidden sizes {1,5,25,50,100} × learning rates {0.01,0.1,1}) and ε-greedy exploration (γ = 0.005) are unchanged. Three things change:

1. **Update rule:** members take the plain gradient step instead of the step divided by the action probability `p_t`.
2. **Committee weighting:** EXP3 credits only the one sampled member, with an importance weight. The tracking committee keeps one weight vector per action and updates it every round from **all** members' squared prediction errors on the played action, `w_m ← w_m · exp(−β ℓ_m)`, followed by fixed share `w ← (1−α) w + α/M` (β = 4, α = 0.001).
3. **Acting:** each action is scored by the weighted mean of the members' predictions instead of by one sampled member.

Files: everything is in one C++17 engine, `study/engine/bandit.cpp`. The update weight is the line `double weight = 1.0 / std::max(choice.p, s.clip);` in `NeuralAgent::observe` (`clip=0` is the original rule, `clip=1` mine); the new weighting is `struct Hedge`; the original EXP3 is `struct Exp3`. The same engine also implements the original NB1/NB2/NB3, LinUCB, Banditron and context-free baselines, so all methods share data handling, random streams and the feedback interface.

## 3. Why I expected it to help
- At γ = 0.005 and K = 7 an exploratory action has `p_t ≈ 7×10⁻⁴`. A sigmoid unit pushed by a step 1,400 times the learning rate saturates and its gradient vanishes. Without the weight, each per-action network still regresses on an unbiased observation of E[reward | context, action].
- Every member already computes its prediction for the played action in order to train, so its prediction loss is available for free. Weighting members by that loss is prediction with expert advice, where exponential weights converge quickly and fixed share tracks a best expert that changes over time (Herbster & Warmuth, 1998; Cesa-Bianchi & Lugosi, 2006). EXP3 instead learns from one importance-weighted credit per round and is slow to move after a change.

## 4. Setup and how to run my code
- Python 3.10–3.12; dependencies in `requirements.txt`. A C++17 compiler (`c++`; on macOS `xcode-select --install`) is needed only to rerun experiments.
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command; prints the main results from the stored summaries in a few seconds):
  ```bash
  python reproduce.py
  ```
  The per-run window logs are not stored in this folder to keep it small; their summaries are in `study/forest/results/` and `study/routing/results/` (`summary.csv`, `paired.csv`, `by_run.csv`). To regenerate every log, table and figure from scratch:
  ```bash
  python reproduce.py --rerun
  ```
  The original logs are kept in this fork's history: https://github.com/jwu-apmath/neuralbanditpp-toolkit/tree/4328a13/students/jw4785/study

- Random seeds: 0–9 for all reported Forest and routing runs, 0–4 for ablations; seed 100 was used only for tuning (record in `study/forest/tuning.csv`).
- Approximate run time: `python reproduce.py` a few seconds; `--rerun` about 3–4 CPU hours on two cores (380 Forest runs of 1.5 million rounds, 480 routing runs).
- Runs are deterministic on a given platform. The included logs were produced on Linux (GCC/libstdc++). On macOS (libc++) the random-number implementations differ, so individual trajectories and per-seed numbers differ, while the means agree within seed-to-seed variation.
- A single run by hand, e.g. the tracking committee on the drifting stream:
  ```bash
  c++ -std=c++17 -O3 study/engine/bandit.cpp -o bandit && ./bandit --self-test
  python -c "import sys; sys.path.insert(0,'study/engine'); import streams; streams.forest_stream('forest.bin')"
  ./bandit data=forest.bin algo=ltc act=mean clip=1 eta=4 share=0.001 shift=rotate seed=0 \
    configs=1:0.01,1:0.1,1:1,5:0.01,5:0.1,5:1,25:0.01,25:0.1,25:1,50:0.01,50:0.1,50:1,100:0.01,100:0.1,100:1
  ```

## 5. Data
- **Forest Cover Type** (UCI Covertype, CC BY 4.0): ten continuous fields each become five equal-frequency indicators and the 44 binary fields are kept, giving 94 binary inputs (cut points fitted on the 348,607 rows used). **Context**: these 94 features; **actions**: the 7 cover types; **reward**: 1 if the chosen type is correct, else 0. The rows are replayed in a loop for 1.5 million rounds. In the *cyclic* condition the labels rotate by one class every 500,000 rounds, as in the source paper. Prepared data: `original/NeuralBandit_Final_Project/02_Stage2_Baselines/data/forest_prepared.npz`.
- **LLM routing** (RouterBench cached outputs and costs on GSM8K training questions): the 4,028 questions on which all four models' cached answers yield a parseable final number. **Context**: 71 question features (TF–IDF/SVD plus structural statistics); **actions**: Mistral 7B, WizardLM 13B, Claude Instant v1, Claude v2; **reward**: `(match + λ·(1 − cost/C)) / (1+λ)`, observed only for the chosen model. Conditions: stationary (λ = 0.25), model rotation every 40,000 rounds, and a temporary 90% price cut for Claude v2 between rounds 40,000 and 80,000 (λ = 1). Raw model answers are not included; only per-question correctness and cost are.

## 6. Results
Forest Cover Type, 1.5 million rounds, mean ± SD over 10 seeds. Accuracy over the last 100,000 rounds; *after shift* is the mean accuracy over the 100,000 rounds after each label rotation.

| Method | Stationary accuracy (%) | Cumulative regret vs 93% (×10³) | Cyclic accuracy (%) | After shift (%) |
|---|---|---|---|---|
| NeuralBandit2, printed update | 62.97 ± 1.03 | 493 ± 19 | 57.11 ± 1.58 | 40.72 ± 3.27 |
| NeuralBandit3, printed update | 61.49 ± 1.68 | 513 ± 20 | 54.12 ± 3.54 | 38.32 ± 4.39 |
| NeuralBandit2, unweighted update | 79.85 ± 0.49 | 237 ± 3 | 75.63 ± 1.13 | 52.39 ± 6.19 |
| NeuralBandit3, unweighted update | 79.70 ± 0.28 | 246 ± 3 | 75.70 ± 0.49 | 64.92 ± 1.73 |
| **My Neural Bandit++ (tracking committee)** | **81.20 ± 0.18** | **218 ± 2** | **77.76 ± 0.12** | **69.52 ± 0.97** |
| LinUCB | 72.15 ± 0.14 | 317 ± 1 | 63.81 ± 8.39 | 13.58 ± 2.11 |
| Banditron | 58.27 ± 1.46 | 545 ± 10 | 56.40 ± 2.19 | 43.59 ± 2.07 |

Seed-paired differences against unweighted NB2 / NB3: stationary +1.35 [1.00, 1.70] / +1.49 [1.28, 1.70] points; after shift +17.1 [12.5, 21.8] / +4.6 [3.1, 6.1] points. The source paper reports 76% (NB2), 73% (NB3), 72% (LinUCB) and 57% (Banditron) on the stationary stream.

![Forest results](paper/forest_streams.png)

Figure: (a) the tracking committee has the lowest cumulative regret; (b, c) after each label rotation it drops least and recovers fastest, while LinUCB stays near 13% for hundreds of thousands of rounds.

Ablations (Table 3 of the paper, seeds 0–4): without fixed share the stationary gain remains but recovery after drift fails in some seeds (53.5 ± 12.0% after shift); adding fixed share to EXP3 instead costs about 5 points on the stationary stream. Both components are needed.

LLM routing (Table 4): the tracking committee is the best NeuralBandit variant under change (+0.16 to +0.31 utility points over NB2/NB3, paired 95% intervals above zero), but a context-free discounted ε-greedy learner does as well, and LinUCB adapts slowly to the price change.

## 7. Limitations
- The source paper does not say how its update was implemented; the printed and unweighted variants bracket its numbers from below and above. Its Figure 1 runs to about 2.25 million rounds, ours to 1.5 million. Contextual Thompson sampling, which the source also reports, was not implemented.
- The Forest stream replays a fixed set of rows, so accuracy measures learning and adaptation on a repeated stream, not generalisation to new data.
- The tracking guarantee bounds prediction loss on played actions, not decision regret. β and α were tuned on a single seed. Acting on the weighted mean costs M forward passes per action; the "leader" variant keeps the original cost and most of the gain.
- Label rotation is an extreme drift in which every member fails at once; gradual or partial drift was not tested.
- Routing: one cached answer per model and question, a numeric-match scorer on 54% of questions, historical cost estimates, a synthetic rotation, a hypothetical price change, and about 30 passes over the questions. The 71 question features carry little signal about which model will be right (`study/routing/ceiling.py`): even fully supervised classifiers gain at most 1.6 points over a random assignment, against 6–11 points for a perfect ranking.

## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Computing, 2002.
- M. Herbster, M. Warmuth. Tracking the Best Expert. Machine Learning, 1998.
- N. Cesa-Bianchi, G. Lugosi. Prediction, Learning, and Games. Cambridge University Press, 2006.
- L. Li, W. Chu, J. Langford, R. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation (LinUCB). WWW 2010.
- S. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction (Banditron). ICML 2008.
- A. Garivier, E. Moulines. On Upper-Confidence Bound Policies for Switching Bandit Problems. ALT 2011.
- Q. J. Hu et al. RouterBench: A Benchmark for Multi-LLM Routing System. 2024.
- K. Cobbe et al. Training Verifiers to Solve Math Word Problems (GSM8K). 2021.
- J. Blackard. Covertype. UCI Machine Learning Repository, 1998.

## Folder layout
| Path | Contents |
|---|---|
| `reproduce.py` | the one command above |
| `study/engine/` | C++ engine with all learners, stream writer |
| `study/forest/`, `study/routing/` | protocol files and result tables (`results/`); run logs are regenerated by `--rerun` |
| `paper/`, `paper.pdf` | LaTeX sources, figures, and the submitted paper |
| `original/` | earlier project stages: data audit, preparation, cached routing outcomes |
| `final_work/` | an earlier offline study of cost-aware exploration for routing (reported as a negative result in Section 7.3 of the paper); its code is also needed to build the routing streams |
| `demo.py`, `neuralbandit_plus/` | single-question demo of that earlier router |


