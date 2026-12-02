# Yizhi Wang (yw4680): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [paper.pdf](paper.pdf) (ACM format, 8 pages; LaTeX source in `paper/`)  
**Full project, including all 600 per-run result files:** https://github.com/frankwangyizhi/neuralbandit-pp

## 1. Summary
I re-implemented NeuralBandit1–3 and reproduced the paper's Forest Cover
experiments. The baselines match the paper, but the committees do not: their
importance-weighted update multiplies exploratory SGD steps by up to 1,400,
which saturates the networks. NeuralBandit++ keeps the same 15 networks per
arm but trains them as bootstrapped regressors without importance weights, adds
sliding-window replay, explores by tempered Thompson sampling over the committee
and picks configurations with a discounted EXP3. I evaluate it on Forest Cover
and on cost-aware routing between 11 LLMs (RouterBench), with a new model, a
price cut and a task shift.

## 2. What I changed vs. NeuralBandit
| Change | Where |
|---|---|
| **Update rule.** No `1/P_t(k)` importance weight: each network regresses the rewards of its own arm. | `nbpp/algorithms/neuralbandit_pp.py` (`update`) |
| **Committee.** 5 hyper-parameter configurations × 3 bootstrap replicas per arm (the original 15 networks), each replica weighting every observation by a Poisson(1) draw (online bagging). | `nbpp/algorithms/neuralbandit_pp.py`, `nbpp/models/committee.py` |
| **Exploration.** Each arm is scored by `mean + τ·(replica − mean)` from a random replica (tempered bootstrapped Thompson sampling, τ = 0.25), with a 0.5% uniform floor. New arms start optimistic. | `neuralbandit_pp.py` (`select`), `committee.py` (`add_arm`) |
| **Replay.** The last 2,000 observations of each arm are kept with their bootstrap weights, and a minibatch of 8 is replayed after every step. | `neuralbandit_pp.py`, `committee.py` (`backward_batch`) |
| **Model selection.** EXP3 log-weights are discounted (δ = 0.9999 on Forest Cover, 0.999 on RouterBench), so old evidence fades. | `nbpp/exploration/exp3.py` |
| **New problem setting.** Cost-aware LLM routing: MiniLM prompt embeddings as contexts, quality − λ·cost reward, arms that can be added at run time, three drift scenarios. | `nbpp/envs/routing.py`, `nbpp/llm/embed.py` |

The original algorithms are re-implemented in `nbpp/algorithms/neuralbandit.py`,
and the baselines (LinUCB, linear Thompson sampling, Banditron, NeuralTS, kNN
router) are in `nbpp/algorithms/baselines.py`. All policies share one API:
`select(x)`, `update(x, k, reward)`, `add_arm()`.

## 3. Why I expected it to help
- **Importance weights.** The original update is unbiased in expectation, but
  each exploratory step is multiplied by K/γ (1,400 on Forest Cover, 2,200 with
  11 LLMs). One such step pushes the sigmoid units into saturation, where
  gradients vanish. This is a likely cause of the "bad local minimum" the
  authors report. Fitting each network to its own arm's rewards, as NeuralUCB
  and NeuralTS do, keeps the variance bounded.
- **Committee disagreement as uncertainty.** Bootstrapped ensembles approximate
  posterior sampling (Osband et al., 2016; Eckles & Kaptein, 2014), and online
  bagging makes them incremental (Oza & Russell, 2001). The original committee
  uses its diversity only to pick a model.
- **Replay.** The original uses each observation once. Replay (Lin, 1992)
  reuses data, and a sliding window limits how long stale data survive a drift.
- **Discounted EXP3.** Undiscounted EXP3 accumulates the whole history and
  switches slowly after a change. Discounting is the same idea as discounted or
  sliding-window UCB (Garivier & Moulines, 2011).

## 4. Setup and how to run my code
- Python 3.11; dependencies with the exact versions I used are in `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces my main result):
  ```bash
  python reproduce.py
  ```
  This downloads both datasets (about 110 MB), embeds the RouterBench prompts,
  re-runs the RouterBench experiment at λ = 0.1 (10 routers × 10 seeds), rebuilds
  the tables and figures, and prints the reproduced utilities next to the ones
  reported in the paper. `python reproduce.py --all` re-runs every experiment in
  the paper, including Forest Cover. Interrupted runs resume where they stopped.
- Random seed(s) used: Forest Cover runs 0–9 (they set the start position in the
  stream and the network initialization); RouterBench stream seeds 2–11 (seeds
  0–1 were used while developing the method and are excluded); ablations use
  seeds 0–1 (Forest Cover) and 2–6 (RouterBench).
- Approximate run time: `python reproduce.py` took 12 minutes on a 20-thread
  desktop CPU with 16 workers, starting from an empty folder. About 10 minutes go
  to embedding the prompts on the CPU and about 2 minutes to the 100 bandit
  runs; expect longer on a laptop, mostly for the embedding step. In that clean
  run it reproduced every number of the RouterBench table exactly.
  `python reproduce.py --all` needs about 63 CPU-hours (about 6 hours on 20
  threads); Forest Cover is the expensive part.
- Tests: `python -m pytest tests -q` (gradient check, EXP3, every policy).

## 5. Data
- **Forest Cover Type** (UCI ML Repository), as in the original paper: 581,012
  instances. Each of the 10 continuous variables becomes 5 equal-frequency binary
  variables, and the 44 categorical indicators are kept, giving 94 binary
  features. The 7 cover types are the actions, and the reward is 1 for the
  true class. There are two streams: a stationary one (10⁶ rounds) and one where
  the classes rotate every 5·10⁵ rounds (2·10⁶ rounds).
- **RouterBench** (Hu et al., 2024; 0-shot split): 36,497 prompts from 86
  tasks, each answered by 11 LLMs with a quality score in [0, 1] and a dollar
  cost. The context is the prompt's MiniLM embedding (all-MiniLM-L6-v2),
  reduced to 64 dimensions by PCA fitted on a 20% offline split. The actions are
  the LLMs. The reward is quality − λ·min(cost / mean GPT-4 cost, 3) with
  λ = 0.1, and only the chosen LLM's outcome is revealed. The other 80% of the
  prompts (29,198) form the stream. In the drift scenarios, GPT-4 joins after a
  third of the stream, GPT-4's price drops 10× halfway, or multiple-choice
  tasks are followed by generation tasks.

## 6. Results
**Forest Cover Type** (mean ± std over 10 seeds; 5 for the diagnostic row)

| Method | Accuracy, last 10⁵ rounds (stationary) | Cumulative regret ×10⁵ (class rotations) |
|---|---|---|
| NeuralBandit2 (baseline; paper reports 76%) | 67.0 ± 1.2% | 7.72 ± 0.52 |
| NeuralBandit3 (baseline; paper reports 73%) | 53.6 ± 5.0% | 11.64 ± 1.30 |
| NeuralBandit3 without importance weights (diagnostic) | 78.1 ± 0.2% | 5.68 ± 0.07 |
| LinUCB | 71.9 ± 0.1% | 12.13 ± 0.99 |
| NeuralTS | 74.3 ± 0.6% | 6.08 ± 0.06 |
| **My Neural Bandit++** | **78.1 ± 0.3%** | **5.30 ± 0.02** |

**RouterBench, λ = 0.1** (mean utility ± std over 10 seeds; higher is better)

| Method | Utility | Quality | Cost per 1k prompts |
|---|---|---|---|
| NeuralBandit3 (baseline) | 0.573 ± 0.030 | 0.606 | $1.13 |
| NeuralBandit2 (baseline) | 0.574 ± 0.027 | 0.613 | $1.31 |
| LinUCB | 0.687 ± 0.004 | 0.715 | $0.93 |
| Linear Thompson sampling | 0.693 ± 0.015 | 0.731 | $1.26 |
| NeuralTS | 0.676 ± 0.029 | 0.732 | $1.90 |
| Always GPT-4 | 0.683 | 0.780 | $3.30 |
| kNN router (supervised, trained on 80,289 labeled calls) | 0.731 | 0.767 | $1.22 |
| **My Neural Bandit++** | **0.690 ± 0.004** | 0.732 | $1.41 |

![Forest Cover regret](figures/covertype_regret.png)

On Forest Cover, NeuralBandit++ has the lowest regret on both streams. After a
class rotation it recovers in 102k rounds on average, against 166k for
NeuralBandit2 and 271k for NeuralBandit3.

![RouterBench learning curves](figures/routing_learning.png)

On RouterBench, NeuralBandit++ learns fastest early on. It ties LinUCB and
linear Thompson sampling overall, and beats always calling GPT-4 at 57% lower
cost. After each drift (new model, price cut, task shift) it improves on
NeuralBandit3 by 0.06–0.14 utility (`figures/routing_drift.png`). The
ablations (paper, Section 7.6) show that the gains come from removing the
importance weights and from replay.

## 7. Limitations
- **Some of my additions did not pay off.** The components I added for
  exploration and drift (tempered committee sampling, the Poisson bootstrap,
  the discounted EXP3) did not help on either benchmark. Removing them leaves
  Forest Cover regret unchanged or lower, and raises RouterBench utility by up
  to 0.018. The replay-only variant is the best neural router I tested, but I
  defined it after seeing the ablation, so it needs confirmation on new data.
- **It does not beat the strongest baselines on RouterBench.**
  NeuralBandit++ ties LinUCB and linear Thompson sampling. LinUCB adopts a newly
  added model faster (0.711 vs 0.678 utility afterwards). A supervised kNN
  router is best while the set of models is fixed, although it needs a
  labeled training set and cannot use models released after training.
- **I could not reproduce the original committees' accuracy.** The paper
  leaves some implementation details unspecified, which may explain part of the
  gap.
- **The routing bandit is simulated.** Feedback comes from RouterBench's logged
  answers, so there is no latency, no rate limits and no provider-side model
  updates. The models and prices date from 2023. Cost is folded into a scalar
  utility instead of a budget constraint.
- **Statistical and theoretical limits.** There is no regret guarantee. τ, the
  window and the discount were only lightly tuned. The Forest Cover ablations
  use 2 runs per variant, and the RouterBench drift scenarios use 5 seeds.
- **Exact numbers can shift slightly.** `reproduce.py` recomputes the prompt
  embeddings, which can differ slightly across library versions or hardware.

## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. E. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Comput. 2002.
- L. Li, W. Chu, J. Langford, R. E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010.
- S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013.
- S. M. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction. ICML 2008.
- D. Zhou, L. Li, Q. Gu. Neural Contextual Bandits with UCB-based Exploration. ICML 2020.
- W. Zhang, D. Zhou, L. Li, Q. Gu. Neural Thompson Sampling. ICLR 2021.
- I. Osband, C. Blundell, A. Pritzel, B. Van Roy. Deep Exploration via Bootstrapped DQN. NeurIPS 2016.
- D. Eckles, M. Kaptein. Thompson Sampling with the Online Bootstrap. arXiv:1410.4009, 2014.
- N. C. Oza, S. Russell. Online Bagging and Boosting. AISTATS 2001.
- L.-J. Lin. Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching. Machine Learning 1992.
- A. Garivier, E. Moulines. On Upper-Confidence Bound Policies for Switching Bandit Problems. ALT 2011.
- Q. J. Hu et al. RouterBench: A Benchmark for Multi-LLM Routing System. arXiv:2403.12031, 2024.
- N. Reimers, I. Gurevych. Sentence-BERT. EMNLP 2019; W. Wang et al. MiniLM. NeurIPS 2020.
- J. A. Blackard, D. J. Dean. Forest cover types from cartographic variables. Computers and Electronics in Agriculture, 1999.
- Data: Forest Cover Type (UCI Machine Learning Repository); RouterBench (`withmartian/routerbench` on Hugging Face).
