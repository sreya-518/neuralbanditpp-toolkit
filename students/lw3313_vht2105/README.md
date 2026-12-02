# Linjie (Brian) Wang (lw3313) and Vandan Tank (vht2105): Neural Bandit++ extension

**Course:** Deep Learning for Data Science
**Base paper:** NeuralBandit (Allesiardo, Féraud \& Bouneffouf, ICONIP 2014)
**Paper:** `paper.pdf` in this folder: *What Makes a Neural Committee Adapt? Revisiting NeuralBandit for Cost-Aware LLM Routing*

## 1\. Summary

We reproduce NeuralBandit on Forest Cover Type and find that the 1/P importance weight in the paper's Algorithm 1 is what makes NB2/NB3 unstable. With it removed, the committee works. Our extension, **DisCo+S**, changes how the committee is used. Members are weighted with full-information discounted Hedge instead of EXP3, and exploration comes from a staleness bonus on rarely played actions instead of ε-greedy. DisCo+S adapts to drift about twice as fast as the best NeuralBandit variant. On cost-aware routing among 11 LLMs (RouterBench), it beats LinUCB when prices or model quality change.

## 2\. What we changed vs. NeuralBandit

* **Update rule:** we drop the 1/P weight. Each action's network takes a plain SGD step on the observed reward. With ε = 0.005 and 7 actions, 1/P reaches about 1,400 on exploratory pulls, and single updates of that size wreck the networks.
* **Committee weighting:** EXP3 over committee members is replaced by **full-information discounted Hedge** (η = 2, discount 0.999). Every member predicts the reward of the played action, so all 15 members can be scored on every round. No importance weighting is needed, and old evidence fades so the committee can switch members after a drift.
* **Exploration:** ε-greedy is replaced by an optimistic score, the Hedge-weighted committee mean + β·(committee std) + c·sqrt(log τ / n\_k). Here n\_k is a discounted count of how often action k was played (c = 0.05, count discount 0.999), so actions not tried for a while get tried again. γ = 0.
* **Files:**

  * `nbr/committee.py`, `run\_committee()`: `ips=0` (no 1/P), `weights=WEIGHTS\_HEDGE`, `select=SELECT\_DISAGREE`, and `count\_c` / `count\_discount` for the staleness bonus.
  * `nbr/runner.py`: maps method names (`DisCo+S` and its ablations) to these settings.

Everything else follows the paper: one network per action, 15 members (hidden size {1, 5, 25, 50, 100} × learning rate {0.01, 0.1, 1}), sigmoid units and squared error.

## 3\. Why we expected it to help

* **No 1/P:** importance weighting makes the gradient unbiased but adds variance that grows with 1/P. With nonconvex networks and a fixed learning rate, a single ×1,400 step pushes the weights into saturation, and the networks do not recover. Plain SGD on the observed action is biased but stable, which is what online learning needs.
* **Full-information discounted Hedge:** EXP3 assumes only the chosen member's loss is observed. In a committee, every member's prediction for the played action can be checked against the reward, so Hedge (Freund \& Schapire, 1997) applies and learns faster. Discounting follows discounted-UCB for switching bandits (Garivier \& Moulines, 2011).
* **Disagreement and staleness bonuses:** committee disagreement is a standard uncertainty signal (query by committee, Seung et al., 1992; deep ensembles, Lakshminarayanan et al., 2017; bootstrapped DQN, Osband et al., 2016). The staleness bonus is a UCB-style count bonus (Auer et al., 2002) with discounted counts. Under drift it forces re-checking actions the committee has written off. ε-greedy re-checks them only by chance.

## 4\. Setup and how to run our code

**Python version and dependencies:** Python 3.10–3.12, see `requirements.txt`.

**Install:**

```bash
pip install -r requirements.txt
```

**Run (one command that reproduces our main result):**

```bash
python reproduce\_main.py
```

This runs NB2 (the paper's Algorithm 1), NB2 without 1/P, LinUCB and DisCo+S on Forest Cover (stationary and drift, 10 seeds) and on RouterBench (4 scenarios, 5 seeds). It writes `results\_main/covtype/full/summary.csv` and `results\_main/router/full/summary.csv` plus figures. Forest Cover downloads itself. RouterBench needs one file (see section 5); without it, the routing part is skipped.

For a smoke test in a few minutes, run `python reproduce\_main.py --quick`. With no downloads at all, run `python reproduce\_main.py --quick --synthetic`.

**Random seed(s) used:**

* Forest Cover is shuffled once with seed 0.
* Run *r* uses seed *r*: seeds 0–9 for Forest Cover and 0–4 for RouterBench.

**Approximate run time:**

* The full `reproduce\_main.py` takes about 2 hours on 4 CPU cores. One Forest Cover run (2.5M steps) takes about 4–5 minutes per method and seed. One RouterBench run (100k queries) takes 10–30 seconds.
* The first RouterBench run also embeds all prompts once. This takes a few minutes on a GPU, longer on a CPU, and is cached in `data/`.
* Interrupted runs can be restarted: finished runs are skipped.

### Reproduce every table and figure in the paper

|Paper item|Command(s)|
|-|-|
|Table 1, Fig. 1–2 (Forest Cover reproduction, DisCo vs baselines, drift)|`python scripts/run\_covtype.py` then `python scripts/plot\_covtype.py --tag full`|
|Table 5, Forest Cover ablations|`python scripts/run\_covtype.py --ablations` then `python scripts/plot\_covtype.py --tag full`|
|Table 2, Fig. 3 (routing, 4 scenarios)|`python scripts/run\_router.py` then `python scripts/plot\_router.py --tag full`|
|Fig. 5 (cost–quality, λ sweep)|`python scripts/run\_router.py --sweep` then `python scripts/plot\_router.py --tag full`|
|Table 5, RouterBench ablations|`python scripts/run\_router.py --ablations` then `python scripts/plot\_router.py --tag full`|
|95% CIs, paired t-tests, overhead|`python scripts/stats\_ci.py`|
|Table 4, Fig. 4 (per-benchmark routing)|`python scripts/run\_router.py --scenarios stationary --tag pertask --algos Random LinUCB NB2 NB2-noIPS NB3-eq1 DisCo DisCo-noBonus DisCo+S DisCo+S-noBonus` then `python scripts/plot\_tasks.py --tag pertask`|
|Baseline sweeps, CTS, Table 6 (why disagreement fails)|`python scripts/run\_router.py --tag improve --algos LinUCB LinUCB-a0.05 LinUCB-a0.1 LinUCB-a0.25 LinUCB-a1 LinUCB-a2 CTS CTS-v0.05 CTS-v0.1 CTS-v0.5 CTS-v1 DisCo DisCo-noBonus DisCo+S DisCo-homo DisCo-homo-noBonus DisCo-homo+Boot DisCo+Opt DisCo+Opt-noBonus` then `python scripts/summarize\_router.py --tag improve`|
|Table 3 (TF-IDF vs sentence embeddings)|`python scripts/run\_router.py --encoder tfidf --tag tfidf --scenarios stationary price\_drop --algos Random LinUCB CTS NB2-noIPS DisCo+S DisCo+Opt` then `python scripts/summarize\_router.py --tag tfidf`|
|NeuralUCB rows (routing)|`python scripts/run\_router.py --tag improve --algos NB1-noIPS NeuralUCB-nu0.001 NeuralUCB-nu0.01 NeuralUCB-nu0.1 NeuralUCB-nu1` then `python scripts/summarize\_router.py --tag improve`|
|NeuralUCB and optimistic-init rows (Forest Cover)|`python scripts/run\_covtype.py --runs 3 --algos NB1-noIPS NeuralUCB-nu0.01 NeuralUCB-nu0.1 NeuralUCB-nu1 DisCo DisCo+S DisCo+Opt DisCo+Opt-noBonus` then `python scripts/plot\_covtype.py --tag full`|

The summary tables and figures from our own runs are already in `results/`; per-run raw files are not committed. Useful options: `--workers N`, `--runs`, `--algos`, `--scenarios`, `--tag`, `--quick`, `--synthetic`.

**Method names in the code:**

* `NB1/NB2/NB3`: paper Algorithm 1 (with 1/P).
* `NB\*-eq1`: the paper's Eq. (1) reading (update only on greedy plays).
* `NB\*-noIPS`: no 1/P.
* `DisCo`: Hedge plus disagreement bonus.
* **`DisCo+S`: our method.**
* `-noBonus`, `-uniform`, `-noDiscount`, `+Boot`: ablations.
* `LinUCB`, `CTS`, `Banditron`, `NeuralUCB`, `Random`: baselines.

## 5\. Data

**Forest Cover Type (UCI, 581,012 rows).** This is the paper's benchmark. It is downloaded automatically through `sklearn.datasets.fetch\_covtype`.

* **Contexts:** the paper's 94 binary features. The 10 continuous variables are cut into 5 equal-frequency bins each, plus 4 wilderness and 40 soil indicators.
* **Actions and reward:** the 7 cover classes are the actions. The reward is 1 if the chosen class is correct, else 0. Only the chosen action's reward is revealed.
* **Stream:** the shuffled data is played in a loop for 2.5M steps. In the drift setting, class labels rotate (1→2, …, 7→1) every 500k steps.

**RouterBench (36,497 prompts × 11 LLMs).** Download `routerbench\_0shot.pkl` into `data/`:

```python
from huggingface\_hub import hf\_hub\_download
hf\_hub\_download("withmartian/routerbench", "routerbench\_0shot.pkl", repo\_type="dataset", local\_dir="data")
```

* **Contexts:** each prompt is embedded with all-MiniLM-L6-v2, then PCA-reduced to 64 dimensions, plus a bias term. TF-IDF + SVD is also available with `--encoder tfidf`.
* **Actions:** which LLM answers the prompt.
* **Reward:** r = (score − λ·c̃ + λ)/(1 + λ), where c̃ is the query cost divided by its 99th percentile. The main results use λ = 1.
* **Replay:** each round samples a logged prompt and reveals only the chosen model's logged score and cost.
* **Scenarios** (T = 100k queries):

  * stationary
  * price\_drop: the most expensive model becomes 10× cheaper at T/2
  * degrade: the best model silently returns the worst model's answers from T/2
  * launch: the best model only becomes available from T/3

## 6\. Results

**Forest Cover: accuracy on the last 100k steps (mean ± std, 10 seeds)**

|Method|Stationary|Drift|
|-|-|-|
|NeuralBandit NB2, Algorithm 1 as written (baseline)|0.634 ± 0.031|0.504 ± 0.053|
|NeuralBandit NB2, Eq. (1) reading (reproduces the paper's 0.76)|0.789 ± 0.008|0.661 ± 0.051|
|NeuralBandit NB2 without 1/P|0.813 ± 0.003|0.711 ± 0.008|
|LinUCB|0.721 ± 0.002|0.542 ± 0.067|
|**Our Neural Bandit++ (DisCo+S)**|**0.826 ± 0.002**|**0.783 ± 0.003**|

After a drift, DisCo+S takes 42k steps on average to get back to 90% of its pre-drift accuracy. NB2 without 1/P takes 95k and LinUCB 392k. DisCo+S beats NB2 without 1/P by +1.4 points (stationary) and +7.2 points (drift), with paired t-test p < 1e-6 in both settings.

**RouterBench: mean reward per query at λ = 1 (mean ± std, 5 seeds)**

|Method|stationary|price\_drop|degrade|launch|
|-|-|-|-|-|
|NeuralBandit NB2, Algorithm 1 (baseline)|0.789 ± 0.007|0.803 ± 0.010|0.786 ± 0.011|0.789 ± 0.007|
|NeuralBandit NB2 without 1/P|0.814 ± 0.001|0.831 ± 0.001|0.813 ± 0.001|0.813 ± 0.001|
|LinUCB|**0.822 ± 0.001**|0.832 ± 0.001|0.810 ± 0.001|**0.821 ± 0.000**|
|**Our Neural Bandit++ (DisCo+S)**|0.820 ± 0.001|**0.841 ± 0.002**|**0.819 ± 0.001**|0.820 ± 0.001|

DisCo+S beats LinUCB after a price drop (+0.0095, p = 0.0002) and after a silent degradation (+0.0090, p = 0.0001). It ties on launch (p = 0.18) and trails slightly on stationary (−0.0021, p = 0.008).

!\[Forest Cover, drift](results/covtype/full/fig\_window\_drift.png)

Accuracy over time with class rotation every 500k steps. After each rotation, DisCo+S drops and recovers within about 40k steps. The original NeuralBandit and LinUCB stay down far longer or do not recover at all.

!\[RouterBench regret](results/router/full/fig\_router\_regret.png)

Cumulative regret on RouterBench in the four scenarios. DisCo+S pulls away from LinUCB after the price drop and the degradation at T/2.

More figures are in `results/`: the reproduction plot, ablations, the cost–quality curve and per-benchmark routing.

## 7\. Limitations

* **The disagreement bonus does not help.** Removing it improves Forest Cover by about 0.5 points (stationary +0.0054, drift +0.0056, p < 0.001), and on RouterBench it makes no significant difference. The gains come from discounted Hedge and the staleness bonus. Untried actions start with pessimistic predictions, so members agree on them and disagreement never flags them. Optimistic initialisation (`DisCo+Opt`) fixes this. A committee of identical members does not.
* **Not better than LinUCB on stationary routing.** DisCo+S loses slightly in the stationary scenario (−0.0021 reward) and only ties when a new model launches.
* **The routing gain depends on the prompt representation.** With TF-IDF features instead of MiniLM embeddings, the price-drop advantage over LinUCB disappears (+0.0018, p = 0.56).
* **Concentrated routing.** DisCo+S sends under 0.5% of queries to 9–10 of the 11 LLMs (9.6 on average), GPT-4 included. It does well on reward but explores the model pool narrowly.
* **Tuning.** Hyperparameters (β, η, discount, c) were set on synthetic data or a priori and not tuned per benchmark. However, DisCo+S itself was added after a first RouterBench check, which the paper states.
* **Cost.** DisCo+S is about 7–8× slower per step than LinUCB on Forest Cover (0.106 vs 0.014 ms). On routing it adds about 0.4 ms per query.
* **Not tested.**

  * Routing is replayed from RouterBench logs, so there is no live API latency, rate limits or real price changes.
  * The drift events are synthetic.
  * The main routing results use a single cost weight (λ = 1) and 5 seeds; other λ values appear only in the cost–quality sweep.
  * NeuralUCB uses a diagonal covariance approximation.

## 8\. References

* R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
* P. Auer, N. Cesa-Bianchi, Y. Freund, R. Schapire. The Nonstochastic Multiarmed Bandit Problem (EXP3). SIAM J. Computing 2002.
* Y. Freund, R. Schapire. A Decision-Theoretic Generalization of On-Line Learning (Hedge). JCSS 1997.
* A. Garivier, E. Moulines. On Upper-Confidence Bound Policies for Switching Bandit Problems. ALT 2011.
* L. Li, W. Chu, J. Langford, R. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation (LinUCB). WWW 2010.
* S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013.
* S. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction (Banditron). ICML 2008.
* D. Zhou, L. Li, Q. Gu. Neural Contextual Bandits with UCB-based Exploration (NeuralUCB). ICML 2020.
* H. S. Seung, M. Opper, H. Sompolinsky. Query by Committee. COLT 1992.
* B. Lakshminarayanan, A. Pritzel, C. Blundell. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS 2017.
* I. Osband, C. Blundell, A. Pritzel, B. Van Roy. Deep Exploration via Bootstrapped DQN. NeurIPS 2016.
* Q. J. Hu et al. RouterBench: A Benchmark for Multi-LLM Routing System. 2024.
* N. Reimers, I. Gurevych. Sentence-BERT. EMNLP 2019 (all-MiniLM-L6-v2 embeddings).
* J. Blackard, D. Dean. Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types. 1999 (dataset).
* Full bibliography: see `paper.pdf`.

