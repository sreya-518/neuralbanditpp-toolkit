# Matthew Wolf (mcw2209): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [`NeuralBanditPP_mcw2209.pdf`](NeuralBanditPP_mcw2209.pdf)

## 1. Summary
I reproduced NeuralBandit (NB1, NB2, NB3) and three linear baselines, then trained the same networks with
modern techniques (AdamW, a learning-rate schedule, LayerNorm, dropout, GELU), each of which can be switched
on or off. All of them together make the networks *worse* on stationary data. Under concept drift, the
decaying learning-rate schedule is the main problem: without it, the modern NB2 committee beats the original
(75.3% vs 70.9% accuracy, lower regret on 10/10 seeds) and recovers faster after each change.

## 2. What I changed vs. NeuralBandit
- **Training of the networks** (the bandit algorithms themselves are unchanged). New options, all set in
  the config file under `params.net`:
  - `optimizer`: `sgd` (original), `adam`, `adamw`, plus `weight_decay`
  - `lr_schedule`: `none` (original), `inverse_sqrt`, `cosine`
  - `norm`: `none` (original) or `layernorm`
  - `dropout`: dropout rate on the hidden layer
  - `activation`: `sigmoid` (original), `relu`, `gelu`
  - `importance_weighting`: `true` (original 1/P), `false`, `clipped`
- **Files:** `bandits/nbpp.py` (the NeuralBandit++ network bank: forward pass, hand-written backprop,
  optimizers, schedules), `configs/nb1pp.yaml`, `nb2pp.yaml`, `nb3pp.yaml` (full ++ settings). The originals
  are in `bandits/nb1.py`, `nb2.py`, `nb3.py`, `mlp_bank.py` and `exp3.py`; baselines in `linucb.py`,
  `lints.py`, `banditron.py`.
- **Importance weighting is off in my main baseline.** The original paper scales each update by 1/P, which
  makes an exploration step ~1,400x larger than normal and breaks SGD training (NB2 drops from 81.4% to
  ~62–64%). The paper and `docs/assumptions.md` explain this and every other implementation choice.

## 3. Why I expected it to help
- **H1:** Adam/AdamW [Kingma & Ba 2015; Loshchilov & Hutter 2019] and learning-rate schedules usually make
  networks train faster and more reliably than plain SGD.
- **H2:** Networks trained on changing data slowly lose their ability to learn ("loss of plasticity"
  [Lyle et al. 2023; Dohare et al. 2024]). LayerNorm and weight decay are reported to reduce this, so they
  should help the networks recover after the labels change.
- **H3:** NeuralBandit uses a 15-network committee because SGD is sensitive to the network size and learning
  rate. With a more robust optimizer, one well-chosen network might be enough.

## 4. Setup and how to run my code
- Python 3.11; dependencies (pinned) in `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces the main result: NB2 vs NB2++ without the schedule, under drift, seed 0):
  ```bash
  bash reproduce_main.sh
  ```
  It downloads and encodes the data (~3 s after download), runs both models for 2.5M steps, and prints
  their accuracy and regret next to the committed results in `results/`.
- Everything (all experiments, 10 seeds each, then every figure and table in the paper):
  ```bash
  python data/prepare_covertype.py
  bash scripts/run_all.sh                 # ~46 CPU-hours; WORKERS=8 by default; resumable
  python analysis/make_figures.py         # results/ -> figures/ and tables/
  ```
  One run: `python run.py --config configs/nb2pp.yaml --seed 0`. Tests: `pytest -q`.
- Random seeds used: 0–9 for every configuration (0–2 for a few ablations, as noted in the paper).
  A run is fully determined by its config and seed.
- Approximate run time: `reproduce_main.sh` ~15 min on 2 cores. One 2.5M-step run: NB1 ~1 min,
  NB2/NB3 ~4 min, NB2++/NB3++ ~14 min (single thread).

`results/<experiment>/<run>/<seed>.json` holds each run's resolved config, seed, data offset, code version
and final metrics. The large per-step files are not committed; rerun to regenerate them.

## 5. Data
UCI **Covertype** (581,012 examples, 7 forest cover types), downloaded by `data/prepare_covertype.py`.
- **Context:** 94 binary features. Each of the 10 numeric columns is split into 5 equal-frequency bins and
  one-hot encoded (50 features), plus the 44 existing binary columns (wilderness area, soil type).
- **Actions:** the 7 cover types.
- **Reward:** 1 if the chosen action is the true cover type, else 0.
- The data is shuffled once and streamed one example at a time for 2.5M steps, looping as needed; each run
  starts at a seeded random offset. **Drift setting:** every 500k steps the labels rotate (1→2, …, 7→1),
  giving 4 sudden changes per run.

## 6. Results
Final accuracy = fraction of correct choices over the last 100k steps. Regret = 0.93·t − total reward
(as in the original paper), in thousands. Mean ± std over 10 seeds.

| Method | Accuracy, stationary (%) | Accuracy, drift (%) | Regret, drift (k) |
|---|---|---|---|
| NB2 (original, baseline) | **81.4 ± 0.4** | 70.9 ± 1.1 | 554 ± 14 |
| NB2++ (all techniques) | 77.5 ± 0.2 | 66.3 ± 1.4 | 678 ± 5 |
| NB2++ without LR schedule | 78.5 ± 0.3 | **75.3 ± 0.7** | **513 ± 8** |
| Best single NB1++ network | 79.7 ± 0.4 | 68.8 ± 1.7 | 628 ± 20 |

Reproduction check (stationary accuracy, ours vs. original paper): NB2 81.4 vs 76, NB3 72.9 vs 73,
LinUCB 72.1 vs 72, linear Thompson sampling 72.1 vs 73, Banditron 59.1 vs 57.

![Rolling accuracy under drift](figures/fig3_drift_rolling_accuracy.png)

Accuracy over the last 10k steps in the drift setting (labels change at the dashed lines). With all
techniques on (solid), the networks recover more slowly after every change, because the schedule keeps
shrinking the step size; without the schedule (dotted), they recover quickly and end above the originals
(dashed).

Verdicts: **H1 not supported** (all ++ models are less accurate on stationary data). **H2 partly
supported** (modern training helps under drift once the schedule is removed; LayerNorm has no measurable
effect, and the weight-decay evidence is weak). **H3 holds against the ++ committees** (one NB1++ network
beats NB2++ with 15x less compute) **but not against the original NB2**. All tables and figures are in
`figures/`, `tables/` and the paper.

## 7. Limitations
- One data set, and the drift (label rotation) is artificial.
- The ++ settings were chosen in advance and not tuned; a tuned version might do better on stationary data.
- The "no schedule" experiment was added after seeing the ablation results, so it should be confirmed on
  other data.
- The one-technique-at-a-time ablation was run on NB1 only, not on the committees, and some of its effects
  (weight decay, dropout) vary a lot between seeds.
- The best single network was chosen on the same data it is evaluated on, which slightly favours it.
- Exploration is the original simple ε-greedy rule; I did not combine the modern training with better
  exploration methods.

## 8. References
- E. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- J. A. Blackard, D. J. Dean. Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. Computers and Electronics in Agriculture, 1999. (Covertype data set)
- L. Li, W. Chu, J. Langford, R. E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010. (LinUCB)
- S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013.
- S. M. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction. ICML 2008. (Banditron)
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. E. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Computing, 2002. (EXP3)
- D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. ICLR 2015.
- I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019. (AdamW)
- J. L. Ba, J. R. Kiros, G. E. Hinton. Layer Normalization. arXiv:1607.06450, 2016.
- N. Srivastava et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR, 2014.
- D. Hendrycks, K. Gimpel. Gaussian Error Linear Units (GELUs). arXiv:1606.08415, 2016.
- A. Vaswani et al. Attention Is All You Need. NeurIPS 2017. (inverse square-root learning-rate schedule)
- C. Lyle et al. Understanding Plasticity in Neural Networks. ICML 2023.
- S. Dohare et al. Loss of Plasticity in Deep Continual Learning. Nature, 2024.
