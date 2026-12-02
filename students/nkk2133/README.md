# Nikolaj Kim (nkk2133): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)
**Paper:** `paper.pdf`

## 1. Summary
I reproduced NeuralBandit and found that its slow recovery after a data drift comes from the networks saturating. My extension changes how each network in the committee is trained: cross-entropy instead of squared error, Leaky ReLU instead of sigmoid hidden units, and Adam instead of SGD. This cuts NeuralBandit2's recovery time after a drift from 166k to 80k steps without losing accuracy.

## 2. What I changed vs. NeuralBandit
- **Update rule / training:** loss (squared error -> cross-entropy), hidden activation (sigmoid -> Leaky ReLU), optimizer (SGD -> Adam, updating only the weights that get a gradient). Adam uses a learning-rate grid of {0.001, 0.01, 0.1}.
- **Model selection:** I also tested a Discounted EXP3. It did not help, so it is not in the final method.
- **Reproduction changes:** the paper's 1/P importance weight is turned off (as written it does not learn).
- **Files:**
  - `ncb/nb1.py`: one network per arm, with the `loss`, `act` and `opt` options and Adam
  - `ncb/exp3.py`: EXP3 and Discounted EXP3 (`beta`)
  - `ncb/nb2.py`, `ncb/nb3.py`: the two committees
  - `ncb/baselines.py`: LinUCB, CTS, Banditron
  - `ncb/run.py`: runs one experiment
  - `scripts/analyze.py`: makes the results table and figures

## 3. Why I expected it to help
After a drift, a confident network can become confidently wrong. With a sigmoid output and squared error, the gradient at the output is (y - r) y (1 - y). When y is close to 1, the y (1 - y) part is close to 0, so the network barely learns. With cross-entropy the gradient is just y - r, which doesn't vanish (Golik et al. 2013). Leaky ReLU keeps the hidden layer from saturating too (Maas et al. 2013), and Adam adapts the step size per weight (Kingma & Ba 2015). Saturated sigmoids slowing down training is a known problem (Glorot & Bengio 2010).

## 4. Setup and how to run my code
- Python version and dependencies: Python 3, see `requirements.txt`
- Install:
  ```bash
  cd students/nkk2133
  pip install -r requirements.txt
  ```
- Run (one command that reproduces your main result):
  ```bash
  python -m scripts.analyze
  ```
  This uses the saved runs in `results/raw/` and prints the results table for every method and writes the figures to `results/`. It does not need the dataset.

  To rerun an experiment from scratch (needs the dataset, see Section 5):
  ```bash
  python -m ncb.run --algo nb2 --T 1000000 --seed 0 --no_iw                                      # original NB2
  python -m ncb.run --algo nb2 --T 1000000 --seed 0 --no_iw --opt adam --loss ce --act leaky     # NB2++
  ```
  The scripts in `scripts/` rerun everything in the paper.
- Random seed(s) used: 0, 1, 2 for all reported results. Seed 99 was used only to tune the baselines.
- Approximate run time: `scripts.analyze` takes a few seconds. One 1M-step NB2 run takes about 3 minutes (about 6 with Adam) on a laptop. All experiments together take a few hours.



## 5. Data
Forest Cover Type from UCI. Download `covtype.data.gz` from https://archive.ics.uci.edu/dataset/31/covertype into `data/` and run `python ncb/data.py`.

- **Contexts:** the 10 continuous variables are each split into 5 equal-frequency bins, plus the 4 wilderness and 40 soil one-hot columns, which gives 94 binary features.
- **Actions:** the 7 cover types.
- **Rewards:** 1 if the chosen action is the true cover type, 0 otherwise.
- **Drift:** the data is shuffled and replayed in a loop. At step 500k the labels are shifted in a circle as in the original paper. Each run is 1M steps.


## 6. Results
Mean ± std over 3 seeds. Recovery is the number of steps after the drift until the 10k-step rolling accuracy is back to 95% of the pre-drift accuracy. Post-drift follows the paper's 93% reference.

| Method | Stationary accuracy | Recovery (steps) | Post-drift regret |
|---|---|---|---|
| LinUCB | 0.720 ± 0.002 | never | 314.9k ± 8.1k |
| CTS | 0.720 ± 0.002 | never | 313.0k ± 11.0k |
| Banditron | 0.577 ± 0.015 | 33k ± 13k | 180.2k ± 2.7k |
| NeuralBandit2 (baseline) | 0.768 ± 0.001 | 166k ± 57k | 116.6k ± 19.2k |
| NeuralBandit3 (baseline) | 0.764 ± 0.002 | 117k ± 31k | 102.2k ± 4.2k |
| My Neural Bandit++ (NB2) | 0.772 ± 0.002 | 80k ± 26k | 91.6k ± 1.4k |
| My Neural Bandit++ (NB3) | 0.765 ± 0.001 | 83k ± 29k | 93.7k ± 2.4k |

The reproduced stationary accuracies match the paper (NB2 76%, LinUCB 72%, CTS 73%, Banditron 57%).

Plot: [`results/fig_drift.pdf`](results/fig_drift.pdf) shows accuracy around the drift. The original NB2 drops to about 0.34 and stays near 0.5 for tens of thousands of steps, while NB2++ only drops to about 0.56 and is back ab

## 7. Limitations
- Only 3 seeds tested. Recovery times vary a lot between seeds, so small differences between the best variants are not significant. NB2++ was still faster than the original on every seed.
- I did not compare against newer neural bandits like NeuralUCB or Neural Thompson Sampling.
- The Discounted EXP3 results are from one seed.
- Some details of the original paper had to be guessed (listed in Table 1 of the paper). In particular I turned off the importance weight.

## 8. References
- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014.
- P. Auer, N. Cesa-Bianchi, Y. Freund, R. Schapire. The Nonstochastic Multiarmed Bandit Problem. SIAM J. Computing, 2002.
- L. Li, W. Chu, J. Langford, R. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010.
- S. Agrawal, N. Goyal. Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML 2013.
- S. Kakade, S. Shalev-Shwartz, A. Tewari. Efficient Bandit Algorithms for Online Multiclass Prediction. ICML 2008.
- P. Golik, P. Doetsch, H. Ney. Cross-Entropy vs. Squared Error Training. Interspeech 2013.
- X. Glorot, Y. Bengio. Understanding the Difficulty of Training Deep Feedforward Neural Networks. AISTATS 2010.
- A. Maas, A. Hannun, A. Ng. Rectifier Nonlinearities Improve Neural Network Acoustic Models. ICML Workshop 2013.
- D. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. ICLR 2015.
- J. Blackard, D. Dean. Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types. Computers and Electronics in Agriculture, 1999.

