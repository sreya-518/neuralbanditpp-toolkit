# Lukas Heeringa (ljh2189): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
My extension, epinet-TS, uses Epistemic Neural Networks (ENNs) to approximate Thompson Sampling. ENNs estimate uncertainty by producing joint distributions. Sampling from this joint distribution gives a natural balance of exploration and exploitation for the non-stationary neural bandit problem. 

## 2. What I changed vs. NeuralBandit
The difference between epinet-TS and NeuralBandit is the core architecture--the epinet-TS algorithm as housed in `epinet_ts.py` samples not with a constant factor like NeuralBandit, but from a joint distribution. An epistemic neural network `f(x, z)` outputs one logit per arm. Each round samples one epistemic index `z ~ N(0, I)`, shared across arms, and plays the greedy arm under that sample.

## 3. Why I expected it to help
I expected using ENNs to help originally because I found Thompson sampling as a technique that had [been used in the multi-armed bandit problem before](https://web.stanford.edu/~bvr/pubs/TS_Tutorial.pdf). I then found that [neural Thompson sampling was achieved through ENNs](https://arxiv.org/pdf/2010.00827), but it had not been tested on non-stationary environments. Because of the malleable generated distribution and replay buffer, I hoped that epinet would be able to run as effectively on non-stationary environments as it could in stationary ones. 

## 4. Setup and how to run my code
- Python version and dependencies: see `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces your main result):
  ```bash
    python epinet_ts.py --steps 2250000 --runs 5 --drift-every 500000
  ```
- Random seed(s) used: `0` across LinUCB, NeuralBandit, and epinet-TS for both stationary and non-stationary environments
- Approximate run time: 3.5 hours

## 5. Data
The cover type dataset was used to compare directly with NeuralBandit. Each of the 7 cover-type classes is an arm; the 94 binary features are the context. Reward is 1 if the played arm is the true class and 0 otherwise, and only the played arm's reward is revealed.

## 6. Results
| Method | Metric | Mean ± std over seeds |
|---|---|---|
| LinUCB | cumulated regret | 1,365,269 ± 62,933 |
| NeuralBandit | cumulated regret | 871,189 ± 15,886|
| Epinet-TS | cumulated regret | 603,977 ± 17,762 |

![Cumulated Regret](plots/non_stationary_cum_regret.png)

In non-stationary experiments with 2.25 million time steps, all three algorithms experience “bumps” of increased cumulated regret after the labels rotate every 500,000 steps. LinUCB starts with a lower cumulated regret than NeuralBandit before the first label rotation, but increases past it not long after the 500,000 step mark. Epinet maintains the lowest cumulated regret from the beginning to the end of the experiment.

## 7. Limitations

I was unable to recreate NeuralBandit2 and NeuralBandit3 correctly, as each would seemingly default to one arm with accuracies below 40%. This lead to cumulated regret much higher than LinUCB and NeuralBandit1. Without NeuralBandit2 and NeuralBandit3 for proper comparison, I can't truly say how well epinet-TS does as an alternative. 

With additional time and compute resources I also would have liked to have performed additional ablation studies and fine-tuning on epinet-TS. A good starting comparison could have been a standard greedy MLP network as was programmed but went unused. 

## 8. References

1. R. Allesiardo, R. Féraud, and D. Bouneffouf. 2014. A Neural Networks Committee for the Contextual Bandit Problem. In *Neural Information Processing (ICONIP 2014)*, LNCS 8834, 374–381. Springer. https://doi.org/10.1007/978-3-319-12637-1_47
2. I. Osband, Z. Wen, S. M. Asghari, V. Dwaracherla, M. Ibrahimi, X. Lu, and B. Van Roy. 2023. Approximate Thompson Sampling via Epistemic Neural Networks. In *Proceedings of the 39th Conference on Uncertainty in Artificial Intelligence*, PMLR 216, 1586–1595. https://proceedings.mlr.press/v216/osband23a.html
3. Daniel J. Russo, Benjamin Van Roy, Abbas Kazerouni, Ian Osband, and Zheng Wen. 2018. A Tutorial on Thompson Sampling. Foundations and Trends in Machine Learning 11, 1 (July 2018), 1–96. https://doi.org/10.1561/2200000070