# Kaila Recio (asr2268): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)  
**Paper:** [`paper.pdf`](paper.pdf), *Extending a Neural Contextual Bandits Committee with an Application to FX Volatility Forecasting*

## 1. Summary
I reproduce the NeuralBandit committee (NB2 and NB3) on Forest Cover Type and propose **Committee-EXP4 (CEXP4)**. CEXP4 replaces importance-weighted updates with plain SGD, replaces the EXP3 selector with EXP4 and adds a fixed share to the member weights. On Forest Cover it raises stationary accuracy from 69% to 81% and has the lowest regret under drift of any method tested. I then apply the committee to selecting FX volatility forecasters every hour, a setting with real drift. Because the loss of every forecaster is observed there, I also propose **Neural Hedge**, a full-information committee of gating networks that learns context-dependent weights over the forecasters.

## 2. What I changed vs. NeuralBandit
**CEXP4** keeps the committee of 15 MLP members (hidden sizes {1, 5, 25, 50, 100} × learning rates {0.01, 0.1, 1}) and changes three things:
- **SGD updates:** each network takes a plain SGD step instead of an importance-weighted one.
- **EXP4 selector:** every member is credited each round by how much it backed the played arm.
- **Fixed share:** a share α of the weight is spread over all members, so none falls below α/M.

**Neural Hedge** keeps the committee, but each member is a gating network that maps the context to weights over the forecasters. A Hedge layer with fixed share combines the members.

| File | Contents |
|---|---|
| `neuralbandit/src/kernels.py` | Forest Cover policies: `run_committee` (CEXP4 and ablations), `run_neural_bandit2`, `run_neural_bandit3` |
| `neuralbandit/fx_policies.py` | FX bandit policies: `CommitteePolicy` (CEXP4), NB2, NB3 and baselines |
| `neuralbandit/fx_gating.py` | FX full information: Hedge, Regime-Hedge and Neural Hedge |

## 3. Why I expected it to help
The original committee has three gaps, and each change targets one:
1. **Large update steps.** Dividing the gradient by the probability of the played arm multiplies it by up to K/γ = 1400. With a learning rate of 1, this saturates the sigmoid networks. Plain SGD keeps every step at most the member's learning rate.
2. **Credit only to the acting member.** EXP3 rewards only the member that acted, even though every member's recommendation is known. EXP4 (Auer et al., 2002) scores every member each round, so the selector learns faster.
3. **Weight collapse under drift.** Exponential weights concentrate on the best member so far, so the selector is slow to switch after drift. Fixed share (Herbster & Warmuth, 1998) keeps every member in play, so one that relearns quickly can take over.

For FX, no single volatility forecaster is best in every hour. HAR, GARCH and recurrent networks each forecast well, but their relative accuracy shifts with market regimes. Choosing among them online is therefore a contextual bandit with real drift: each hour is a round, the forecasters are the arms, and the context describes current market conditions. Unlike a standard bandit, the loss of every forecaster is known once the hour's realized variance is observed. Hedge (Freund & Schapire, 1997) is built for this full-information setting but gives every forecaster the same weight regardless of market conditions. Neural Hedge learns how those weights should depend on the context.

## 4. Setup and how to run my code
### Requirements
```bash
conda create -n env_nb python=3.12 -y
conda activate env_nb
pip install -r requirements.txt
```

### Forest Cover Type
Settings live in `neuralbandit/config.yaml`. The dataset is downloaded on the first run.
```bash
cd neuralbandit
python run.py
```
Results are saved to `neuralbandit/results/` and figures to `neuralbandit/figures/`. A full run takes about 2 hours on an 8-core laptop.

### FX Application
Forecaster settings live in `forecasting/src/config/vol_config.yaml`. The first run downloads the Dukascopy data and trains the forecasters (about 1 hour).
```bash
cd neuralbandit
python fx_application.py
```
Tables are saved to `neuralbandit/results/fx/tables/`.

Seeds: 10 reporting seeds per algorithm (5 for ablation variants). Hyperparameters were tuned on separate seeds 100–101.

## 5. Data
**Forest Cover Type** (UCI, 581,012 rows). The 10 continuous variables each become 5 equal-frequency binary indicators, and the 4 wilderness areas and 40 soil types are one-hot encoded, for 94 binary inputs. Each of the 7 cover types is an arm, with reward 1 for the correct class. The shuffled data are played in a loop for 2.5M rounds. In the drift setting, labels rotate 1→2→…→7→1 every 500k rounds. Regret is measured against an offline classifier with 93% accuracy.

**FX volatility** (Dukascopy 5-minute bid/ask quotes, Nov 2016 to Oct 2026; EUR/USD, GBP/USD, AUD/USD, USD/JPY). Each hour is a round. The arms are 6 forecasters of next-hour realized variance: HAR, GARCH(1,1), RNN, LSTM, GRU and their equal-weight average (dl_mean). Forecasters are refit walk-forward, giving about 37,000 out-of-sample hours per pair. The context has 17 inputs: trailing variance, return shock, spread, trend, time of day, session and each forecaster's lagged 24h QLIKE. Under bandit feedback the reward is the chosen forecaster's QLIKE gain over HAR, clipped to [−0.5, 0.5].

## 6. Results
**Forest Cover Type**, mean (sd) over 10 seeds. Accuracy is over the last 100k rounds; regret is in thousands.

| Method | Stationary acc. (%) | Stationary regret (k) | Drift acc. (%) | Acc. 100k after drift (%) | Drift regret (k) |
|---|---|---|---|---|---|
| LinUCB | 72 (0.2) | 527 | 48 (8.2) | 14 | 1360 |
| NeuralUCB (tuned) | **83 (0.4)** | **327** | **72 (0.5)** | 51 | 776 |
| NeuralBandit NB2 (baseline) | 69 (1.0) | 646 | 63 (2.2) | 51 | 796 |
| NeuralBandit NB3 (baseline) | 63 (1.7) | 832 | 52 (4.4) | 36 | 1108 |
| **CEXP4 (mine)** | 81 (0.2) | 369 | **72 (0.8)** | **61** | **538** |

Ablation: removing the importance weights alone takes NB2 from 69% to 81% stationary accuracy. Adding fixed share on top of EXP4 raises post-drift accuracy by 9 points.

![Cumulative regret](figures/regret_main.png)
![Rolling accuracy under drift](figures/rolling_accuracy_drift_main.png)

CEXP4 has the lowest cumulative regret under drift and recovers the most accuracy after each label rotation. NeuralUCB/NeuralTS win on stationary data but become unstable after drift.

**FX, bandit feedback.** QLIKE relative to HAR (below 1 beats HAR), mean over 10 seeds.

| Policy | USDJPY | EURUSD | GBPUSD | AUDUSD |
|---|---|---|---|---|
| NB2 (baseline) | 0.901 | 0.935 | 0.903 | 0.931 |
| NB3 (baseline) | 0.906 | 0.952 | 0.910 | 0.945 |
| **CEXP4 (mine)** | 0.898 | 0.929 | 0.897 | 0.923 |
| Best linear bandit (LinUCB / CTS) | 0.895 | 0.919 | 0.892 | 0.912 |

**FX, full information.** QLIKE relative to HAR.

| Method | USDJPY | EURUSD | GBPUSD | AUDUSD |
|---|---|---|---|---|
| dl_mean (best single forecaster) | 0.881 | 0.910 | 0.880 | 0.909 |
| Hedge | 0.882 | 0.911 | 0.880 | 0.908 |
| **Neural Hedge (mine)** | **0.879** | **0.903** | **0.877** | **0.897** |

All values are significantly lower than HAR (one-sided Diebold–Mariano, Newey–West, p < 0.05).

On FX, CEXP4 beats NB2 and NB3 on all four pairs and cuts NB2's regret by 15–33%. It still trails the linear bandits on this short (~37k hour) stream, and no bandit beats simply averaging the deep learning forecasters. Using every forecaster's loss closes that gap: Neural Hedge has the lowest QLIKE on all four pairs, below every bandit and a context-free Hedge.

## 7. Limitations
- **Unknown drift points:** FX has real drift, but its drift points are unknown, so recovery after a change can't be measured.
- **Short FX series:** about 37,000 hours per pair against 2.5M Forest Cover rounds, which likely explains why CEXP4 trails the linear bandits.
- **Chosen, not tuned:** η and α were set on a few tuning seeds, Neural Hedge uses the standard Hedge learning rate, and the forecasters are untuned. Exploration within the committee is also simple.
- **Modest gains:** the FX gains are a fraction of a percent of HAR's QLIKE, and their economic significance is untested.

## 8. References
- Allesiardo, Féraud & Bouneffouf (2014). A Neural Networks Committee for the Contextual Bandit Problem. *(base paper)*
- Auer et al. (2002). The Nonstochastic Multiarmed Bandit Problem. *(EXP3, EXP4)*
- Herbster & Warmuth (1998). Tracking the Best Expert. *(fixed share)*
- Freund & Schapire (1997). A Decision-Theoretic Generalization of On-Line Learning. *(Hedge)*
- Corsi (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *(HAR)*
- Patton (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. *(QLIKE)*
