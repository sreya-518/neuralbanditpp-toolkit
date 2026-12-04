# Main result: abrupt drift stream, test seeds 0-19 (mean ± std over 20 seeds)

## NB1 vs NB1 + re-learning

| Metric | NB1 | NB1 + re-learning | Change | Paired p |
|---|---|---|---|---|
| Final cumulative regret | 882,173 ± 114,173 | 478,926 ± 4,292 | -46% | <0.001 |
| Cost of drift (regret above the no-drift run) | 453,107 ± 114,541 | 49,861 ± 5,284 | -89% | <0.001 |
| Recovery time after a drift (steps, median) | 220,155 ± 112,832 | 71,104 ± 17,222 | -68% | <0.001 |
| Reward lost in the 100k steps after a drift | 18,522 ± 4,886 | 3,679 ± 443 | -80% | <0.001 |
| Final accuracy (last 100k steps, %) | 64.1 ± 9.2 | 75.9 ± 0.6 | +11.8 pts | <0.001 |
| No-drift final accuracy (%) | 78.5 ± 0.2 | 78.5 ± 0.2 | +0.0 pts | nan |

## NB2 vs NB2 + re-learning

| Metric | NB2 | NB2 + re-learning | Change | Paired p |
|---|---|---|---|---|
| Final cumulative regret | 554,635 ± 30,461 | 419,857 ± 4,815 | -24% | <0.001 |
| Cost of drift (regret above the no-drift run) | 196,275 ± 28,063 | 61,497 ± 4,992 | -69% | <0.001 |
| Recovery time after a drift (steps, median) | 241,700 ± 64,273 | 75,615 ± 14,476 | -69% | <0.001 |
| Reward lost in the 100k steps after a drift | 18,518 ± 4,950 | 4,068 ± 336 | -78% | <0.001 |
| Final accuracy (last 100k steps, %) | 71.7 ± 1.1 | 78.6 ± 0.4 | +6.9 pts | <0.001 |
| No-drift final accuracy (%) | 81.4 ± 0.3 | 81.4 ± 0.3 | -0.0 pts | 0.330 |

## NB3 vs NB3 + re-learning

| Metric | NB3 | NB3 + re-learning | Change | Paired p |
|---|---|---|---|---|
| Final cumulative regret | 774,476 ± 42,367 | 622,899 ± 6,574 | -20% | <0.001 |
| Cost of drift (regret above the no-drift run) | 197,578 ± 43,940 | 46,000 ± 14,516 | -77% | <0.001 |
| Recovery time after a drift (steps, median) | 231,101 ± 55,353 | 41,237 ± 9,559 | -82% | <0.001 |
| Reward lost in the 100k steps after a drift | 24,290 ± 5,226 | 3,545 ± 869 | -85% | <0.001 |
| Final accuracy (last 100k steps, %) | 68.2 ± 1.5 | 69.9 ± 1.1 | +1.6 pts | <0.001 |
| No-drift final accuracy (%) | 73.2 ± 1.0 | 73.1 ± 1.0 | -0.1 pts | 0.330 |
