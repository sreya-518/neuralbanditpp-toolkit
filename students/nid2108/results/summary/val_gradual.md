# Results: val_gradual

Mean ± 95% CI over seeds. Regret is measured against the 93% offline reference.

| Algorithm | seeds | Acc. last 100k (%) | Paper (%) | Final cum. regret | Runtime (s) |
|---|---|---|---|---|---|
| NB2 | 5 | 72.6 ± 0.9 |  | 557,673 ± 9,197 | 92 |
| NB2-D-reinitOut | 5 | 72.6 ± 0.9 |  | 557,673 ± 9,197 | 92 |
| NB2-D-reinitOut+replay2 | 5 | 72.6 ± 0.9 |  | 557,673 ± 9,197 | 103 |
| NB2-D-reinitOut+replay4 | 5 | 72.6 ± 0.9 |  | 557,673 ± 9,197 | 148 |
| NB2-DD-reinitOut+replay4 | 5 | 76.5 ± 0.7 |  | 538,318 ± 11,635 | 100 |
| NB2-O-reinitOut+replay4 | 5 | 76.4 ± 0.6 |  | 549,916 ± 5,498 | 190 |

## Recovery after drift (window 10,000, tol 0.02, post-drift loss horizon 100,000)

Paper: model-selection algorithms (NB2/NB3) need 75,000-350,000 iterations to stabilize; Banditron re-converges near instantly; LinUCB/CTS can't deal with non-stationarity.

Mean/median/min-max are over drifts where the algorithm recovered before the next drift; the censored median counts a non-recovery as the full 500k gap, and is the fairer summary.

| Algorithm | recovered | censored median | mean ± CI (recovered only) | median (recovered) | min-max (recovered) | post-drift loss (first 100k) |
|---|---|---|---|---|---|---|
| NB2 | 80% | 250,278 | 247,733 ± 43,131 | 222,561 | 179,478-486,853 | 21,753 |
| NB2-D-reinitOut | 80% | 250,278 | 247,733 ± 43,131 | 222,561 | 179,478-486,853 | 21,753 |
| NB2-D-reinitOut+replay2 | 80% | 250,278 | 247,733 ± 43,131 | 222,561 | 179,478-486,853 | 21,753 |
| NB2-D-reinitOut+replay4 | 80% | 250,278 | 247,733 ± 43,131 | 222,561 | 179,478-486,853 | 21,753 |
| NB2-DD-reinitOut+replay4 | 100% | 221,253 | 233,473 ± 32,383 | 221,253 | 119,649-382,870 | 22,164 |
| NB2-O-reinitOut+replay4 | 100% | 230,567 | 242,854 ± 22,949 | 230,567 | 160,239-384,182 | 22,100 |

### Per drift

| Algorithm | drift at | pre-drift acc (%) | first-10k acc (%) | recovery steps | not recovered |
|---|---|---|---|---|---|
| NB2 | 500,000 | 76.9 ± 0.4 | 73.3 ± 0.9 | 241,190 ± 33,247 | 0 |
| NB2 | 1,000,000 | 76.5 ± 0.8 | 73.3 ± 0.4 | 238,517 ± 106,544 | 0 |
| NB2 | 1,500,000 | 76.6 ± 0.8 | 73.0 ± 0.4 | 215,669 ± 33,992 | 0 |
| NB2 | 2,000,000 | 76.4 ± 0.7 | 73.5 ± 0.8 | 486,853 | 4 |
| NB2-D-reinitOut | 500,000 | 76.9 ± 0.4 | 73.3 ± 0.9 | 241,190 ± 33,247 | 0 |
| NB2-D-reinitOut | 1,000,000 | 76.5 ± 0.8 | 73.3 ± 0.4 | 238,517 ± 106,544 | 0 |
| NB2-D-reinitOut | 1,500,000 | 76.6 ± 0.8 | 73.0 ± 0.4 | 215,669 ± 33,992 | 0 |
| NB2-D-reinitOut | 2,000,000 | 76.4 ± 0.7 | 73.5 ± 0.8 | 486,853 | 4 |
| NB2-D-reinitOut+replay2 | 500,000 | 76.9 ± 0.4 | 73.3 ± 0.9 | 241,190 ± 33,247 | 0 |
| NB2-D-reinitOut+replay2 | 1,000,000 | 76.5 ± 0.8 | 73.3 ± 0.4 | 238,517 ± 106,544 | 0 |
| NB2-D-reinitOut+replay2 | 1,500,000 | 76.6 ± 0.8 | 73.0 ± 0.4 | 215,669 ± 33,992 | 0 |
| NB2-D-reinitOut+replay2 | 2,000,000 | 76.4 ± 0.7 | 73.5 ± 0.8 | 486,853 | 4 |
| NB2-D-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 73.3 ± 0.9 | 241,190 ± 33,247 | 0 |
| NB2-D-reinitOut+replay4 | 1,000,000 | 76.5 ± 0.8 | 73.3 ± 0.4 | 238,517 ± 106,544 | 0 |
| NB2-D-reinitOut+replay4 | 1,500,000 | 76.6 ± 0.8 | 73.0 ± 0.4 | 215,669 ± 33,992 | 0 |
| NB2-D-reinitOut+replay4 | 2,000,000 | 76.4 ± 0.7 | 73.5 ± 0.8 | 486,853 | 4 |
| NB2-DD-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 73.2 ± 0.8 | 234,136 ± 30,675 | 0 |
| NB2-DD-reinitOut+replay4 | 1,000,000 | 76.5 ± 0.5 | 73.4 ± 0.5 | 166,494 ± 59,908 | 0 |
| NB2-DD-reinitOut+replay4 | 1,500,000 | 77.5 ± 0.5 | 73.4 ± 1.4 | 224,056 ± 58,599 | 0 |
| NB2-DD-reinitOut+replay4 | 2,000,000 | 77.1 ± 0.8 | 73.4 ± 0.8 | 309,207 ± 84,998 | 0 |
| NB2-O-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 70.2 ± 0.8 | 248,782 ± 52,549 | 0 |
| NB2-O-reinitOut+replay4 | 1,000,000 | 76.7 ± 0.3 | 70.6 ± 0.7 | 265,328 ± 32,889 | 0 |
| NB2-O-reinitOut+replay4 | 1,500,000 | 76.3 ± 0.7 | 69.7 ± 0.6 | 222,674 ± 10,185 | 0 |
| NB2-O-reinitOut+replay4 | 2,000,000 | 76.0 ± 0.7 | 69.9 ± 1.1 | 234,631 ± 108,187 | 0 |

## Drift detector

| Algorithm | alarms per run | false alarms (total) | missed drifts (total) | mean delay (steps) |
|---|---|---|---|---|
| NB2-D-reinitOut | 0.0 | 0 | 20 | n/a |
| NB2-D-reinitOut+replay2 | 0.0 | 0 | 20 | n/a |
| NB2-D-reinitOut+replay4 | 0.0 | 0 | 20 | n/a |
| NB2-DD-reinitOut+replay4 | 5.2 | 0 | 1 | 19,395 |
