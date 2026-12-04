# Results: val_partial

Mean ± 95% CI over seeds. Regret is measured against the 93% offline reference.

| Algorithm | seeds | Acc. last 100k (%) | Paper (%) | Final cum. regret | Runtime (s) |
|---|---|---|---|---|---|
| NB2 | 5 | 75.0 ± 2.7 |  | 521,109 ± 73,780 | 263 |
| NB2-D-reinitOut | 5 | 79.2 ± 1.0 |  | 417,625 ± 21,868 | 263 |
| NB2-D-reinitOut+replay2 | 5 | 79.7 ± 1.0 |  | 412,081 ± 24,551 | 260 |
| NB2-D-reinitOut+replay4 | 5 | 79.8 ± 1.1 |  | 403,361 ± 27,099 | 142 |
| NB2-DD-reinitOut+replay4 | 5 | 79.0 ± 2.5 |  | 403,893 ± 24,922 | 91 |
| NB2-O-reinitOut+replay4 | 5 | 80.0 ± 0.6 |  | 392,446 ± 8,632 | 144 |

## Recovery after drift (window 10,000, tol 0.02, post-drift loss horizon 100,000)

Paper: model-selection algorithms (NB2/NB3) need 75,000-350,000 iterations to stabilize; Banditron re-converges near instantly; LinUCB/CTS can't deal with non-stationarity.

Mean/median/min-max are over drifts where the algorithm recovered before the next drift; the censored median counts a non-recovery as the full 500k gap, and is the fairer summary.

| Algorithm | recovered | censored median | mean ± CI (recovered only) | median (recovered) | min-max (recovered) | post-drift loss (first 100k) |
|---|---|---|---|---|---|---|
| NB2 | 80% | 64,664 | 91,680 ± 54,163 | 51,712 | 10,000-309,347 | 9,906 |
| NB2-D-reinitOut | 95% | 58,997 | 59,516 ± 16,387 | 56,163 | 11,228-130,350 | 3,605 |
| NB2-D-reinitOut+replay2 | 95% | 58,381 | 51,112 ± 15,157 | 56,163 | 10,000-123,304 | 2,894 |
| NB2-D-reinitOut+replay4 | 95% | 43,324 | 46,117 ± 11,606 | 37,252 | 12,166-92,267 | 2,934 |
| NB2-DD-reinitOut+replay4 | 95% | 34,171 | 39,536 ± 10,320 | 32,127 | 12,166-92,267 | 2,464 |
| NB2-O-reinitOut+replay4 | 100% | 51,602 | 63,559 ± 27,832 | 51,602 | 10,000-262,213 | 2,713 |

### Per drift

| Algorithm | drift at | pre-drift acc (%) | first-10k acc (%) | recovery steps | not recovered |
|---|---|---|---|---|---|
| NB2 | 500,000 | 76.9 ± 0.4 | 63.6 ± 10.1 | 115,506 ± 130,940 | 0 |
| NB2 | 1,000,000 | 77.3 ± 1.3 | 54.9 ± 18.6 | 33,008 ± 49,967 | 2 |
| NB2 | 1,500,000 | 75.6 ± 4.0 | 54.6 ± 19.9 | 35,338 ± 61,847 | 2 |
| NB2 | 2,000,000 | 74.6 ± 1.9 | 54.7 ± 15.3 | 136,861 ± 170,644 | 0 |
| NB2-D-reinitOut | 500,000 | 76.9 ± 0.4 | 66.0 ± 8.5 | 66,563 ± 26,656 | 0 |
| NB2-D-reinitOut | 1,000,000 | 77.8 ± 1.0 | 68.9 ± 5.3 | 50,155 ± 49,258 | 0 |
| NB2-D-reinitOut | 1,500,000 | 78.8 ± 0.5 | 67.7 ± 7.6 | 76,091 ± 37,181 | 1 |
| NB2-D-reinitOut | 2,000,000 | 77.3 ± 2.6 | 66.0 ± 4.9 | 48,571 ± 57,726 | 0 |
| NB2-D-reinitOut+replay2 | 500,000 | 76.9 ± 0.4 | 67.4 ± 8.5 | 60,033 ± 18,616 | 0 |
| NB2-D-reinitOut+replay2 | 1,000,000 | 78.0 ± 1.0 | 71.0 ± 3.6 | 47,203 ± 44,584 | 0 |
| NB2-D-reinitOut+replay2 | 1,500,000 | 78.2 ± 1.4 | 70.9 ± 5.1 | 64,779 ± 73,692 | 1 |
| NB2-D-reinitOut+replay2 | 2,000,000 | 77.8 ± 3.0 | 70.4 ± 2.6 | 35,168 ± 32,952 | 0 |
| NB2-D-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 67.5 ± 8.6 | 50,314 ± 17,320 | 0 |
| NB2-D-reinitOut+replay4 | 1,000,000 | 78.1 ± 1.1 | 71.1 ± 3.9 | 41,183 ± 34,181 | 0 |
| NB2-D-reinitOut+replay4 | 1,500,000 | 79.1 ± 0.6 | 71.5 ± 3.7 | 59,141 ± 33,246 | 1 |
| NB2-D-reinitOut+replay4 | 2,000,000 | 78.1 ± 2.9 | 70.8 ± 3.5 | 36,435 ± 39,069 | 0 |
| NB2-DD-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 70.2 ± 2.3 | 41,167 ± 14,429 | 0 |
| NB2-DD-reinitOut+replay4 | 1,000,000 | 78.2 ± 1.0 | 71.1 ± 3.9 | 32,185 ± 17,305 | 0 |
| NB2-DD-reinitOut+replay4 | 1,500,000 | 78.9 ± 1.8 | 71.3 ± 4.4 | 52,135 ± 39,429 | 1 |
| NB2-DD-reinitOut+replay4 | 2,000,000 | 78.1 ± 2.6 | 70.8 ± 3.3 | 35,177 ± 39,656 | 0 |
| NB2-O-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 70.2 ± 1.9 | 36,490 ± 21,910 | 0 |
| NB2-O-reinitOut+replay4 | 1,000,000 | 78.9 ± 0.8 | 71.4 ± 2.7 | 67,394 ± 79,410 | 0 |
| NB2-O-reinitOut+replay4 | 1,500,000 | 79.0 ± 1.7 | 71.3 ± 2.9 | 94,874 ± 120,286 | 0 |
| NB2-O-reinitOut+replay4 | 2,000,000 | 79.1 ± 1.3 | 70.8 ± 3.3 | 55,480 ± 34,454 | 0 |

## Drift detector

| Algorithm | alarms per run | false alarms (total) | missed drifts (total) | mean delay (steps) |
|---|---|---|---|---|
| NB2-D-reinitOut | 2.8 | 0 | 6 | 56 |
| NB2-D-reinitOut+replay2 | 2.8 | 0 | 6 | 61 |
| NB2-D-reinitOut+replay4 | 2.8 | 0 | 6 | 60 |
| NB2-DD-reinitOut+replay4 | 3.2 | 0 | 4 | 99 |
