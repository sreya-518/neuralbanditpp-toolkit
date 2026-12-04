# Results: val_recurring

Mean ± 95% CI over seeds. Regret is measured against the 93% offline reference.

| Algorithm | seeds | Acc. last 100k (%) | Paper (%) | Final cum. regret | Runtime (s) |
|---|---|---|---|---|---|
| NB2 | 5 | 79.2 ± 0.7 |  | 437,370 ± 10,624 | 111 |
| NB2-D-reinitOut | 5 | 80.0 ± 0.4 |  | 399,824 ± 4,736 | 111 |
| NB2-D-reinitOut+replay2 | 5 | 80.6 ± 0.3 |  | 388,962 ± 5,484 | 127 |
| NB2-D-reinitOut+replay4 | 5 | 80.4 ± 0.6 |  | 388,173 ± 8,455 | 136 |
| NB2-DD-reinitOut+replay4 | 5 | 80.4 ± 0.6 |  | 388,173 ± 8,455 | 97 |
| NB2-O-reinitOut+replay4 | 5 | 80.7 ± 0.2 |  | 384,641 ± 3,529 | 135 |

## Recovery after drift (window 10,000, tol 0.02, post-drift loss horizon 100,000)

Paper: model-selection algorithms (NB2/NB3) need 75,000-350,000 iterations to stabilize; Banditron re-converges near instantly; LinUCB/CTS can't deal with non-stationarity.

Mean/median/min-max are over drifts where the algorithm recovered before the next drift; the censored median counts a non-recovery as the full 500k gap, and is the fairer summary.

| Algorithm | recovered | censored median | mean ± CI (recovered only) | median (recovered) | min-max (recovered) | post-drift loss (first 100k) |
|---|---|---|---|---|---|---|
| NB2 | 100% | 63,041 | 122,065 ± 45,200 | 63,041 | 31,432-342,582 | 6,295 |
| NB2-D-reinitOut | 100% | 33,858 | 54,286 ± 21,520 | 33,858 | 12,525-186,503 | 2,872 |
| NB2-D-reinitOut+replay2 | 100% | 32,802 | 37,305 ± 10,416 | 32,802 | 10,847-89,914 | 2,215 |
| NB2-D-reinitOut+replay4 | 100% | 34,304 | 33,992 ± 6,371 | 34,304 | 12,830-59,351 | 2,232 |
| NB2-DD-reinitOut+replay4 | 100% | 34,304 | 33,992 ± 6,371 | 34,304 | 12,830-59,351 | 2,232 |
| NB2-O-reinitOut+replay4 | 100% | 34,250 | 35,774 ± 7,867 | 34,250 | 12,021-64,947 | 2,174 |

### Per drift

| Algorithm | drift at | pre-drift acc (%) | first-10k acc (%) | recovery steps | not recovered |
|---|---|---|---|---|---|
| NB2 | 500,000 | 76.9 ± 0.4 | 40.8 ± 10.9 | 231,094 ± 97,953 | 0 |
| NB2 | 1,000,000 | 76.5 ± 0.7 | 61.8 ± 2.2 | 46,631 ± 13,748 | 0 |
| NB2 | 1,500,000 | 78.5 ± 0.2 | 58.8 ± 3.6 | 166,146 ± 95,941 | 0 |
| NB2 | 2,000,000 | 77.6 ± 0.4 | 61.6 ± 0.7 | 44,388 ± 8,323 | 0 |
| NB2-D-reinitOut | 500,000 | 76.9 ± 0.4 | 60.8 ± 1.5 | 121,871 ± 45,246 | 0 |
| NB2-D-reinitOut | 1,000,000 | 77.6 ± 0.9 | 71.7 ± 0.8 | 22,428 ± 8,863 | 0 |
| NB2-D-reinitOut | 1,500,000 | 79.4 ± 0.5 | 70.9 ± 1.1 | 51,029 ± 23,322 | 0 |
| NB2-D-reinitOut | 2,000,000 | 79.3 ± 0.3 | 72.3 ± 0.7 | 21,815 ± 1,851 | 0 |
| NB2-D-reinitOut+replay2 | 500,000 | 76.9 ± 0.4 | 66.2 ± 0.6 | 68,992 ± 17,376 | 0 |
| NB2-D-reinitOut+replay2 | 1,000,000 | 77.9 ± 0.8 | 72.3 ± 0.8 | 22,782 ± 14,001 | 0 |
| NB2-D-reinitOut+replay2 | 1,500,000 | 79.5 ± 0.6 | 71.9 ± 0.5 | 37,536 ± 9,527 | 0 |
| NB2-D-reinitOut+replay2 | 2,000,000 | 79.5 ± 1.0 | 74.3 ± 0.8 | 19,910 ± 10,674 | 0 |
| NB2-D-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 66.7 ± 1.0 | 50,953 ± 8,519 | 0 |
| NB2-D-reinitOut+replay4 | 1,000,000 | 78.2 ± 0.9 | 72.6 ± 0.7 | 30,024 ± 12,002 | 0 |
| NB2-D-reinitOut+replay4 | 1,500,000 | 79.4 ± 0.6 | 72.3 ± 0.3 | 32,679 ± 12,133 | 0 |
| NB2-D-reinitOut+replay4 | 2,000,000 | 79.6 ± 0.9 | 74.2 ± 0.9 | 22,311 ± 11,936 | 0 |
| NB2-DD-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 66.7 ± 1.0 | 50,953 ± 8,519 | 0 |
| NB2-DD-reinitOut+replay4 | 1,000,000 | 78.2 ± 0.9 | 72.6 ± 0.7 | 30,024 ± 12,002 | 0 |
| NB2-DD-reinitOut+replay4 | 1,500,000 | 79.4 ± 0.6 | 72.3 ± 0.3 | 32,679 ± 12,133 | 0 |
| NB2-DD-reinitOut+replay4 | 2,000,000 | 79.6 ± 0.9 | 74.2 ± 0.9 | 22,311 ± 11,936 | 0 |
| NB2-O-reinitOut+replay4 | 500,000 | 76.9 ± 0.4 | 67.1 ± 1.0 | 52,427 ± 12,388 | 0 |
| NB2-O-reinitOut+replay4 | 1,000,000 | 78.1 ± 1.1 | 72.9 ± 0.6 | 28,326 ± 22,721 | 0 |
| NB2-O-reinitOut+replay4 | 1,500,000 | 79.6 ± 0.5 | 72.6 ± 0.5 | 41,287 ± 16,203 | 0 |
| NB2-O-reinitOut+replay4 | 2,000,000 | 80.0 ± 0.2 | 74.4 ± 0.8 | 21,057 ± 4,419 | 0 |

## Drift detector

| Algorithm | alarms per run | false alarms (total) | missed drifts (total) | mean delay (steps) |
|---|---|---|---|---|
| NB2-D-reinitOut | 4.0 | 0 | 0 | 19 |
| NB2-D-reinitOut+replay2 | 4.0 | 0 | 0 | 19 |
| NB2-D-reinitOut+replay4 | 4.0 | 0 | 0 | 19 |
| NB2-DD-reinitOut+replay4 | 4.0 | 0 | 0 | 19 |
