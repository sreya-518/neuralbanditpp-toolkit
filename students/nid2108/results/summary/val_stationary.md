# Results: val_stationary

Mean ± 95% CI over seeds. Regret is measured against the 93% offline reference.

| Algorithm | seeds | Acc. last 100k (%) | Paper (%) | Final cum. regret | Runtime (s) |
|---|---|---|---|---|---|
| NB2 | 5 | 81.5 ± 0.4 | 76 | 356,385 ± 3,655 | 101 |
| NB2-D-reinitOut | 5 | 81.5 ± 0.4 |  | 356,385 ± 3,655 | 101 |
| NB2-D-reinitOut+reset | 5 | 81.5 ± 0.4 |  | 356,385 ± 3,655 | 101 |
| NB2-D-resetEXP3 | 5 | 81.5 ± 0.4 |  | 356,385 ± 3,655 | 88 |
| NB2-D-soft0.5 | 5 | 81.5 ± 0.4 |  | 356,385 ± 3,655 | 102 |
| NB2-D-soft0.5+reset | 5 | 81.5 ± 0.4 |  | 356,385 ± 3,655 | 102 |
| NB2-DD-reinitOut+replay4 | 5 | 81.5 ± 0.4 |  | 356,385 ± 3,655 | 72 |

## Drift detector

| Algorithm | alarms per run | false alarms (total) | missed drifts (total) | mean delay (steps) |
|---|---|---|---|---|
| NB2-D-reinitOut | 0.0 | 0 | 0 | n/a |
| NB2-D-reinitOut+reset | 0.0 | 0 | 0 | n/a |
| NB2-D-resetEXP3 | 0.0 | 0 | 0 | n/a |
| NB2-D-soft0.5 | 0.0 | 0 | 0 | n/a |
| NB2-D-soft0.5+reset | 0.0 | 0 | 0 | n/a |
| NB2-DD-reinitOut+replay4 | 0.0 | 0 | 0 | n/a |
