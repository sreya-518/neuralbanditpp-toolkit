# Scorecard: val_partial (no-drift reference: val_stationary)

NB2 without drift on the same seeds: final accuracy 81.5%, regret 356,385. Changes are relative to the original NB2 on the drifting stream.

| Variant | Post-drift loss (first 100k) | Cost of drift (regret above no-drift) | Accuracy gap closed | Recovery (censored median) | Final accuracy | False alarms |
|---|---|---|---|---|---|---|
| NB2 | 9,906 | 164,725 | – | 64,664 | 75.0% | – |
| NB2-D-reinitOut | 3,605 (-64%) | 61,240 (-63%) | 65% | 58,997 | 79.2% | 0 |
| NB2-D-reinitOut+replay2 | 2,894 (-71%) | 55,696 (-66%) | 72% | 58,381 | 79.7% | 0 |
| NB2-D-reinitOut+replay4 | 2,934 (-70%) | 46,976 (-71%) | 73% | 43,324 | 79.8% | 0 |
| NB2-DD-reinitOut+replay4 | 2,464 (-75%) | 47,508 (-71%) | 61% | 34,171 | 79.0% | 0 |
| NB2-O-reinitOut+replay4 | 2,713 (-73%) | 36,062 (-78%) | 76% | 51,602 | 80.0% | – |
