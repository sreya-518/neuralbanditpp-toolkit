# Scorecard: val_recurring (no-drift reference: val_stationary)

NB2 without drift on the same seeds: final accuracy 81.5%, regret 356,385. Changes are relative to the original NB2 on the drifting stream.

| Variant | Post-drift loss (first 100k) | Cost of drift (regret above no-drift) | Accuracy gap closed | Recovery (censored median) | Final accuracy | False alarms |
|---|---|---|---|---|---|---|
| NB2 | 6,295 | 80,985 | – | 63,041 | 79.2% | – |
| NB2-D-reinitOut | 2,872 (-54%) | 43,440 (-46%) | 35% | 33,858 | 80.0% | 0 |
| NB2-D-reinitOut+replay2 | 2,215 (-65%) | 32,578 (-60%) | 58% | 32,802 | 80.6% | 0 |
| NB2-D-reinitOut+replay4 | 2,232 (-65%) | 31,788 (-61%) | 51% | 34,304 | 80.4% | 0 |
| NB2-DD-reinitOut+replay4 | 2,232 (-65%) | 31,788 (-61%) | 51% | 34,304 | 80.4% | 0 |
| NB2-O-reinitOut+replay4 | 2,174 (-65%) | 28,257 (-65%) | 64% | 34,250 | 80.7% | – |
