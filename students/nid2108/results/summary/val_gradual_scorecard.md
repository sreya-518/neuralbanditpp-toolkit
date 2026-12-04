# Scorecard: val_gradual (no-drift reference: val_stationary)

NB2 without drift on the same seeds: final accuracy 81.5%, regret 356,385. Changes are relative to the original NB2 on the drifting stream.

| Variant | Post-drift loss (first 100k) | Cost of drift (regret above no-drift) | Accuracy gap closed | Recovery (censored median) | Final accuracy | False alarms |
|---|---|---|---|---|---|---|
| NB2 | 21,753 | 201,288 | – | 250,278 | 72.6% | – |
| NB2-D-reinitOut | 21,753 (+0%) | 201,288 (+0%) | 0% | 250,278 | 72.6% | 0 |
| NB2-D-reinitOut+replay2 | 21,753 (+0%) | 201,288 (+0%) | 0% | 250,278 | 72.6% | 0 |
| NB2-D-reinitOut+replay4 | 21,753 (+0%) | 201,288 (+0%) | 0% | 250,278 | 72.6% | 0 |
| NB2-DD-reinitOut+replay4 | 22,164 (+2%) | 181,933 (-10%) | 44% | 221,253 | 76.5% | 0 |
| NB2-O-reinitOut+replay4 | 22,100 (+2%) | 193,531 (-4%) | 43% | 230,567 | 76.4% | – |
