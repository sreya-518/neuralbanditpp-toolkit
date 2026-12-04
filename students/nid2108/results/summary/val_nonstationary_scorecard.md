# Scorecard: val_nonstationary (no-drift reference: val_stationary)

NB2 without drift on the same seeds: final accuracy 81.5%, regret 356,385. Changes are relative to the original NB2 on the drifting stream.

| Variant | Post-drift loss (first 100k) | Cost of drift (regret above no-drift) | Accuracy gap closed | Recovery (censored median) | Final accuracy | False alarms |
|---|---|---|---|---|---|---|
| NB2 | 16,416 | 181,647 | – | 274,714 | 72.8% | – |
| NB2-D-reinitOut | 6,114 (-63%) | 90,503 (-50%) | 57% | 159,141 | 77.7% | 0 |
| NB2-D-reinitOut+replay2 | 4,573 (-72%) | 69,485 (-62%) | 66% | 89,802 | 78.6% | 0 |
| NB2-D-reinitOut+replay4 | 4,112 (-75%) | 63,920 (-65%) | 63% | 78,732 | 78.3% | 0 |
| NB2-D-reinitOut+reset | 6,885 (-58%) | 91,223 (-50%) | 59% | 151,812 | 77.9% | 0 |
| NB2-D-reinitOut+warm10 | 7,101 (-57%) | 119,997 (-34%) | 46% | 146,824 | 76.8% | 0 |
| NB2-D-reinitOut+warm3 | 6,075 (-63%) | 91,843 (-49%) | 55% | 132,668 | 77.6% | 0 |
| NB2-D-reinitOut+warm3+replay2 | 4,502 (-73%) | 71,383 (-61%) | 63% | 85,550 | 78.3% | 0 |
| NB2-D-resetEXP3 | 10,415 (-37%) | 149,846 (-18%) | 1% | 205,028 | 72.9% | 0 |
| NB2-D-soft0.5 | 8,302 (-49%) | 107,256 (-41%) | 52% | 153,066 | 77.3% | 0 |
| NB2-D-soft0.5+reset | 7,375 (-55%) | 100,535 (-45%) | 56% | 154,983 | 77.7% | 0 |
| NB2-DD-reinitOut+replay4 | 4,112 (-75%) | 63,920 (-65%) | 63% | 78,732 | 78.3% | 0 |
| NB2-O-reinitOut | 6,081 (-63%) | 92,222 (-49%) | 56% | 129,193 | 77.7% | – |
| NB2-O-reinitOut+reset | 6,743 (-59%) | 91,860 (-49%) | 58% | 143,020 | 77.9% | – |
| NB2-O-soft0.5 | 8,194 (-50%) | 108,049 (-41%) | 54% | 147,056 | 77.5% | – |
| NB2-O-soft0.5+reset | 7,450 (-55%) | 100,422 (-45%) | 55% | 161,644 | 77.6% | – |
