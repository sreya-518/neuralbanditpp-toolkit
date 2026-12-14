# Routing study summary

Arms (cheap → expensive): mistralai/mistral-7b-chat, gpt-3.5-turbo-1106, gpt-4-1106-preview. Expected 20 seeds per row. Same prompt order for every method within a seed: yes.

Mean ± 95% CI over seeds. Normalized cost = cost / the most expensive arm's mean cost. % of budget = 100 · mean normalized cost / B. Scalarized regret vs Oracle at T uses λ_eval = 1 (EXTENSION X19). λ at cap % = mean over seeds of the % of steps with λ ≥ λ_max − 1e-9 (budget-controlled methods only; EXTENSION X18). Gain over a cost-matched mix = accuracy minus the straight line between `always_mid` and `always_exp` at the method's own mean normalized cost (per seed; budget-controlled methods only).
Caveat (EXTENSION X19): scalarized regret with λ_eval = 1 weighs cost at full value, so it rewards spending less (`always_mid` has the lowest regret); rank methods by accuracy at a matched % of budget instead. % of budget for budget-free rows and for the Oracle is a cost reference only.

## Stream `iid`, budget q = 0.25 (B = 0.2605)

| Method | Accuracy % | Mean normalized cost | % of budget | Scalarized regret at T (λ_eval = 1) | λ at cap % | Gain over a cost-matched mix (pts) | Seeds |
|---|---|---|---|---|---|---|---|
| random | 60.74 ± 0.11 | 0.3634 ± 0.0016 | 139.5 ± 0.6 | 17410.0 ± 46.2 |  |  | 20/20 |
| nb2 | 84.44 ± 0.07 | 0.9791 ± 0.0030 | 375.9 ± 1.2 | 31066.3 ± 90.2 |  |  | 20/20 |
| nb3 | 83.67 ± 0.12 | 0.9238 ± 0.0094 | 354.7 ± 3.6 | 29349.1 ± 317.8 |  |  | 20/20 |
| always_cheap | 30.18 ± 0.00 | 0.0139 ± 0.0000 | 5.4 ± 0.0 | 15828.0 ± 0.0 |  |  | 20/20 |
| always_mid | 67.15 ± 0.00 | 0.0744 ± 0.0000 | 28.6 ± 0.0 | 4678.3 ± 0.0 |  |  | 20/20 |
| always_exp | 85.00 ± 0.00 | 1.0000 ± 0.0000 | 383.9 ± 0.0 | 31617.1 ± 0.0 |  |  | 20/20 |
| ca_nb2_fixed_0.25 | 73.79 ± 0.22 | 0.2602 ± 0.0065 | 99.9 ± 2.5 | 8986.1 ± 183.7 |  |  | 20/20 |
| ca_nb2_fixed_0.5 | 67.13 ± 0.08 | 0.0843 ± 0.0016 | 32.4 ± 0.6 | 5042.6 ± 42.1 |  |  | 20/20 |
| ca_nb2_fixed_1.0 | 66.52 ± 0.08 | 0.0750 ± 0.0002 | 28.8 ± 0.1 | 4923.7 ± 23.9 |  |  | 20/20 |
| ca_nb2 | 72.26 ± 0.29 | 0.2620 ± 0.0049 | 100.6 ± 1.9 | 9603.4 ± 182.4 | 0.0 | +1.48 ± 0.28 | 20/20 |
| ca_nb3 | 71.02 ± 0.42 | 0.2605 ± 0.0048 | 100.0 ± 1.8 | 9992.5 ± 203.7 | 0.0 | +0.28 ± 0.41 | 20/20 |
| ca_linucb | 71.99 ± 0.22 | 0.2639 ± 0.0031 | 101.3 ± 1.2 | 9768.4 ± 138.1 | 0.0 | +1.18 ± 0.23 | 20/20 |
| ca_lints | 71.94 ± 0.09 | 0.2625 ± 0.0046 | 100.8 ± 1.8 | 9734.6 ± 173.9 | 0.0 | +1.16 ± 0.13 | 20/20 |
| Oracle | 91.74 ± 0.00 | 0.1906 ± 0.0000 | 73.2 ± 0.0 | 0.0 ± 0.0 |  |  | 20/20 |

## Stream `iid`, budget q = 0.50 (B = 0.5070)

| Method | Accuracy % | Mean normalized cost | % of budget | Scalarized regret at T (λ_eval = 1) | λ at cap % | Gain over a cost-matched mix (pts) | Seeds |
|---|---|---|---|---|---|---|---|
| random | 60.74 ± 0.11 | 0.3634 ± 0.0016 | 71.7 ± 0.3 | 17410.0 ± 46.2 |  |  | 20/20 |
| nb2 | 84.44 ± 0.07 | 0.9791 ± 0.0030 | 193.1 ± 0.6 | 31066.3 ± 90.2 |  |  | 20/20 |
| nb3 | 83.67 ± 0.12 | 0.9238 ± 0.0094 | 182.2 ± 1.9 | 29349.1 ± 317.8 |  |  | 20/20 |
| always_cheap | 30.18 ± 0.00 | 0.0139 ± 0.0000 | 2.8 ± 0.0 | 15828.0 ± 0.0 |  |  | 20/20 |
| always_mid | 67.15 ± 0.00 | 0.0744 ± 0.0000 | 14.7 ± 0.0 | 4678.3 ± 0.0 |  |  | 20/20 |
| always_exp | 85.00 ± 0.00 | 1.0000 ± 0.0000 | 197.2 ± 0.0 | 31617.1 ± 0.0 |  |  | 20/20 |
| ca_nb2_fixed_0.25 | 73.79 ± 0.22 | 0.2602 ± 0.0065 | 51.3 ± 1.3 | 8986.1 ± 183.7 |  |  | 20/20 |
| ca_nb2_fixed_0.5 | 67.13 ± 0.08 | 0.0843 ± 0.0016 | 16.6 ± 0.3 | 5042.6 ± 42.1 |  |  | 20/20 |
| ca_nb2_fixed_1.0 | 66.52 ± 0.08 | 0.0750 ± 0.0002 | 14.8 ± 0.0 | 4923.7 ± 23.9 |  |  | 20/20 |
| ca_nb2 | 77.16 ± 0.17 | 0.5043 ± 0.0049 | 99.5 ± 1.0 | 16570.3 ± 176.0 | 0.0 | +1.71 ± 0.18 | 20/20 |
| ca_nb3 | 76.05 ± 0.21 | 0.5078 ± 0.0054 | 100.2 ± 1.1 | 17094.8 ± 153.5 | 0.0 | +0.54 ± 0.16 | 20/20 |
| ca_linucb | 78.23 ± 0.20 | 0.5077 ± 0.0038 | 100.1 ± 0.7 | 16306.8 ± 139.2 | 0.0 | +2.72 ± 0.19 | 20/20 |
| ca_lints | 78.05 ± 0.22 | 0.5064 ± 0.0037 | 99.9 ± 0.7 | 16325.5 ± 149.3 | 0.0 | +2.57 ± 0.22 | 20/20 |
| Oracle | 91.74 ± 0.00 | 0.1906 ± 0.0000 | 37.6 ± 0.0 | 0.0 ± 0.0 |  |  | 20/20 |

## Stream `iid`, budget q = 0.75 (B = 0.7535)

| Method | Accuracy % | Mean normalized cost | % of budget | Scalarized regret at T (λ_eval = 1) | λ at cap % | Gain over a cost-matched mix (pts) | Seeds |
|---|---|---|---|---|---|---|---|
| random | 60.74 ± 0.11 | 0.3634 ± 0.0016 | 48.2 ± 0.2 | 17410.0 ± 46.2 |  |  | 20/20 |
| nb2 | 84.44 ± 0.07 | 0.9791 ± 0.0030 | 129.9 ± 0.4 | 31066.3 ± 90.2 |  |  | 20/20 |
| nb3 | 83.67 ± 0.12 | 0.9238 ± 0.0094 | 122.6 ± 1.3 | 29349.1 ± 317.8 |  |  | 20/20 |
| always_cheap | 30.18 ± 0.00 | 0.0139 ± 0.0000 | 1.9 ± 0.0 | 15828.0 ± 0.0 |  |  | 20/20 |
| always_mid | 67.15 ± 0.00 | 0.0744 ± 0.0000 | 9.9 ± 0.0 | 4678.3 ± 0.0 |  |  | 20/20 |
| always_exp | 85.00 ± 0.00 | 1.0000 ± 0.0000 | 132.7 ± 0.0 | 31617.1 ± 0.0 |  |  | 20/20 |
| ca_nb2_fixed_0.25 | 73.79 ± 0.22 | 0.2602 ± 0.0065 | 34.5 ± 0.9 | 8986.1 ± 183.7 |  |  | 20/20 |
| ca_nb2_fixed_0.5 | 67.13 ± 0.08 | 0.0843 ± 0.0016 | 11.2 ± 0.2 | 5042.6 ± 42.1 |  |  | 20/20 |
| ca_nb2_fixed_1.0 | 66.52 ± 0.08 | 0.0750 ± 0.0002 | 9.9 ± 0.0 | 4923.7 ± 23.9 |  |  | 20/20 |
| ca_nb2 | 80.97 ± 0.17 | 0.7504 ± 0.0029 | 99.6 ± 0.4 | 24073.1 ± 134.1 | 0.0 | +0.78 ± 0.19 | 20/20 |
| ca_nb3 | 81.15 ± 0.16 | 0.7520 ± 0.0026 | 99.8 ± 0.3 | 24061.7 ± 92.1 | 0.0 | +0.94 ± 0.15 | 20/20 |
| ca_linucb | 81.87 ± 0.13 | 0.7518 ± 0.0025 | 99.8 ± 0.3 | 23797.3 ± 83.2 | 0.0 | +1.65 ± 0.12 | 20/20 |
| ca_lints | 81.80 ± 0.14 | 0.7533 ± 0.0027 | 100.0 ± 0.4 | 23877.7 ± 85.5 | 0.0 | +1.55 ± 0.12 | 20/20 |
| Oracle | 91.74 ± 0.00 | 0.1906 ± 0.0000 | 25.3 ± 0.0 | 0.0 ± 0.0 |  |  | 20/20 |

Missing or stale runs: 0

## Provenance

| Commit | Runs |
|---|---|
| 1d4c2f1 | 420 |

Runs: 420; dirty runs: 0; numpy: 2.4.6; numba: 0.68.1; current HEAD: 45b0bda.

WARNING: run commit(s) 1d4c2f1 differ from the current HEAD 45b0bda
