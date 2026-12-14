# Routing ablations and shift stream

Arms (cheap → expensive): mistralai/mistral-7b-chat, gpt-3.5-turbo-1106, gpt-4-1106-preview. Expected 20 seeds per row. Mean ± 95% CI over seeds; Δ columns are paired by seed (same prompt order within a seed, EXTENSION X9). Default = `ca_nb2` (budget controller, tuned η); the default, the committee and the fixed-λ (controller off) rows are read from the main study, not rerun. % of budget = 100 · mean normalized cost / B.
Caveat (EXTENSION X19): scalarized regret with λ_eval = 1 weighs cost at full value, so it rewards spending less (`always_mid` has the lowest regret); rank methods by accuracy at a matched % of budget instead. % of budget for budget-free rows and for the Oracle is a cost reference only.

## Ablations (iid, q = 0.5) (B = 0.5070)

Same prompt order within a seed (ablation and main-study runs used here): yes.

| Variant | Accuracy % ± CI | Δ accuracy vs default (pts) | % of budget | Δ spend (pts) | Seeds |
|---|---|---|---|---|---|
| default (`ca_nb2`) | 77.16 ± 0.17 | +0.00 ± 0.00 | 99.5 ± 1.0 | +0.0 ± 0.0 | 20/20 |
| controller off (`ca_nb2_fixed_0.25`) | 73.79 ± 0.22 | -3.37 ± 0.26 | 51.3 ± 1.3 | -48.1 ± 1.6 | 20/20 |
| controller off (`ca_nb2_fixed_0.5`) | 67.13 ± 0.08 | -10.02 ± 0.18 | 16.6 ± 0.3 | -82.8 ± 1.1 | 20/20 |
| controller off (`ca_nb2_fixed_1.0`) | 66.52 ± 0.08 | -10.63 ± 0.19 | 14.8 ± 0.0 | -84.7 ± 1.0 | 20/20 |
| controller off, fair (`controller_off_fair`) | 73.17 ± 0.22 | -3.99 ± 0.29 | 49.0 ± 1.3 | -50.4 ± 1.9 | 20/20 |
| eta_small | 77.32 ± 0.28 | +0.16 ± 0.27 | 99.6 ± 2.7 | +0.1 ± 2.4 | 20/20 |
| eta_large | 77.19 ± 0.14 | +0.03 ± 0.19 | 100.0 ± 0.3 | +0.5 ± 0.9 | 20/20 |
| single_nb1 | 76.51 ± 0.31 | -0.65 ± 0.37 | 98.9 ± 1.5 | -0.6 ± 1.8 | 20/20 |
| committee_nb3 (`ca_nb3`) | 76.05 ± 0.21 | -1.10 ± 0.26 | 100.2 ± 1.1 | +0.7 ± 1.4 | 20/20 |
| cat_only | 77.15 ± 0.25 | -0.00 ± 0.28 | 99.8 ± 0.9 | +0.3 ± 1.3 | 20/20 |
| gamma_0.05 | 76.39 ± 0.20 | -0.76 ± 0.22 | 99.5 ± 0.9 | +0.0 ± 1.3 | 20/20 |
| exp3_correctness | 77.34 ± 0.22 | +0.18 ± 0.26 | 99.0 ± 0.7 | -0.5 ± 1.1 | 20/20 |

## Controller on/off (closest spend) (iid)

Each fixed-λ run (no controller) next to the budget-controlled `ca_nb2` run whose spend is closest. Fixed-λ runs spend whatever λ implies, so both spends are shown; Δ accuracy = controlled − fixed. `controller_off_fair` is fixed λ = 0.25 with λ_max = 2, so EXP3 learns at the same speed as under the controller (EXTENSION X18).
Only rows with a spend gap within ±5% are equal-spend comparisons; rows outside are cost references, not on/off effects.

| Fixed-λ run | Accuracy % | Mean normalized cost | Matched controlled run | Accuracy % | Mean normalized cost | Δ accuracy (pts) | Spend gap (% of fixed spend) |
|---|---|---|---|---|---|---|---|
| ca_nb2_fixed_0.25 | 73.79 ± 0.22 | 0.2602 ± 0.0065 | `ca_nb2`, q = 0.25 (B = 0.2605) | 72.26 ± 0.29 | 0.2620 ± 0.0049 | -1.53 ± 0.32 | +0.7 |
| ca_nb2_fixed_0.5 | 67.13 ± 0.08 | 0.0843 ± 0.0016 | `ca_nb2`, q = 0.25 (B = 0.2605) | 72.26 ± 0.29 | 0.2620 ± 0.0049 | +5.12 ± 0.32 | +210.8 |
| ca_nb2_fixed_1.0 | 66.52 ± 0.08 | 0.0750 ± 0.0002 | `ca_nb2`, q = 0.25 (B = 0.2605) | 72.26 ± 0.29 | 0.2620 ± 0.0049 | +5.73 ± 0.31 | +249.6 |
| controller_off_fair | 73.17 ± 0.22 | 0.2485 ± 0.0067 | `ca_nb2`, q = 0.25 (B = 0.2605) | 72.26 ± 0.29 | 0.2620 ± 0.0049 | -0.91 ± 0.40 | +5.4 |

## Shift stream: tables per budget

Stream `shift`: the first half is 80% topic group A, the second half the remaining prompts (EXTENSION X10). B is the budget of the shift stream (EXTENSION X12). Same prompt order within a seed: yes.

## Stream `shift`, budget q = 0.25 (B = 0.2605)

| Method | Accuracy % | Mean normalized cost | % of budget | Scalarized regret at T (λ_eval = 1) | λ at cap % | Gain over a cost-matched mix (pts) | Seeds |
|---|---|---|---|---|---|---|---|
| random | 60.80 ± 0.11 | 0.3632 ± 0.0019 | 139.5 ± 0.7 | 17381.1 ± 58.0 |  |  | 20/20 |
| nb2 | 84.46 ± 0.08 | 0.9817 ± 0.0034 | 376.9 ± 1.3 | 31152.9 ± 97.9 |  |  | 20/20 |
| nb3 | 83.73 ± 0.09 | 0.9402 ± 0.0084 | 361.0 ± 3.2 | 29920.3 ± 288.3 |  |  | 20/20 |
| always_cheap | 30.18 ± 0.00 | 0.0139 ± 0.0000 | 5.4 ± 0.0 | 15828.0 ± 0.0 |  |  | 20/20 |
| always_mid | 67.15 ± 0.00 | 0.0744 ± 0.0000 | 28.6 ± 0.0 | 4678.3 ± 0.0 |  |  | 20/20 |
| always_exp | 85.00 ± 0.00 | 1.0000 ± 0.0000 | 383.9 ± 0.0 | 31617.1 ± 0.0 |  |  | 20/20 |
| ca_nb2_fixed_0.25 | 73.63 ± 0.25 | 0.2518 ± 0.0103 | 96.7 ± 4.0 | 8738.7 ± 296.0 |  |  | 20/20 |
| ca_nb2_fixed_0.5 | 67.10 ± 0.13 | 0.0826 ± 0.0023 | 31.7 ± 0.9 | 4992.1 ± 41.8 |  |  | 20/20 |
| ca_nb2_fixed_1.0 | 66.54 ± 0.09 | 0.0750 ± 0.0002 | 28.8 ± 0.1 | 4919.7 ± 27.6 |  |  | 20/20 |
| ca_nb2 | 72.26 ± 0.35 | 0.2565 ± 0.0041 | 98.5 ± 1.6 | 9402.1 ± 127.7 | 0.0 | +1.60 ± 0.32 | 20/20 |
| ca_nb3 | 70.76 ± 0.35 | 0.2604 ± 0.0062 | 100.0 ± 2.4 | 10084.1 ± 250.1 | 0.0 | +0.02 ± 0.37 | 20/20 |
| ca_linucb | 73.23 ± 0.32 | 0.2585 ± 0.0028 | 99.3 ± 1.1 | 9125.3 ± 86.3 | 0.0 | +2.53 ± 0.28 | 20/20 |
| ca_lints | 73.31 ± 0.33 | 0.2564 ± 0.0028 | 98.5 ± 1.1 | 9022.2 ± 87.9 | 0.0 | +2.64 ± 0.29 | 20/20 |
| Oracle | 91.74 ± 0.00 | 0.1906 ± 0.0000 | 73.2 ± 0.0 | 0.0 ± 0.0 |  |  | 20/20 |

## Stream `shift`, budget q = 0.50 (B = 0.5070)

| Method | Accuracy % | Mean normalized cost | % of budget | Scalarized regret at T (λ_eval = 1) | λ at cap % | Gain over a cost-matched mix (pts) | Seeds |
|---|---|---|---|---|---|---|---|
| random | 60.80 ± 0.11 | 0.3632 ± 0.0019 | 71.6 ± 0.4 | 17381.1 ± 58.0 |  |  | 20/20 |
| nb2 | 84.46 ± 0.08 | 0.9817 ± 0.0034 | 193.6 ± 0.7 | 31152.9 ± 97.9 |  |  | 20/20 |
| nb3 | 83.73 ± 0.09 | 0.9402 ± 0.0084 | 185.4 ± 1.7 | 29920.3 ± 288.3 |  |  | 20/20 |
| always_cheap | 30.18 ± 0.00 | 0.0139 ± 0.0000 | 2.8 ± 0.0 | 15828.0 ± 0.0 |  |  | 20/20 |
| always_mid | 67.15 ± 0.00 | 0.0744 ± 0.0000 | 14.7 ± 0.0 | 4678.3 ± 0.0 |  |  | 20/20 |
| always_exp | 85.00 ± 0.00 | 1.0000 ± 0.0000 | 197.2 ± 0.0 | 31617.1 ± 0.0 |  |  | 20/20 |
| ca_nb2_fixed_0.25 | 73.63 ± 0.25 | 0.2518 ± 0.0103 | 49.7 ± 2.0 | 8738.7 ± 296.0 |  |  | 20/20 |
| ca_nb2_fixed_0.5 | 67.10 ± 0.13 | 0.0826 ± 0.0023 | 16.3 ± 0.4 | 4992.1 ± 41.8 |  |  | 20/20 |
| ca_nb2_fixed_1.0 | 66.54 ± 0.09 | 0.0750 ± 0.0002 | 14.8 ± 0.0 | 4919.7 ± 27.6 |  |  | 20/20 |
| ca_nb2 | 77.44 ± 0.34 | 0.5043 ± 0.0054 | 99.5 ± 1.1 | 16469.0 ± 133.1 | 0.0 | +2.00 ± 0.27 | 20/20 |
| ca_nb3 | 76.87 ± 0.32 | 0.5072 ± 0.0049 | 100.1 ± 1.0 | 16782.0 ± 141.5 | 0.0 | +1.37 ± 0.27 | 20/20 |
| ca_linucb | 78.54 ± 0.37 | 0.5017 ± 0.0037 | 99.0 ± 0.7 | 15976.7 ± 172.2 | 0.0 | +3.15 ± 0.36 | 20/20 |
| ca_lints | 78.38 ± 0.39 | 0.5024 ± 0.0039 | 99.1 ± 0.8 | 16064.3 ± 216.1 | 0.0 | +2.97 ± 0.41 | 20/20 |
| Oracle | 91.74 ± 0.00 | 0.1906 ± 0.0000 | 37.6 ± 0.0 | 0.0 ± 0.0 |  |  | 20/20 |

## Stream `shift`, budget q = 0.75 (B = 0.7535)

| Method | Accuracy % | Mean normalized cost | % of budget | Scalarized regret at T (λ_eval = 1) | λ at cap % | Gain over a cost-matched mix (pts) | Seeds |
|---|---|---|---|---|---|---|---|
| random | 60.80 ± 0.11 | 0.3632 ± 0.0019 | 48.2 ± 0.2 | 17381.1 ± 58.0 |  |  | 20/20 |
| nb2 | 84.46 ± 0.08 | 0.9817 ± 0.0034 | 130.3 ± 0.5 | 31152.9 ± 97.9 |  |  | 20/20 |
| nb3 | 83.73 ± 0.09 | 0.9402 ± 0.0084 | 124.8 ± 1.1 | 29920.3 ± 288.3 |  |  | 20/20 |
| always_cheap | 30.18 ± 0.00 | 0.0139 ± 0.0000 | 1.9 ± 0.0 | 15828.0 ± 0.0 |  |  | 20/20 |
| always_mid | 67.15 ± 0.00 | 0.0744 ± 0.0000 | 9.9 ± 0.0 | 4678.3 ± 0.0 |  |  | 20/20 |
| always_exp | 85.00 ± 0.00 | 1.0000 ± 0.0000 | 132.7 ± 0.0 | 31617.1 ± 0.0 |  |  | 20/20 |
| ca_nb2_fixed_0.25 | 73.63 ± 0.25 | 0.2518 ± 0.0103 | 33.4 ± 1.4 | 8738.7 ± 296.0 |  |  | 20/20 |
| ca_nb2_fixed_0.5 | 67.10 ± 0.13 | 0.0826 ± 0.0023 | 11.0 ± 0.3 | 4992.1 ± 41.8 |  |  | 20/20 |
| ca_nb2_fixed_1.0 | 66.54 ± 0.09 | 0.0750 ± 0.0002 | 10.0 ± 0.0 | 4919.7 ± 27.6 |  |  | 20/20 |
| ca_nb2 | 81.33 ± 0.09 | 0.7550 ± 0.0040 | 100.2 ± 0.5 | 24107.7 ± 158.1 | 0.0 | +1.05 ± 0.14 | 20/20 |
| ca_nb3 | 81.41 ± 0.19 | 0.7579 ± 0.0038 | 100.6 ± 0.5 | 24181.9 ± 160.4 | 0.0 | +1.08 ± 0.21 | 20/20 |
| ca_linucb | 81.88 ± 0.14 | 0.7513 ± 0.0036 | 99.7 ± 0.5 | 23776.0 ± 131.7 | 0.0 | +1.67 ± 0.15 | 20/20 |
| ca_lints | 81.86 ± 0.12 | 0.7563 ± 0.0044 | 100.4 ± 0.6 | 23963.3 ± 138.5 | 0.0 | +1.56 ± 0.10 | 20/20 |
| Oracle | 91.74 ± 0.00 | 0.1906 ± 0.0000 | 25.3 ± 0.0 | 0.0 ± 0.0 |  |  | 20/20 |

## Shift stream: before vs after the midpoint (±10,000 steps)

Accuracy in [mid − 10,000, mid) and [mid, mid + 10,000); change = after − before (signed). Rolling = trailing 1,000-step accuracy inside the after window: lowest value and last value. Budget % = spend as % of B over the two windows and over each half of the stream, [0, mid) and [mid, n). The Oracle row shows how much of the accuracy change is the topic mix itself. The controller is not tuned for the shift.
Caveat (EXTENSION X19): scalarized regret with λ_eval = 1 weighs cost at full value, so it rewards spending less (`always_mid` has the lowest regret); rank methods by accuracy at a matched % of budget instead. % of budget for budget-free rows and for the Oracle is a cost reference only.

### Shift, budget q = 0.25 (B = 0.2605)

| Method | Accuracy before % | Accuracy after % | Change (pts) | Rolling min after % | Rolling end after % | % of budget, window before | % of budget, window after | % of budget, first half | % of budget, second half | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| ca_nb2 | 72.35 ± 0.42 | 72.90 ± 0.60 | +0.54 ± 0.58 | 65.52 ± 0.92 | 73.98 ± 2.27 | 106.6 ± 5.2 | 97.2 ± 5.6 | 102.3 ± 2.4 | 94.6 ± 4.2 | 20/20 |
| ca_nb3 | 70.97 ± 0.63 | 70.49 ± 0.99 | -0.48 ± 1.30 | 62.93 ± 0.83 | 72.39 ± 3.27 | 101.5 ± 7.0 | 92.9 ± 9.6 | 99.5 ± 2.7 | 100.4 ± 4.6 | 20/20 |
| ca_linucb | 72.74 ± 0.41 | 74.32 ± 0.64 | +1.57 ± 0.90 | 66.67 ± 0.88 | 74.96 ± 2.66 | 99.1 ± 4.8 | 98.3 ± 5.3 | 99.6 ± 1.5 | 98.9 ± 2.2 | 20/20 |
| Oracle | 90.15 ± 0.15 | 93.38 ± 0.09 | +3.23 ± 0.20 | 90.10 ± 0.45 | 93.17 ± 0.49 | 54.0 ± 0.7 | 93.1 ± 1.1 | 53.7 ± 0.4 | 92.6 ± 0.4 | 20/20 |

### Shift, budget q = 0.50 (B = 0.5070)

| Method | Accuracy before % | Accuracy after % | Change (pts) | Rolling min after % | Rolling end after % | % of budget, window before | % of budget, window after | % of budget, first half | % of budget, second half | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| ca_nb2 | 77.86 ± 0.29 | 77.07 ± 0.64 | -0.79 ± 0.65 | 68.98 ± 1.33 | 75.54 ± 2.91 | 99.7 ± 1.0 | 99.3 ± 3.0 | 99.3 ± 0.7 | 99.6 ± 1.7 | 20/20 |
| ca_nb3 | 77.99 ± 0.44 | 75.79 ± 0.53 | -2.20 ± 0.70 | 65.77 ± 1.14 | 72.96 ± 2.98 | 101.1 ± 2.4 | 97.1 ± 3.6 | 100.2 ± 1.0 | 99.9 ± 1.8 | 20/20 |
| ca_linucb | 79.27 ± 0.29 | 78.37 ± 0.59 | -0.90 ± 0.71 | 69.97 ± 1.52 | 73.90 ± 2.23 | 99.6 ± 1.5 | 98.8 ± 2.7 | 100.0 ± 0.5 | 97.9 ± 1.5 | 20/20 |
| Oracle | 90.15 ± 0.15 | 93.38 ± 0.09 | +3.23 ± 0.20 | 90.10 ± 0.45 | 93.17 ± 0.49 | 27.8 ± 0.4 | 47.8 ± 0.6 | 27.6 ± 0.2 | 47.6 ± 0.2 | 20/20 |

### Shift, budget q = 0.75 (B = 0.7535)

| Method | Accuracy before % | Accuracy after % | Change (pts) | Rolling min after % | Rolling end after % | % of budget, window before | % of budget, window after | % of budget, first half | % of budget, second half | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| ca_nb2 | 82.24 ± 0.23 | 81.29 ± 0.36 | -0.95 ± 0.50 | 66.04 ± 1.14 | 85.78 ± 0.74 | 91.8 ± 1.1 | 122.0 ± 1.4 | 90.6 ± 0.7 | 109.8 ± 1.4 | 20/20 |
| ca_nb3 | 81.28 ± 0.20 | 82.68 ± 0.57 | +1.40 ± 0.60 | 71.66 ± 2.09 | 82.34 ± 2.09 | 85.4 ± 1.7 | 125.9 ± 3.0 | 84.7 ± 1.3 | 116.5 ± 1.3 | 20/20 |
| ca_linucb | 82.24 ± 0.15 | 82.17 ± 0.56 | -0.07 ± 0.61 | 69.16 ± 1.19 | 80.20 ± 2.38 | 88.6 ± 1.1 | 118.5 ± 3.2 | 83.9 ± 1.3 | 115.5 ± 1.1 | 20/20 |
| Oracle | 90.15 ± 0.15 | 93.38 ± 0.09 | +3.23 ± 0.20 | 90.10 ± 0.45 | 93.17 ± 0.49 | 18.7 ± 0.2 | 32.2 ± 0.4 | 18.6 ± 0.1 | 32.0 ± 0.1 | 20/20 |

Missing or stale runs: 0

## Provenance

Runs: 740; dirty runs: 0; commits: 1d4c2f1 (180), 45b0bda (540), e6704af (20); current HEAD: e6704af.

WARNING: runs come from 3 different commits

WARNING: run commit(s) 1d4c2f1, 45b0bda differ from the current HEAD e6704af
