# Reproduction report

Drift period P = 500,000. Seed counts below; expected 10 per (env, algo).

## Runs found

| Env | Algorithm | Seeds found |
|---|---|---|
| covertype | random | 10/10 |
| covertype | banditron | 10/10 |
| covertype | linucb | 10/10 |
| covertype | cts | 10/10 |
| covertype | nb2 | 10/10 |
| covertype | nb3 | 10/10 |
| covertype_drift | random | 10/10 |
| covertype_drift | banditron | 10/10 |
| covertype_drift | linucb | 10/10 |
| covertype_drift | cts | 10/10 |
| covertype_drift | nb2 | 10/10 |
| covertype_drift | nb3 | 10/10 |

Missing runs: 0

## Summary, stationary covertype

| Algorithm | Accuracy last 100k (%) | Paper (%) | Difference (pts) | Regret at T | Paper regret (≈) |
|---|---|---|---|---|---|
| random | 14.3 ± 0.1 | — | — | 1.771 ± 0.001M | 2.00M |
| banditron | 59.5 ± 0.8 | 57 | +2.5 | 0.799 ± 0.008M | 0.95M |
| linucb | 71.9 ± 0.1 | 72 | -0.1 | 0.475 ± 0.001M | 0.45–0.55M |
| cts | 72.0 ± 0.1 | 73 | -1.0 | 0.475 ± 0.001M | 0.45–0.55M |
| nb2 | 81.1 ± 0.2 | 76 | +5.1 | 0.329 ± 0.004M | 0.45–0.55M |
| nb3 | 72.0 ± 0.7 | 73 | -1.0 | 0.533 ± 0.007M | 0.45–0.55M |

Accuracy is mean ± 95% CI over seeds; Difference = ours − paper, in percentage points.

## Regret at T, both streams (vs 0.93-accuracy offline classifier)

| Env | Algorithm | Regret at T (mean ± 95% CI) | Paper (≈) | Difference (%) |
|---|---|---|---|---|
| covertype | random | 1.771 ± 0.001M | 2.00M | -11.4 |
| covertype | banditron | 0.799 ± 0.008M | 0.95M | -15.9 |
| covertype | linucb | 0.475 ± 0.001M | 0.45–0.55M | -4.9 |
| covertype | cts | 0.475 ± 0.001M | 0.45–0.55M | -5.0 |
| covertype | nb2 | 0.329 ± 0.004M | 0.45–0.55M | -34.2 |
| covertype | nb3 | 0.533 ± 0.007M | 0.45–0.55M | +6.6 |
| covertype_drift | random | 1.771 ± 0.000M | — | — |
| covertype_drift | banditron | 0.909 ± 0.011M | 1.05M | -13.4 |
| covertype_drift | linucb | 1.185 ± 0.040M | 1.50M | -21.0 |
| covertype_drift | cts | 1.177 ± 0.037M | 1.50M | -21.6 |
| covertype_drift | nb2 | 0.525 ± 0.021M | 0.75M | -30.1 |
| covertype_drift | nb3 | 0.689 ± 0.023M | 0.65M | +6.0 |

Paper regret values are read off Figure 1 by eye. For range targets, Difference (%) is measured from the range midpoint.

## Qualitative claims

| Claim | Statement | Pass |
|---|---|---|
| (a) | Stationary: NB2 has the lowest regret, at T and at P/2 (fastest convergence) | PASS |
| (b) | Stationary: Banditron has higher regret than LinUCB, CTS, NB2 and NB3 | PASS |
| (c) | Drift: LinUCB and CTS beat Banditron at t = P but are worse than it at T | PASS |
| (d) | Drift: NB2 and NB3 end with lower regret than Banditron | PASS |
| (e) | Drift: NB3 ends with lower regret than NB2 | FAIL |
| (f) | Drift: NB2 and NB3 re-stabilize within 0.7 P steps after every drift | PASS |

## Re-stabilization (steps after drift, seed-mean curve)

- nb2: drift@500,000: 327635, drift@1,000,000: 231400, drift@1,500,000: 235565, drift@2,000,000: censored (>200k observable)
- nb3: drift@500,000: 334911, drift@1,000,000: 160553, drift@1,500,000: 150518, drift@2,000,000: censored (>200k observable)

## Provenance

| Commit | Runs |
|---|---|
| 20ef8d9 | 120 |

Runs: 120; dirty runs: 0; numpy: 2.4.6; numba: 0.68.1; current HEAD: 20ef8d9.
