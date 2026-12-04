# Step-1 diagnosis: slow post-drift recovery (diag_oracle)

## 1. Committee lock-in (NB2, 4 drifts x 10 seeds = 40 drift events)

- EXP3's probability on its pre-drift favorite model, just before the drift: mean 0.77; 50k steps after: 0.60; 100k steps after: 0.63.
- Steps until EXP3's top model changes after the drift: median 20,000; never within 500k in 18/40 events.
- The best single model over the first 100k post-drift steps differs from the pre-drift favorite in 24/40 events.
- First 100k post-drift steps, mean accuracy: algorithm 56.0%, pre-drift favorite (its own greedy choice) 55.8%, best single model in hindsight 59.0%.

Pre-drift favorites (count over 40 events): C=25, λ=1: 8, C=50, λ=1: 15, C=100, λ=1: 17
Best post-drift models: C=5, λ=0.1: 1, C=5, λ=1: 8, C=25, λ=0.1: 1, C=25, λ=1: 8, C=50, λ=0.1: 4, C=50, λ=1: 15, C=100, λ=1: 3

## 2. Plasticity (NB2): saturated hidden units and weight size, just before each drift and at the end

Saturated = a(1-a) < 0.01, i.e. |pre-activation| > ~4.6: the unit's gradient is < 4% of its maximum.

| model | EXP3 prob. (end) | saturated share @0.5M / 1.0M / 1.5M / 2.0M / end | mean abs W1 | mean abs W2 |
|---|---|---|---|---|
| C=50, λ=1 | 0.37 | 24% / 37% / 48% / 62% / 71% | 0.42 / 0.64 / 0.83 | 0.90 / 1.34 / 1.67 |
| C=25, λ=1 | 0.28 | 26% / 39% / 52% / 64% / 74% | 0.48 / 0.76 / 1.00 | 1.11 / 1.63 / 1.98 |
| C=100, λ=1 | 0.27 | 19% / 33% / 43% / 55% / 65% | 0.36 / 0.52 / 0.64 | 0.68 / 1.02 / 1.25 |
| C=1, λ=0.01 | 0.01 | 0% / 0% / 0% / 1% / 4% | 0.25 / 0.26 / 0.29 | 1.06 / 1.42 / 1.53 |
| C=1, λ=0.1 | 0.01 | 7% / 21% / 36% / 46% / 36% | 0.33 / 0.48 / 0.59 | 1.93 / 1.90 / 1.95 |
| C=1, λ=1 | 0.01 | 40% / 61% / 66% / 73% / 67% | 0.69 / 1.11 / 1.47 | 3.19 / 3.67 / 3.82 |
| C=5, λ=0.01 | 0.01 | 0% / 0% / 0% / 0% / 0% | 0.25 / 0.25 / 0.26 | 0.41 / 0.72 / 1.07 |
| C=5, λ=0.1 | 0.01 | 3% / 4% / 14% / 17% / 23% | 0.29 / 0.37 / 0.45 | 1.16 / 1.63 / 1.84 |
| C=5, λ=1 | 0.01 | 31% / 39% / 50% / 61% / 68% | 0.67 / 1.03 / 1.36 | 1.73 / 2.15 / 2.35 |
| C=25, λ=0.01 | 0.01 | 0% / 0% / 0% / 0% / 0% | 0.25 / 0.25 / 0.25 | 0.30 / 0.40 / 0.49 |
| C=25, λ=0.1 | 0.01 | 1% / 2% / 4% / 5% / 8% | 0.27 / 0.30 / 0.33 | 0.53 / 0.78 / 0.95 |
| C=50, λ=0.01 | 0.01 | 0% / 0% / 0% / 0% / 0% | 0.25 / 0.25 / 0.25 | 0.27 / 0.32 / 0.38 |
| C=50, λ=0.1 | 0.01 | 0% / 1% / 2% / 3% / 4% | 0.26 / 0.28 / 0.30 | 0.40 / 0.55 / 0.68 |
| C=100, λ=0.01 | 0.01 | 0% / 0% / 0% / 0% / 0% | 0.25 / 0.25 / 0.25 | 0.26 / 0.28 / 0.31 |
| C=100, λ=0.1 | 0.01 | 0% / 0% / 1% / 2% / 2% | 0.26 / 0.27 / 0.28 | 0.32 / 0.40 / 0.48 |

(W1/W2 columns show the values at 0.5M / 1.5M / end.)

## 3. Oracle interventions (triggered exactly at the true drift points)

Same protocol and metrics as docs/baselines.md (10 seeds, 4 drifts). Lower recovery/loss is better.

| variant | recovered | censored median recovery | per drift (0.5M / 1M / 1.5M / 2M) | post-drift loss, first 100k (± CI) | pre-drift acc. | acc. last 100k | final regret |
|---|---|---|---|---|---|---|---|
| NB2 | 75% | 212,985 | 188k / 191k / 191k / 500k | 19,907 ± 3,176 | 75.9 | 71.5 | 564,752 |
| NB2-O-explore | 80% | 222,752 | 190k / 199k / 204k / 500k | 21,374 ± 2,647 | 76.0 | 71.5 | 569,931 |
| NB2-O-lr3x | 75% | 171,534 | 146k / 145k / 145k / 500k | 11,633 ± 2,087 | 76.4 | 71.5 | 512,818 |
| NB2-O-reinitAll | 100% | 202,296 | 194k / 204k / 209k / 197k | 6,996 ± 237 | 76.7 | 76.5 | 472,696 |
| NB2-O-reinitOut | 100% | 143,284 | 103k / 141k / 170k / 167k | 6,196 ± 170 | 77.3 | 77.9 | 448,507 |
| NB2-O-reset+explore | 85% | 232,017 | 189k / 215k / 218k / 500k | 12,136 ± 272 | 76.6 | 72.9 | 512,910 |
| NB2-O-resetEXP3 | 95% | 222,306 | 160k / 191k / 227k / 398k | 9,921 ± 223 | 76.5 | 73.0 | 502,946 |
| NB3 | 100% | 205,358 | 302k / 180k / 182k / 213k | 23,011 ± 2,019 | 68.0 | 68.2 | 765,164 |
| NB3-O-resetEXP3 | 100% | 210,486 | 153k / 210k / 208k / 241k | 11,956 ± 176 | 69.7 | 69.3 | 674,085 |
