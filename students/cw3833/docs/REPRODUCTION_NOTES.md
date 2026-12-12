# Reproduction notes

## What was wrong in the first version, and how it was found

The conditional-IPS implementation of Eq. 1 divides the selected action's gradient by its probability given the acting member. With γ = 0.005 and K = 7, an action other than the member's greedy choice has probability 0.005/7, giving a multiplier of 1,400. Large steps can saturate sigmoid units. The runs measure final-window accuracy rather than activation saturation directly. The conditional-IPS result was 61.31% at one million rounds.

Diagnosis steps (seed 0, 300k rounds, development only):

| Variant | last-100k accuracy |
|---|---:|
| full-information online MLP (width 25, rate 1; every class updated) | 78.0% |
| NB2, literal IPS (sampled member's propensity) | 55.3% |
| NB2, IPS with each member's own propensity | 62.4% |
| NB2, IPS with marginal (mixture) propensity | 65.6% |
| NB2, IPS capped at 10 | 73.7% |
| NB2, no importance weight | 75.0% |

The supervised development run illustrates the accuracy attainable with access to every class label. Within our bandit implementation the update rule materially affects accuracy.

## Implemented choices

1. One network per action, `σ(vᵀσ(Wx))`, no biases (d·C + C connections, as stated in the paper).
2. Loss ½(f − r)²; weights initialized U(−0.5, 0.5); hidden gradients use pre-update output weights.
3. Committee: widths {1, 5, 25, 50, 100} × rates {0.01, 0.1, 1}; EXP3 with γ_model = 0.1 in log space.
4. All members update the network of the played action (never unplayed actions).
5. Covertype: 10 continuous features × 5 equal-frequency bins (full-data quantiles), plus 44 binary
   features, giving 94 inputs. Shuffled stream, random offset, looped. Rotation 1→2→…→7→1 at 500k.
6. Main selector comparison uses **unweighted SGD** (`"ips": false`). The weighted variants are kept as
   `nb2_ips` and `nb2_ips_marginal`.

## Comparison with the original study

The original stationary comparison uses accuracy over its last 100,000 rounds (NB2 76%, LinUCB 72%). Our unweighted NB2 yields 78.79% and LinUCB 71.99% in that window. Across all one million rounds the unweighted NB2 mean is 76.02%. These are different estimands. The original Figure 1 shows repeated rotations every 500,000 rounds. We use one rotation. The original offline regret reference has 93% accuracy. Our Covertype error count uses the correct class on every round. NB3, Banditron and contextual Thompson sampling from the original comparison remain outside this study.

## Seed use and statistics

The forgetting rate was chosen on synthetic development seeds 10000–10004. The main synthetic evaluation uses seeds 0–19. Covertype seed 0 was inspected during development. The post-rotation check excluding that seed yields 52.69% accuracy for unweighted NB2 and 64.07% for the leader over nine paired seeds. The supplementary matched-IPS experiment uses the same 20 synthetic evaluation seeds with fixed hyperparameters. Its three regret comparisons form a separate Holm correction family.

The seed is the unit of replication. Intervals use Student's t distribution. Tests compare paired differences and use Holm correction within each suite and metric. The slow-forgetting ablation uses a positive rate of 0.00001. In the five-seed Covertype ablation the standard versus slow-forgetting post-rotation comparison has adjusted p = 0.0554.
