# Second SnapBack attempt on held-out seeds

V3 was the first configuration to pass both G1 thresholds on development seeds
0–2. The first attempt also used those development seeds and failed its gate.
The second attempt freezes the following settings before collecting held-out
SnapBack results.

```json
{
  "B": 512,
  "J": 8,
  "P": 10000,
  "R": 30,
  "eps": 0.02,
  "min_reward": 0.6666666666666666,
  "recall_distance": true,
  "second": true,
  "share_live_only": false,
  "tau": 0.14182966633220323,
  "vote_while_leading": true
}
```

The mixed-loss tracking committee uses 30 live models, learning rate 1/2 for
exponential weights, fixed share 0.001, and IGW exploration with scale 10,000.
Snapshots vote only when one has the highest pre-play weight. Every active
entry is scored on the actual play. The stored configuration specifies whether
share is redistributed only to live models and whether recall additionally
requires source distance strictly above tau.

Use Covertype seeds 10–19 with the original five stream definitions, horizons,
log schedules and 0.93 reference. Reuse existing TC, oracle and discounted baseline
runs. Compare the frozen policy on C0–C4 with TC. On C2 and C3, run the frozen
policy with recall disabled and the first attempt’s configuration 5 with votes
always enabled. Revisited-segment regret uses exact segment boundaries and
includes only the second and later visits to each regime.

- H1 (C2, C3): gap closed of at least 50% in revisited segments;
- H2 (C0, C1): total regret at most 1.02 times TC's;
- H3 (C4): regret in revisited segments below TC's;
- H4 (C2, C3): total regret below the better of discounted LinUCB and random-feature ridge.

The primary H1 and H2 point estimates use ratios of paired sums. H4 chooses the
discounted comparator with lower mean total regret separately for each stream.
For each comparison report the paired mean threshold margin, its two-sided
Student t 95% interval and the number of seeds satisfying the corresponding
threshold. Judge the hypothesis by its stated mean threshold on every required
stream. Report coverage for any incomplete cohort. The prespecified deadline
cuts confirmation ablations before C4.
