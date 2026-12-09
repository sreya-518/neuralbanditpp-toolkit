# NeuralBandit2 and NeuralBandit3 on mathematical routing

Each method is trained once per seed and cost penalty on the same 2,417 cached interactions used by the proposed extension. The four candidate networks and EXP3 update convention match the Forest experiment. The protocol specifies the action and model exploration parameters, shared reward updates and deterministic frozen-policy rule. Selection probabilities for the network gradient condition on the actually sampled configuration(s). Zero gradients for unplayed actions permit all four candidates to train from the same observed scalar reward.

- `freeze.py` uses training/validation feedback and test question text. It locks 40 prediction vectors before evaluation.
- `evaluate_committees.py` verifies the action/ID ordering and freeze digests, then uses the same score loader as the proposed router.
- `results/test_summary.csv` reports means across five training seeds on the same 813 held-out questions. The per-seed standard deviations describe algorithm variability.
- `test_committee.py` checks action isolation, committee credit, conditional propensities, feedback sequencing and frozen inference.

Run from the package root after the main routing freeze is available.

```sh
python -m unittest discover -s final_work/committees -p 'test_*.py'
python final_work/committees/freeze.py
python final_work/committees/evaluate_committees.py
```
