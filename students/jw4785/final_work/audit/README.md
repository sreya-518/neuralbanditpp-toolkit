# Audit of the numerical reward

The evaluation rewards exact agreement between the extracted number and the official GSM8K final number. A second reading of cached responses can test whether the extraction rule captures the number the model actually reports. Mathematics and units can still change the interpretation of that number.

## What was reviewed

Starting with 2,417 retained training questions and 798 retained validation questions, the audit sampled 80 response–model pairs across 80 different questions. For each of the four models it selected 15 training responses and 5 validation responses. Within each stratum, it ranked pairs by a fixed SHA-256 hash of the salt, question ID and model ID. It excluded the 32 pairs inspected in the earlier audit before sampling. Outcome, text length, parse rule and correctness played no part in selection.

The reviewer was an AI assistant. For each sampled pair, the assistant read the full cached model answer and question with the stored extraction, score and reference hidden. It recorded the numerical value stated in the final conclusion, preserving that value even when earlier lines disagreed. After transcription, the verification script compared the readout with the stored decimal and reference. It did not revise the original labels. The sample comes solely from questions where all four outputs met the existing parser's eligibility rule.

| Independent readout check | Result |
| --- | ---: |
| Stated final number agreed with the saved extraction | 80 / 80 |
| Applying exact decimal equality to the readout agreed with the saved binary label | 80 / 80 |
| Stated final number equaled the official reference | 52 / 80 |
| Readouts using a single value in the final paragraph / final equation / explicit cue | 70 / 9 / 1 |

Two validation cases illustrate what this counts. For question 531, Mistral 7B initially totals six hours to recover escaped animals. It later totals ten hours for all five animals, which agrees with the reference and earns a match. For question 3181, the same model calculates eight seconds for a sheepdog to close a 160-foot gap by dividing by the dog's speed. The sheep is moving. The correct closing speed is 20 − 12 = 8 feet per second, giving 20 seconds. The stored nonmatch correctly captures that mistaken conclusion.

## A targeted check found three false negatives

A separate search of the 12,860 retained development response–model pairs flagged 14 archived nonmatches with a digit followed by a scale word such as “million” or “dozen” in the final paragraph. Inspection confirmed the following examples outside the 80-pair sample.

| Split and question ID suffix | Model | Answer expressed by model | Number extracted | Gold | Stored match |
| --- | --- | --- | ---: | ---: | ---: |
| Validation, 402 | Claude Instant | $192 million | 192 | 192,000,000 | 0 |
| Validation, 402 | Claude V2 | $192 million | 192 | 192,000,000 | 0 |
| Training, 3967 | Mistral 7B | 0.75 dozen roses | 0.75 | 9 | 0 |

In the first question the studio keeps 60% of $420 million and spends $60 million, yielding a $192 million profit. In the second question 36 roses are halved twice, leaving nine. All three answers express the reference quantity. The scorer drops a multiplier in these cases. Selection based on an existing nonmatch and a scale word makes this check appropriate for finding failure modes. It cannot estimate their frequency. All primary experiment comparisons retain the frozen scoring rule.

The common subset contains 4,028 of 7,450 source questions. Answer formats on the other 3,422 questions prevented at least one model's output from meeting the common rule. The audit has no measurements of extraction accuracy on those excluded prompts. It also offers no human inter-rater evidence and does not independently verify every model's derivation.

## Reproduce

The two scripts use Python's standard library. From this directory, run:

```sh
python review.py --blind --start 1 --stop 10
python review.py
python scale_cases.py
```

An optional `--project /path/to/NeuralBandit_Final_Project` argument points either script to the directory containing both original stage folders. `observations.csv` contains every sampled ID, model and independently transcribed final value, with notes on selected answers. The sampler explicitly allowlists development IDs before decoding any mixed-file response fields. The investigation used no internal-test responses.
