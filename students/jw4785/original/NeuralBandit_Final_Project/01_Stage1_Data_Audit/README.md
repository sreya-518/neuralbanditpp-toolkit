# NeuralBandit mathematical routing — Stage 1

Stage 1 checks whether a cached mathematical QA routing experiment can be built.
It does not train a router or establish any proposed-method improvement.

## Findings

- RouterBench revision `784021482c3f320c6619ed4b3bb3b41a21424fcb`, `routerbench_0shot.pkl`: 7,450 `grade-school-math` questions, 11 complete model columns.
- Every target question exactly matches the original GSM8K **training** set. The cache has no official GSM8K-test outputs. Source `dev` IDs do not imply official GSM8K dev/test.
- Despite the filename, these math prompts contain five fixed demonstrations. Router context is only the second prompt element: the target question.
- Cached native performance scores are not binary numerical correctness. The available converter and evaluator configuration use fact-relation categories; their ordering must not be treated as mathematical accuracy.
- A conservative numeric matcher creates a 4,028-question common subset for Mistral 7B, WizardLM 13B, Claude Instant, and Claude V2.
- The primary subset contains 2,417 train / 798 validation / 813 test questions. No held-out correctness aggregate has been computed for model selection or tuning.
- On the same 2,417 training questions, best fixed numerical match is 91.23%; hindsight correct-answer selection is 95.74%. This is empirical headroom, not an achievable policy or theoretical regret oracle.

## Contents

- `NeuralBandit_Stage1_Report.html`: self-contained Chinese report and chart.
- `experiment_config.json`: frozen initial actions, split, feedback fields and proposed bounded utility convention.
- `data/learner_contexts.jsonl`: question-only contexts with IDs and split metadata. No answers, costs, cached outputs, native scores, oracle choices or correctness labels.
- `data/evaluator_feedback.jsonl.gz`: PRIVATE TO THE EVALUATOR. Includes all four cached actions, response, numeric label, historical cost and provenance. A bandit must receive only its chosen action's feedback.
- `data/question_splits.csv`: complete source-question assignment and primary eligibility, for experiment bookkeeping rather than model features.
- `results/`: training-only comparison, parser coverage, rejection reasons, pairwise rescue counts and utility headroom.
- `scripts/scoring.py`: fixed conservative extraction rules.
- `scripts/prepare_stage1.py`: reproducible public-source preparation. No API key, GPU or LLM inference required.
- `audit/`: pinned source identifiers, source-code snippets, question matching and assistant spotchecks.
- `abstract_updated.txt`: minimal factual correction to the abstract's evaluation sentence.

## Rebuild

Use Python 3.11+ in a fresh virtual environment. From this directory:

```bash
python -m pip install -r requirements.txt
python scripts/prepare_stage1.py --output rebuilt
```

The command downloads approximately 100 MB of public cached data and the small official GSM8K training JSONL. It checks the pinned cache SHA-256 before using a restricted data-only pickle loader. If the files are already available:

```bash
python scripts/prepare_stage1.py --cache /absolute/path/routerbench_0shot.pkl --gold /absolute/path/train.jsonl --output rebuilt
```

The complete input pickle is excluded from this package; derived question contexts and evaluator feedback are included. The scripts rebuild numerical data, configuration and the plot. The report is a static snapshot of the audited run.

## Scoring and limitations

The scorer examines the final nonempty paragraph. It accepts an explicit numeric answer cue, a simple boxed number, a terminal equation RHS with a single numeric value, or one distinct numeric value in the final paragraph. It abstains on unresolved multiple values, conflicting cues, unsupported numeric forms, explicit unit mismatch, or absent numbers. It never consults gold to choose which number to extract. Decimal equality compares the extracted number with the official final number after `####`.

The full source cache's legacy score is retained only as provenance; it is not the primary reward. Last-number extraction was rejected after it produced definite errors in an initial 33-response assistant inspection. A separate 32-response assistant inspection of the conservative subset found no definite extraction errors. These are small assistant spotchecks, not human validation or proof verification.

The common subset is retrospectively filtered using all four cached output formats. This may exclude difficult questions and change model rankings; numerical match on this subset is not full-GSM8K accuracy. The format eligibility is not knowable before model generation in a deployment. Do not claim that the filter is a deployable routing step. Exact number matching can also miss equivalent answers expressed in different units or words.

The internal split is fixed by SHA-256 of seed `42` and normalized question text. Source-wide aggregate scores were examined during exploratory field checks; this is not a blind external test. Subsequent tuning must use only train/validation, and test must not select models or hyperparameters. Add broader scorer auditing before reporting final project results.

All costs are preserved historical benchmark estimates. They are not current API quotes, physical compute measurements or paid expenses for this run. Actual cached per-response cost is only available after action selection; a router must estimate it from allowed prompt information and past selected feedback. The scalar utility does not guarantee a hard monetary budget.

No router has been trained. Model complementarity and a hindsight oracle do not establish learnability or a positive result. The next task is a minimal selected-feedback environment and NeuralBandit1 reproduction, followed by NB2/NB3 and controlled baselines.

## Sources and attribution

- RouterBench: https://huggingface.co/datasets/withmartian/routerbench
- Code/paper: https://github.com/withmartian/routerbench and https://arxiv.org/abs/2403.12031
- GSM8K: https://github.com/openai/grade-school-math
- Pinned fact rubric: https://github.com/withmartian/martian-evals/blob/00377e7ccb1395af1a489bd54e17699b4474f22d/evals/registry/modelgraded/fact.yaml
- Pinned math eval configuration: https://github.com/withmartian/martian-evals/blob/00377e7ccb1395af1a489bd54e17699b4474f22d/evals/registry/evals/grade-school-math.yaml

Cite Hu et al. (2024), *RouterBench: A Benchmark for Multi-LLM Routing System*, and Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems*. GSM8K source is MIT licensed; RouterBench code is MIT licensed. The HF dataset card does not specify a separate dataset license. Preserve provenance and review redistribution terms before any public release of cached model outputs.
