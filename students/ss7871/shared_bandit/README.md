# Shared-representation NeuralBandit

This directory implements the proposed shared-encoder extension on the same Forest Cover Type task as `../reproduce/`. `shared1` uses one shared hidden layer and seven reward heads; `shared2` maintains 15 such configurations with one EXP3 selector. Within each configuration, the shared layer and the selected action's head update from the observed reward. Other heads' own parameters do not update, but their predictions can change as the shared layer changes.

At action selection the chosen configuration predicts all seven actions. During updates, each configuration computes the shared features and only its selected-action head; this mirrors the independent baseline's selected-action-only predictor computation and preserves the previous update mathematically.

The implementation uses sigmoid activations, no bias, half squared error, selected-action inverse-probability weighting, the same configuration grid, and the same exploration and stream rules as the independent-network reproduction. Multiple configurations each keep their own encoder. The global EXP3 committee update follows the reproduction's documented interpretation. Only chosen-action rewards are used.

First prepare the data and run the original-method experiments as described in
[`../reproduce/README.md`](../reproduce/README.md), using its default
`results/paper` output. The comparison below reads `nb1` and `nb2` results from
that folder and expects the same seeds and settings. From this directory, with
the dependencies installed:

```bash
python -m unittest -v
python experiment.py --rounds 2000000 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 4
python compare.py
```

Results are excluded from Git. Use the same seeds and data as `../reproduce/` for comparisons. The stream repeats data and scores each action before updating; results are not held-out test accuracy. Same width means a much smaller parameter count for sharing; it does not isolate the effects of parameter count and weight sharing. Runtime is not directly comparable across machines, worker counts, or compiled first calls. These are independently reconstructed baselines and have not reproduced all reported results in the original paper.

## Exploration and update-weight sensitivity

`--gamma` controls action exploration. `--weight-cap` caps the inverse-propensity multiplier in the neural update; the default `0` means no cap and preserves the initial implementation. A cap modifies the estimator and may introduce bias. It is not part of the original paper's unmodified update.

The tuning grid tested gamma values `.005`, `.01`, and `.05`, with caps `0` (uncapped) and `100`, using seeds 10--12, two million decisions, and both stationary and drift conditions. Settings were ranked by the mean of the full-stream accuracies across the two conditions. The best grid choice was gamma `.005`, cap `100`. Its evaluation used previously unused seeds 13--17, with an uncapped comparator on the same seeds. Seeds change the stream shuffle/start and randomness, but the underlying dataset is shared, so this is not a held-out-data test. To run one evaluation setting:

```bash
python experiment.py --methods shared2 --gamma 0.005 --weight-cap 100 --rounds 2000000 --seeds 13 14 15 16 17 --workers 4 --output results/evaluation/cap-100
python experiment.py --methods shared2 --gamma 0.005 --weight-cap 0 --rounds 2000000 --seeds 13 14 15 16 17 --workers 4 --output results/evaluation/cap-0
python summarize_evaluation.py
```

The result is an ablation on the shared model and does not isolate the shared architecture from clipping when comparing against the unchanged original baseline. The cap is not enabled by default so older runs can be reproduced.

## Independent-network cap comparison

The `independent_cap.py` and `experiment_independent.py` files are a separate sensitivity implementation of the three original architectures, with an optional cap on the neural update. The original reproduction files remain unchanged. Cap `0` is checked against the original implementation; cap `100` is the same intervention applied to the shared model. Run the matched five-seed comparison with:

```bash
python experiment_independent.py --algorithms nb1 nb2 nb3 --weight-cap 0 --rounds 2000000 --seeds 13 14 15 16 17 --workers 4 --output results/independent-evaluation/cap-0
python experiment_independent.py --algorithms nb1 nb2 nb3 --weight-cap 100 --rounds 2000000 --seeds 13 14 15 16 17 --workers 4 --output results/independent-evaluation/cap-100
python summarize_independent.py
```

The summary also reads the shared-model evaluation results from the commands above. The cap is a proposed modification and should not be described as part of the original paper.

## Resource benchmark on Windows

`benchmark_resources.py` measures both capped committees in fresh processes with one worker each, after warming Numba. It reports five sequential runs of 200,000 stationary decisions (seeds 13--17); this includes online action selection, reward feedback, and updates, rather than inference alone. The parent samples each process's working set every 20 ms; working set includes Python, libraries, the dataset, compilation artifacts, and arrays, so it is not model-only memory. Padded weight-array sizes use NumPy `nbytes` for the exact shapes and float64 dtype used by the implementations. The benchmark does not measure isolated prediction latency, GPU memory, or energy.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python benchmark_resources.py --rounds 200000
python benchmark_resources.py --rounds 200000 --reverse --output results/resource-benchmark-reverse
python benchmark_resources.py --rounds 200000 --include-nonlinear --output results/resource-nonlinear
```

Reverse order is a second measurement, not a statistical control for all machine load. Report both orders, hardware, and process-memory limitations. Timing is machine- and implementation-specific; do not infer deployment speed solely from the number of weights.

## Nonlinear action heads

`nonlinear_model.py` adds one eight-neuron sigmoid hidden layer to each action head, retaining the shared encoder and sigmoid reward output. There are no biases, following the existing implementation. `experiment_nonlinear.py` tests this committee on the same streams and settings as the capped linear-head and capped independent committees. This version has 82,290 active trainable weights, compared with 54,843 for the linear-head committee and 361,095 for the independent committee. Those counts exclude padded storage and do not constitute measured runtime or peak memory.

```bash
python experiment_nonlinear.py --rounds 2000000 --seeds 13 14 15 16 17 --head-width 8 --weight-cap 100 --workers 4
python summarize_nonlinear.py
```

The summary requires the earlier capped independent and linear-head runs on the same seeds. These seeds have been used in previous evaluations and therefore are not an untouched test set; the data itself is repeated online. The nonlinear head adds capacity, so improvements cannot be attributed solely to nonlinearity without capacity-matched controls.

## Fixed held-out locations

`prepare_holdout.py` constructs one class-stratified 80/20 split with split seed 2026. Only training locations are used to compute quintile boundaries. `holdout.py` trains and saves checkpoints and evaluates without updating them; its test score integrates the frozen committee's EXP3 and action-exploration probabilities exactly. With changing labels, it evaluates under the label mapping from the final training period. `summarize_holdout.py` writes compact summaries and paired seed differences to `reported_results/holdout/`.

All prior architecture and cap choices were informed by the full dataset, including locations assigned to this held-out split later. The current runs prevent direct training on test examples, but the test set is not untouched by previous model selection. Five seeds are used with one fixed split, not five independent splits. See the root README for complete commands and interpretation.
