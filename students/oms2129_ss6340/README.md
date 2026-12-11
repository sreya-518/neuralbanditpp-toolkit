# Forgetting in NeuralBandit3
## Sliding-Window and Discounted Model Selection under Concept Drift

**Authors:** Olivia Sharratt and Srinidhi Sathish  
**UNIs:** oms2129, ss6340  
**Course:** Deep Learning, Columbia University

## Overview

This project builds on *A Neural Networks Committee for the Contextual Bandit Problem* by Robin Allesiardo, Raphaël Féraud, and Djallel Bouneffouf.

We implemented the NeuralBandit methods and investigated whether forgetting older reward information in NeuralBandit3’s model selectors improves performance under repeated concept drift.

Our research question is:

**Can forgetting older model-selection evidence reduce mistakes when the relationship between contexts and rewards changes?**

## What We Changed and Why

NeuralBandit3 maintains a separate EXP3 selector for each action. These selectors choose among neural-network configurations using accumulated reward evidence. After a change in the environment, older evidence may become less informative.

We compared four conditions:

| Method | Selector memory |
|---|---|
| Original NB3 | Accumulates reward contributions without explicit forgetting |
| Discounted NB3 | Gradually reduces older contributions using exponential discounting |
| Windowed NB3 | Retains contributions from only the most recent interactions |
| Combined NB3 | Applies both discounting and a sliding window |

The neural-network architectures, exploration settings, and training procedure remain unchanged across conditions. The modifications affect selector updates rather than removing training examples or resetting network parameters.

## Files

- `Baseline.ipynb`: Main notebook containing preprocessing, algorithm implementations, experiments, and analysis.
- `requirements.txt`: Python dependencies.
- `paper.pdf`: Final project report.
- `NB3_results/`: Saved extension experiment outputs and analysis files.

## Environment and Dependencies

The notebook was developed in Google Colab using Python and the following packages:

- NumPy
- pandas
- scikit-learn
- PyTorch
- Matplotlib

Install dependencies from a terminal with:

    pip install -r requirements.txt

Alternatively, run this in a Colab code cell:

    %pip install numpy pandas scikit-learn torch matplotlib

Google Drive mounting is provided through Colab’s `google.colab` module.

## How to Run

When we implemented our workflow, we used Google Colab with Google Drive to store checkpoints and experiment results. Running the notebook requires mounting Drive and adjusting file paths.

1. Open `Baseline.ipynb` in Google Colab.
2. Install the dependencies if they are not already available.
3. Run the Google Drive mounting cells and authorize access.
4. Search the notebook for `/content/drive/MyDrive/` and update save/load paths to match your Drive folders.
5. For analysis using existing outputs, upload the supplied `NB3_results/` folder to Drive and point the corresponding analysis cells to that location.
6. Run the preprocessing and algorithm-definition cells before the experiment sections.
7. Run the desired experiment sections, followed by their analysis cells.

The notebook contains exploratory runs, parameter sweeps, stationary comparisons, and final extension experiments. It is organized as an interactive research notebook rather than a single automated execution script.

Some stationary-analysis cells expect separately saved NB2, NB3, or LinUCB checkpoints. To use those cells, provide the corresponding checkpoints and update their paths, or run the preceding training sections that create them.

**There is currently no fully automated one-command run.** Drive mounting, path configuration, and selecting the relevant notebook sections are required.

### Regenerate Results from Saved Outputs

Use the supplied final-run reward files to regenerate extension comparisons without retraining. Run the relevant analysis cells after configuring their input paths.

### Rerun the Final Extension Experiments

Use the following settings:

| Setting | Value |
|---|---|
| Methods | Original, discounted, windowed, combined NB3 |
| Evaluation seeds | 42, 43, 44 |
| Rounds per run | 100,000 |
| Drift interval | 25,000 rounds |
| Discount factor | 0.9999 |
| Window size | 5,000 interactions |
| Main evaluation period | Rounds 25,001–100,000 |

The full comparison contains 12 runs. Recorded execution times were approximately 17–18 minutes per run in our environment; runtime varies by hardware.

## Dataset and Reward Setup

We use Forest Cover Type, loaded through scikit-learn’s `fetch_covtype`. The initial download requires internet access.

Preprocessing retains the 44 binary indicator features and converts the 10 numerical features into five rank-based bins each, producing 94 binary features.

The seven classes become seven possible actions. The algorithm receives reward 1 when its chosen action matches the current correct label and 0 otherwise. It receives feedback only for the selected action.

For the extension experiments, the correct labels rotate cyclically after rounds 25,000, 50,000, and 75,000. Context features remain unchanged.

## Experimental Design

We selected discounting and window settings using development seed 0, then evaluated the selected settings using seeds 42, 43, and 44.

Within each evaluation seed, all four methods begin with the same network parameters and context stream. Learned parameters may subsequently differ because methods can choose different actions and observe different rewards.

Discounting and windowing were tuned separately. The combined method uses those individually selected settings rather than jointly tuned parameters.

Our main metric is cumulative mistakes over the 75,000 rounds after the first drift. Mistakes avoided are calculated relative to original NB3 within each seed.

## Results

### Final Extension Comparison

Results below are averaged across seeds 42, 43, and 44 over rounds 25,001–100,000.

| Method | Mean mistakes | Accuracy | Relative mistake reduction | Seeds improved |
|---|---:|---:|---:|---:|
| Original NB3 | 51,009.7 | 31.99% | — | — |
| Discounted NB3 | 49,778.3 | 33.63% | 2.41% | 2/3 |
| Windowed NB3 | 45,732.3 | 39.02% | 10.35% | 3/3 |
| Combined NB3 | 49,447.7 | 34.07% | 3.06% | 2/3 |

Windowing produced the largest average improvement, avoiding approximately 5,277 mistakes and increasing accuracy by 7.03 percentage points.

Adding discounting to windowing weakened the gain under the tested settings.

### Mistakes Avoided by Seed

Positive values indicate fewer mistakes than original NB3.

| Seed | Discounted | Windowed | Combined |
|---|---:|---:|---:|
| 42 | 1,342 | 1,654 | 1,665 |
| 43 | −1,392 | 4,445 | −2,024 |
| 44 | 3,744 | 9,733 | 5,045 |

### Reproduction Results

In our stationary comparison over 500,000 rounds using seed 42:

| Method | Accuracy |
|---|---:|
| LinUCB | 71.7% |
| NeuralBandit2 | 65.1% |
| NeuralBandit3 | 43.6% |

Our implementation did not reproduce the original paper’s stationary performance ordering. The extension results therefore demonstrate improvements relative to our implemented NB3 baseline, rather than improvements over the original paper’s reported results.

## Limitations

- Evaluation uses one dataset and a fixed synthetic label-rotation schedule.
- Three evaluation seeds provide limited evidence about consistency across runs.
- Parameter selection uses one development seed, with different horizons for the discounting and windowing sweeps.
- Combined-method parameters were not jointly tuned.
- Development occurred in stages, with some evaluation results available before later comparisons.
- We have not established whether forgetting preserves performance during long stationary periods.
- Fewer overall post-drift mistakes do not establish faster recovery after every change. Recovery time was not calculated for windowed or combined NB3.
- Selector behavior was not measured closely enough to confirm why windowing helped.
- Execution requires manual Colab setup, Drive mounting, and path configuration. Exact numerical agreement across different software or hardware environments has not been verified.

## What We Learned

Changing model-selection memory can improve post-drift performance while keeping the neural-network training procedure fixed.

The ablation also showed that combining two forgetting mechanisms does not necessarily improve performance under separately selected settings. Windowing alone gave the strongest result in our experiments, although the benefit varied substantially across seeds.

Our workflow also highlighted the value of separating training, saved outputs, and analysis when preparing research code for others to run.

## Future Work

- Validate the original-method implementation more closely.
- Evaluate additional seeds, datasets, and drift schedules.
- Test long stationary periods to measure the cost of forgetting.
- Jointly tune discount factors and window sizes.
- Track selector probabilities to investigate the adaptation mechanism.

## Reference

Robin Allesiardo, Raphaël Féraud, and Djallel Bouneffouf. 2014.
*A Neural Networks Committee for the Contextual Bandit Problem.*

https://arxiv.org/abs/1409.8191