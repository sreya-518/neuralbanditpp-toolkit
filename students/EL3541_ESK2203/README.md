# Neural Contextual Bandits for Adaptive LLM Routing

**Authors:** Enoch Lee (EL3541) and Ethan Kim (ESK2203)  
**Course:** COMS 4626 — Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary

We reproduce NeuralBandit and extend it to route math, coding, and Q&A requests among three small LLMs. We introduce drift-aware and router-guided variants and evaluate their performance under stationary and non-stationary conditions.

## 2. What We Changed vs. NeuralBandit

- **DA-NB:** Detects potential drift using reward prediction errors and temporarily increases exploration and learning rates.
- **RG-NB:** Incorporates recommendations from a baseline LLM router into action selection.
- **RG-DA-NB:** Combines drift adaptation and router guidance.
- **Context representation:** Uses TF-IDF and PCA to represent text requests.
- **Importance-weight clipping:** Caps importance weights at 5 in the LLM routing experiments for numerical stability.
- **Drift scenarios:** Introduces task-mix drift and model regression.

Main implementation files:

- `algorithms/drift_aware_neuralbandit.py`
- `algorithms/router_guided_neuralbandit.py`
- `models/sentence_encoder.py`
- `nonstationary/drift_injector.py`
- `experiments/run_routing.py`

## 3. Why We Expected It to Help

The original NeuralBandit learns continuously but does not explicitly detect drift. Temporarily increasing exploration and learning rates may help the algorithm adapt faster when the environment changes.

Router guidance provides semantic knowledge about requests before the bandit has collected sufficient reward feedback. This may improve routing decisions while preserving the ability to learn online.

## 4. Setup and How to Run Our Code

The local experiments were conducted using Python 3.14.2. LLM inference was performed on Google Colab T4 GPUs.

Run all commands from the directory containing this README.

### Installation

```bash
pip install -r requirements.txt
```

The `data/` directory already contains prompts, embeddings, model answers, graded outcomes, and router recommendations. The main experiments run on a CPU without requiring GPU access.

### Main experiment

Run all three LLM routing scenarios with one command:

```bash
for scenario in none task_mix regression; do python -m experiments.run_routing --scenario "$scenario" || break; done
```

- Policies: 13
- Random seeds: 0–4
- Rounds per run: 900
- Approximate runtime: a few minutes per scenario, depending on hardware.

### Additional experiments

```bash
# Drift-aware synthetic experiment
python -m experiments.run_drift_aware

# Original NeuralBandit reproduction
python data/prepare_covertype.py
python -m experiments.run_reproduction

# Original synthetic experiments
python -m experiments.run_multiseed
```

The Covertype reproduction uses seed 42 and 100,000 rounds. The synthetic experiments use seeds 42–46 and 10,000 rounds per run.

### Generate tables and figures

```bash
python -m experiments.create_paper_table
python -m experiments.create_paper_figures
python -m experiments.create_regret_figure
```

### Tests

```bash
python -m experiments.test_drift_aware
python -m experiments.test_router_guided
```

### Output folders

| Output folder | Contents |
|---|---|
| `results/final_routing/` | Routing accuracy, regret, standard deviations, and figures |
| `results/drift_aware/synthetic/` | DA-NB synthetic experiments |
| `results/reproduction/100000_rounds/` | Covertype reproduction |
| `results/multiseed/` | Original synthetic experiments |
| `results/paper/` | Paper tables and figures |

Saved results correspond to the reported experiments. Fresh runs may produce slightly different NB2, NB3, and LinUCB results across computing environments.

### Rebuild the data (optional)

Rebuilding model responses requires GPU resources, model access, and additional dependencies:

```bash
pip install transformers accelerate
```

```bash
python data/prepare_prompts.py
python -m models.sentence_encoder
python LLM/generate_responses.py --model math --limit 300 --output-dir data/responses_final
python LLM/generate_responses.py --model coding --limit 300 --output-dir data/responses_final
python LLM/generate_responses.py --model general --limit 300 --output-dir data/responses_final
python LLM/baseline_router.py
```

The grading and outcome construction scripts are included in `evaluation/`. The coding grader executes generated Python code and should only be run in an appropriately isolated environment. Regrading is not necessary to reproduce the main experiments.

## 5. Data

We use the Forest Cover Type dataset for the original paper reproduction and a synthetic environment for controlled drift experiments.

For LLM routing, we construct 1,800 prompts from GSM8K, HumanEval, MBPP, and TriviaQA. We evaluate a random subset of 300 prompts (seed 42), consisting of 110 math, 87 coding, and 103 Q&A requests.

- **Context:** TF-IDF reduced to 64 dimensions using PCA, standardized, with an additional bias feature.
- **Actions:** Qwen2.5-Math-1.5B-Instruct, Qwen2.5-Coder-1.5B-Instruct, and Gemma-2-2B-it.
- **Rewards:** Binary correctness based on numerical answers, coding unit tests, or exact-match Q&A grading.

We evaluate three scenarios: no drift, task-mix drift, and model regression. Both controlled drifts occur after step 450.

### Routing policies

- **Original:** NB1, NB2, NB3
- **Extensions:** DA-NB, RG-NB, RG-DA-NB
- **Controls:** NB1 with exploration probabilities of 0.05 and 0.3
- **Baselines:** LinUCB, baseline LLM (Qwen3-4B-Instruct-2507), random routing, best single model, and oracle

## 6. Results

Mean routing accuracy across five seeds:

| Method | No drift | Task mix | Regression |
|---|---:|---:|---:|
| NB1 | 48.0% | 47.5% | 43.4% |
| NB2 | 48.4% | 44.9% | 43.8% |
| NB3 | 46.9% | 42.7% | 43.4% |
| NB1 (moderate) | 49.0% | 47.4% | 43.6% |
| NB1 (high) | 46.4% | 45.7% | 42.5% |
| DA-NB | 47.7% | 46.0% | 43.7% |
| RG-NB | 54.2% | 51.4% | 48.2% |
| RG-DA-NB | 51.9% | 49.7% | 46.9% |
| LinUCB | 53.9% | 47.8% | 49.2% |
| Baseline LLM | 58.0% | 54.3% | 51.1% |
| Random | 42.8% | 36.1% | 41.3% |
| Best single model | 50.7% | 48.6% | 45.0% |
| Oracle | 68.7% | 62.8% | 61.1% |

Full results and standard deviations are available in `results/paper/accuracy_table.csv` and the scenario-specific summary files.

![Ablation accuracy](results/paper/ablation_accuracy.png)

RG-NB improves accuracy over the matched NB1 control by 4.0–5.2 percentage points and reduces cumulative regret by approximately 26% across all three scenarios. Drift adaptation does not consistently improve LLM routing.

![Cumulative regret](results/paper/combined_regret.png)

In the non-stationary synthetic experiment, DA-NB improves overall accuracy from 41.8% to 43.0% compared with the original NB1. Accuracy during the first 200 rounds following each drift improves from 24.7% to 30.6%.

The baseline LLM achieves the highest overall accuracy among non-oracle policies. LinUCB achieves the highest post-drift accuracy among non-oracle policies under model regression.

## 7. Limitations

- Computational constraints limit the LLM evaluation to 300 prompts and 900 rounds per run.
- Repeated requests, shared prompts across seeds, and the absence of an independent test set limit generalizability.
- Exact-match grading may penalize correct but verbose responses.
- Drift detection can trigger false alarms in stationary environments.
- Controlled drifts do not capture gradual, temporary, or irregular changes.
- Model responses and baseline router recommendations are precomputed.
- The Covertype reproduction uses a shorter experimental horizon than the original paper.
- Inference prices are hypothetical, and baseline router inference overhead is excluded.

## 8. References

- Allesiardo, Féraud, and Bouneffouf (2014). A Neural Networks Committee for the Contextual Bandit Problem.
- Datasets: Forest Cover Type, GSM8K, HumanEval, MBPP, and TriviaQA.
- Models: Qwen2.5-Math-1.5B-Instruct, Qwen2.5-Coder-1.5B-Instruct, Gemma-2-2B-it, and Qwen3-4B-Instruct-2507.

Full references and experimental details are provided in [paper.pdf](paper.pdf).

Original project repository: https://github.com/ethankim13/neuralbandit_deeplearning