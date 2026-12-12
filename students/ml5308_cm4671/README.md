# Mutian Li (ml5308) and Chenchen Ma (cm4671): Neural Bandit++ extension

**Course:** Deep Learning for Data Science

**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary

We reproduce NeuralBandit on Forest Covertype and propose LLM + LinUCB for news topic selection under bandit feedback. The extension starts with topic scores from a frozen language model and uses feedback to learn when to adjust those scores and which topics to explore. On AG News, it outperforms LinUCB and the NeuralBandit2 baseline, while the frozen LLM-only policy achieves the highest accuracy.

## 2. What I changed vs. NeuralBandit

We introduce a separate policy for text contexts. Frozen Qwen2.5-0.5B-Instruct assigns a score to each topic using one Yes/No question per topic. LLM + LinUCB ranks each action by its Qwen score plus a learned linear correction (weight 0.5) and a LinUCB uncertainty bonus (exploration coefficient 0.5). The linear learner uses 128 L2-normalized hashed text features and an intercept. After each choice, it updates only that action using the observed reward minus its frozen score as the residual target.

- [Colab Python export](extension/01_ag_news_llm_scoring.py) and the [AG News Colab notebook](https://colab.research.google.com/drive/1R3QpJVuAMTVEzKL5VnzI0n7NPnf8gkoS) contain Qwen scoring, residual learning, baselines and evaluation.
- [`reproduction/`](reproduction/) contains the independent Covertype implementation: `neuralbandit_gcp.py` for NB1, NB2, NB3 and Random, `neuralbandit_baselines.py` for Banditron, LinUCB and CTS, `neuralbandit_diagnostics.py` for diagnostics, and `plot_reproduction.py` for figures.

## 3. Why I expected it to help

NeuralBandit learns from the rewards it receives after deployment. A pretrained language model can supply useful scores for text actions before the first reward. LinUCB uses uncertainty to guide exploration, and residual learning lets observed rewards correct the prior when it is systematically too high or too low.

## 4. Setup and how to run my code

Use Python 3.10 or newer. From the project directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

AG News main result (7,600 articles)

From the project directory, run:

```bash
python extension/run_ag_news.py
```

In Colab, select a CPU runtime, open the project directory with `%cd`, and run `!python extension/run_ag_news.py` after installing the dependencies. The runner uses the [included Qwen score cache](extension/ag_news_qwen25_05b_yesno_test_full_n7600.csv) and loads the AG News test split from Hugging Face. It writes per-round rewards, a summary CSV with sample standard deviations, and the cumulative accuracy PDF to `ag_news_results/`. Use `--output-dir` to select a different destination.

The experiment uses article-order seeds 101–105 and bandit seed 42. CPU runtime depends on the machine and dataset download. To regenerate the Qwen scores, use the linked Colab notebook with a GPU, mount Google Drive, set `project_dir` and `score_dir`, and run the model setup, Yes/No scorer and the `7,600` scoring section. Pass `--scores` to evaluate a regenerated cache.

Forest Covertype reproduction (Bash, from the project directory)

```bash
cd reproduction
ROUNDS=2500000 SEED_COUNT=10 WORKERS=32 python neuralbandit_gcp.py
ROUNDS=2500000 SEED_COUNT=10 python neuralbandit_baselines.py
ROUNDS=100000 SEED_COUNT=3 python neuralbandit_diagnostics.py
python plot_reproduction.py
```

On PowerShell, set environment variables separately, for example `$env:ROUNDS = "2500000"`. The main experiments use seeds 42–51, and the diagnostics use 42–44. The full reproduction takes many hours on a laptop. We used Google Cloud machines with 32 vCPUs for neural runs and 64 vCPUs for baselines and diagnostics.

## 5. Data

- AG News: each article is a context. The four actions are World, Sports, Business and Sci/Tech. The environment returns 1 for a correct choice and 0 otherwise, and the policy receives only the selected action's reward. We used 100 articles for development, evaluated separately on 1,000 articles excluding that pilot, and then evaluated the full 7,600-article test split.
- Forest Covertype: 581,012 observations, with ten continuous variables binned and one-hot encoded and 44 binary features, yielding 94 input features. The seven actions are the cover types. The reward is 1 for choosing the currently rewarded class and 0 otherwise. In the drift setting, the rewarded class rotates every 500,000 rounds.

## 6. Results

AG News results on the full test split. Accuracy is the mean observed reward, expressed as a percentage.

| Method | Overall accuracy (mean ± sample SD, %) | Min–max across five orders (%) | Last 1,000 rounds (%) |
|---|---:|---:|---:|
| NeuralBandit2 (NB2) | 24.74 ± 0.29 | 24.37–25.04 | 23.86 |
| LinUCB | 51.67 ± 0.35 | 51.24–52.18 | 54.82 |
| LLM-only | 82.51 ± 0.00 | 82.51–82.51 | 82.38 |
| LLM + LinUCB (ours) | 73.75 ± 0.29 | 73.29–74.09 | 75.66 |

Sample standard deviations use the five article orders in the [per-round rewards CSV](extension/ag_news_7600_five_shuffles_round_rewards.csv). The original [cumulative accuracy PDF](extension/ag_news_7600_cumulative_accuracy.pdf) is also included.

![Mean cumulative accuracy on AG News across five article orders, with min–max bands](extension/ag_news_accuracy.png)

LLM + LinUCB finishes 22.1 percentage points above LinUCB. The frozen LLM-only policy finishes 8.7 points above the extension. The 1,000-article evaluation that excludes the pilot shows the same ordering.

On Covertype, the stationary late-window accuracies for Banditron, CTS and LinUCB were 56.33%, 71.87% and 72.04%. Our NB2 and NB3 reached 63.57% and 39.98%, compared with the published 76% and 73%. See the [Covertype summary](reproduction/reproduction_figures/reproduction_summary.csv) and [regret curves](reproduction/reproduction_figures/reproduction_regret.png) for the reproduction results.

## 7. Limitations

- On stationary AG News, online correction and exploration together lowered accuracy relative to the frozen LLM. A large uncertainty bonus can override small gaps between the LLM's top scores.
- We tested one frozen LLM and one text representation. We used classification rewards on a stationary stream. Performance under drift or with real user feedback remains open.
- Five shuffles reuse the same articles, so the ranges quantify sensitivity to order. The full test split includes the development pilot. The ablations used 100 articles and did not include exploration with zero correction weight.
- The Covertype reproduction is partial. The reasons for the NB2 and NB3 gaps remain unresolved.

## 8. References

- Allesiardo, Féraud & Bouneffouf (2014). A Neural Networks Committee for the Contextual Bandit Problem. [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)
- Li, Chu, Langford & Schapire (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW.
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [AG News dataset](https://huggingface.co/datasets/fancyzhx/ag_news)
- [UCI Forest Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype)
