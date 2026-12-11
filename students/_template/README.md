# Erol Ayik (eea2149): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
I extend NeuralBandit from classifying Forest Cover data to choosing which of 198 tools an LLM agent should call for a user request, using Qwen2.5-1.5B embeddings of the request as the context. I test whether fine tuning the LLM online with LoRA using only the bandit's feedback of yes or no will improve tool selection enough to justify the additional computational cost. I compare this approach against frozen LLM embeddings and with LinUCB, which is another exploration strategy, as well as testing these models under a drift setting where 40 new tools appear half way through the stream. 

## 2. What I changed vs. NeuralBandit
- **Input features:** NeuralBandit uses 94 features from the Forest Cover dataset. I instead turn each user request from the ToolE dataset to into a 1,536 degree embedding from the Qwen2.5-1.5B language model. 
- **Architecture:** Instead of one small MLP per action, a single shared head scores all 198 tools simultaneously. I added biases and initialized the
output bias to −log(K−1), so that initial reward estimates are near 1/K and the head doesn't saturate.
I used a single fixed configuration instead of the EXP3 committee over 15 configurations.
- **Representation learning (main extension):** The LLM encoder itself can be adapted online with LoRA (r = 8, α = 16), trained from the same bandit loss as the head, updated every 4 steps, and additionally an experiment testing updating weights only after a 10k round head warm up.
- **Update rule:** The same importance-weighted squared error on the chosen action, but optimized withAdam on mini-batches of 4 interactions instead of SGD after a single example.
- **Exploration:** ε-greedy is kept (γ = 0.05) following a grid search. I add LinUCB on PCA-128 features of the same frozen embeddings as a baseline.
- **Non-stationarity:** In introduce a new drift experiment: 40 tools are unavailable until round 50k and then appear (unavailable arms are masked).


## 3. Why I expected it to help
- **Frozen LLM embeddings:** Frozen LLM embeddings are not naturally suited for the tool selection task. Qwen2.5's embeddings capture general
  meaning rather tha which tool a request needs. Two requests that need different tools might look substantially
  similar to a frozen model. If the model could adjust its embeddings based on feedback, it should have a better ability to separate tools.
- **LoRA's low computational cost:** Fine-tuning a 1.5B-parameter model online is computationally expensive, but LoRA
  (Hu et al., 2022) trains only a small number of extra weights (about 1M here) while keeping the
  original model fixed. This seemed to be a practical way to let the representation learn during the
  bandit run.
- **Alignment with NeuralBandit's main idea.** NeuralBandit (Allesiardo et al., 2014) uses neural networks so
  the model can keep adapting as data changes. Adapting the LLM itself takes this one step further:
  not just the decision layer, but also the features, can change over time. I thought this to be especially
  relevant under the drift experiment, with new tools appearing and the model must learn the nature of their corresponding prompts.
- **Supervised learning showed there was room to improve.** With full labels, LoRA raised accuracy
  from 81.8% to 85.7%, so better representations do exist. The question was whether bandit feedback
  is enough to find them.

## 4. Setup and how to run my code
- Python version and dependencies: see `requirements.txt` (Python 3.10 or newer). A GPU is needed.
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces your main result):
  ```bash
  python run_toole.py
  ```
  This downloads the data (ToolE) and the model (Qwen2.5-1.5B), runs all the experiments from the
  paper, and saves the results in `results/runs/`. Then, to make the figures and tables:
  ```bash
  python make_paper_figures.py --runs results/runs --out figures
  ```
  To check just the main result (LinUCB 33.1% vs. ε-greedy 12.5%) in about 15 minutes:
  ```bash
  python run_toole.py --exp frozen linucb
  ```
- Random seed(s) used: 42, 0, 1 and 2 for all bandit runs (results are averaged over these 4).
  The train/test split uses seed 42.
- Approximate run time (on one A100 GPU):
  - Main result only (`--exp frozen linucb`): about 15 minutes
  - Everything (`python run_toole.py`): about 10–12 hours, mostly the LoRA runs (about 30–40 minutes each)
  - Quick test (`--quick`): about 10 minutes

## 5. Data
**ToolE** from the MetaTool benchmark (extension, 20,602 user requests)
- **Context:** the user request, embedded with Qwen2.5-1.5B (1,536-d)
- **Actions:** the 198 tools with at least 40 requests each
- **Reward:** 1 if the chosen tool is the correct one, 0 otherwise
- Split 80/20 into training requests (used as the bandit stream) and held-out requests (used to measure accuracy)

In both cases, the model only sees the reward for the action it chose, never the correct answer.

## 6. Results

ToolE, 198 tools, 100k rounds, 4 seeds (42, 0, 1, 2). Held-out accuracy is the greedy policy's
accuracy on held-out requests; regret counts mistakes; new-tool accuracy is measured after 40 new
tools appear at round 50k.

| Method | Metric | Mean ± std over seeds |
|---|---|---|
| NeuralBandit (baseline): frozen LLM + ε-greedy | Held-out accuracy (%) | 12.5 ± 2.8 |
| | Cumulative regret (×10³) | 91.2 ± 1.7 |
| | New-tool accuracy (%) | 7.2 ± 5.7 |
| Neural Bandit++: online LoRA + ε-greedy | Held-out accuracy (%) | 12.8 ± 3.2 |
| | Cumulative regret (×10³) | 90.9 ± 2.9 |
| | New-tool accuracy (%) | 6.3 ± 8.0 |
| Neural Bandit++: LoRA with warm-up + ε-greedy | Held-out accuracy (%) | 13.1 ± 3.7 |
| | Cumulative regret (×10³) | 91.4 ± 3.4 |
| | New-tool accuracy (%) | 7.5 ± 4.8 |
| LinUCB (frozen LLM) | Held-out accuracy (%) | **33.1 ± 1.1** |
| | Cumulative regret (×10³) | **74.0 ± 0.9** |
| | New-tool accuracy (%) | **20.2 ± 1.7** |

LoRA costs about 35× more compute per round (19.7 vs. 0.56 ms) and 5.6 GB of GPU memory.

![Held-out accuracy over 100k rounds](figures/fig_stationary_acc.png)

The plot shows held-out accuracy over 100k rounds. Both LoRA versions stay at the same level as the
frozen baseline, so adapting the LLM online did not help, while LinUCB, which explores more
intelligently, reaches almost three times their accuracy.

## 7. Limitations
Where does your method fail, or what did you not test? Be specific.

## 8. References
Papers, code or tutorials you used.
