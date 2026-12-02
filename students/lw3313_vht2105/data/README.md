Optional local copies of the datasets.

- `covtype.data.gz` (Forest Cover Type, UCI). If absent, the code downloads it
  automatically with `sklearn.datasets.fetch_covtype()`.
- `routerbench_0shot.pkl` (RouterBench, Hugging Face `withmartian/routerbench`),
  needed for the LLM-routing experiments.
