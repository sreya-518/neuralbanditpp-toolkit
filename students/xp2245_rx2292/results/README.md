# Results

The final tables and figures used in the paper, produced by `notebooks/04_analysis.ipynb`.

| File | Content |
|---|---|
| `table1a_reproduction_stationary` | Reproduction vs the paper, stationary (6 methods) |
| `table1b_reproduction_drift` | Reproduction, non-stationary |
| `table2_optimization_stationary` | Optimizer variants, stationary |
| `table3_optimization_drift` | Optimizer variants, drift |
| `table4a/4b_paired_*` | Change vs the SGD baseline, seed by seed |
| `table5_cost` | Training time per run |
| `table6_spike_fixes`, `table6b_step_sizes` | Mechanism: exploration-round gradient spikes |
| `table7_per_drift` | Accuracy dip and recovery after each drift |
| `table8a/8b_checkpoints_*` | Cumulative regret at fixed rounds |
| `fig1_reproduction_regret.png` | Reproduced Figure 1 of the paper |
| `fig_optimization_stationary.png`, `fig_optimization_drift.png` | Accuracy and regret curves of the optimizer variants |
| `fig4_step_sizes.png` | Step sizes and near-zero gradients |

Each table is saved as `.csv` and as `.tex` (booktabs, for the ACM template).

`runs/` (not in git) holds the raw per-round results, one file per run: `runs/<setting>/<method>/seed_<seed>_<rounds>.npz`. Get them from the GitHub release (`neuralbandit_runs.zip`) to regenerate everything with `04_analysis.ipynb` without retraining.
