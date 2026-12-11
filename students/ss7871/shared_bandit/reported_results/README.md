# Reported experiment summaries

The CSV files contain compact aggregate results, not datasets or trained checkpoints. Re-run commands in the project READMEs to generate the underlying per-decision data.

## Fixed held-out locations

`holdout/` contains `summary.csv`, per-seed results, paired seed differences, and `protocol.json`. The five seeds 13--17 use one 80/20 split of Covertype (split seed 2026) and two million training decisions. Both methods use action exploration .005, configuration exploration .1 and a neural update-weight cap of 100. Test accuracy exactly averages the frozen stochastic policy's action probabilities; no model parameters change on test locations. Drift testing uses the label mapping after three shifts.

The earlier experiments used the entire dataset for architecture/cap decisions, including locations later assigned to test. The new evaluation prevents direct gradient training on test locations within each held-out run, but is not a pristine independent model-selection test. One split and five random seeds do not establish robustness across splits or datasets. Paired t intervals summarize run-to-run differences conditional on this split and are exploratory.

## Repeated-stream experiments

`stream/original_methods_summary.csv` contains the earlier ten-seed uncapped reproduction with two million decisions per run. `cap_ablation_summary.csv` compares capped/uncapped independent methods and the shared linear head on seeds 13--17. `nonlinear_head_summary.csv` compares the capped nonlinear head, capped linear head, and capped independent committee on those five seeds. `nonlinear_head_accuracy.png` plots trailing 100,000-decision accuracy; vertical lines are label shifts. `tuning_summary.csv` reports the exploration/cap tuning grid on seeds 10--12. These repeated-stream experiments fit input bins on the full dataset and repeat locations; they do not measure held-out accuracy.

`resources.csv` records a single order of the CPU benchmark: warmed Numba, five runs of 200,000 stationary decisions, one worker, cap 100. Padded weight array bytes use the actual array shapes and float64 dtype. Sampled working set includes Python, libraries, data, and the algorithm; timing includes decision-making and updates, not inference alone. Results depend on hardware and machine load. The nonlinear variant was benchmarked only in this one order.
