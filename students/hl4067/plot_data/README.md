# Portable plot inputs

These files contain summaries extracted from completed experiment caches. They do not contain simulated replacement results or digitized values from figures. NB3 is not included in this snapshot.

Run from the repository root:

```bash
python plot_paper_figures.py
```

This writes all three paper figures as PNG and PDF to `figures/`, without loading the dataset or running experiments. Choose `--output-dir PATH` to use another destination. Existing same-name images in the destination are replaced.

- `online_blocks.npz`: `block_rewards` has shape `(3, 2, 4, 10, 100)`, with axes setting, neural update, selector, evaluation seed, and nonoverlapping 10,000-round block. Labels and seeds are stored in the same archive. Each of the 240 runs has one million observed binary rewards. The renderer calculates the mean and sample SD across the ten seeds, using `ddof=1`; bands are not confidence intervals.
- `reproduction.npz`: the stationary and abrupt seed-0 runs each retain 250 block means, probability timestamps, the complete recorded 15-model probability history, and change markers. Each underlying run has 2.5 million rounds. These are individual trajectories, not seed averages.
- `mechanism_runs.csv`: observed overall and post-change rewards for three selectors and twenty seeds, copied numerically from the mechanism run summary.
- `manifest.json`: axis definitions and SHA-256 checksums for the portable inputs and the 244 underlying source files (242 NPZ caches and two CSV tables). Source paths are relative to the original `results/` directory.

All NPZ files can be loaded with `numpy.load(path, allow_pickle=False)`. Raw reward vectors, network weights, and data points are intentionally excluded; these summaries can redraw the figures, but cannot reconstruct the full training trajectories. The repository experiment code generates those trajectories.

To rebuild these summaries after completing the baseline experiments:

```bash
python plot_paper_figures.py --export-from /path/to/results
```

This reads the full raw results, validates the expected 240 evaluation runs, computes block means, and replaces the portable input files. It never modifies the raw experiment caches. Keep the frozen experiment code and the experiment protocol alongside any newly generated inputs.
