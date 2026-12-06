# Completed NB3 plotting inputs

`nb3_blocks.npz` contains the observed 10,000-round reward means for all 60 runs in the supplementary IPW comparison: two settings, three methods, and ten matched seeds. Its array shape is `(2, 3, 10, 100)` with axes setting, method, seed, and block. The setting/method labels and seeds are stored in the archive. Load with `numpy.load(path, allow_pickle=False)`.

`nb3_manifest.json` records these axes, the portable input checksum, and SHA-256 checksums for all 60 underlying reward caches and their run-summary table. Source paths are relative to the original `results/` directory. The arrays are computed from completed experiments; they are not synthetic data or digitized curves.

From the repository root:

```bash
python plot_nb3_figure.py
```

This recalculates means and sample standard deviations (`ddof=1`) across seeds and saves `figures/nb3_comparison.png` and `.pdf`. Shading represents one sample SD, not a confidence interval. The abrupt marker follows 500,000 completed rounds. Existing same-name figure outputs are replaced; no models train and no dataset downloads.

Rebuild the portable inputs from the complete raw results with:

```bash
python plot_nb3_figure.py --export-from-results /absolute/path/to/results
```

These block means reproduce the comparison figure but cannot reconstruct every per-round reward. Seed-level outcome metrics and bootstrap intervals are retained separately in `reported_results/nb3_comparison/`.
