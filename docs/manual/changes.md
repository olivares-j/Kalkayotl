# Changes

## Unreleased

- The initialisation is stored in `Initialization.npz` (a few MB) instead of `Initialization.pkl`, which reached several GB because PyMC kept the full history of the tracker in it. It keeps the loss history and a float32 history of the mean and standard deviation (about 2000 iterations of each fit), and is independent of the PyMC version. Existing `Initialization.pkl` files are converted on first use and removed.
- `init_refine` now defaults to `False`: an existing initialisation is used as it is, and refined only with `init_refine=True`. It used to fail when no initialisation existed.
- `Initialization.png` shows the history of all the fits, with the start of each refinement marked.
- All outputs are written to a temporary file and renamed when complete, so interrupted runs never leave truncated files. Unreadable outputs are renamed to `*.unreadable` and made again.
- The SVGD initialisation (`init_method="svgd"`) now works (it stopped because SVGD records no loss history).
- The degrees of freedom of the Student-t priors are truncated at ν ≥ 0.1: `nu` of the `"StudentT"` prior (hyper-parameter `min`) and, in the age model, those of the Student-t `kappa` (`nu_min`). For ν → 0 the prior-predictive draws divided by zero (an intermittent `ZeroDivisionError` with the numba backend, infinite values with the C backend). This is a small change of the model: age models with a Student-t `kappa` and `"StudentT"` models must be rerun, or their existing outputs reused with `on_mismatch="warn"`.
- The prior predictive is redrawn in chunks when a draw fails, and its seed is recorded (`prior_sampling` in `Run_configuration.json`).
- Corrected the references and the explanation of the DR4 corrections. The angular covariance of the parallax systematics is that of Lindegren et al. (2026, Appendix E); no covariance of the proper-motion systematics has been published for DR4, and `pm_cov_scale` is derived from Table 12 of Hernández et al. (2026). The only published DR4 inflation factor is 1.07 for the parallaxes (the value 1.3 for the proper motions had no source). 
- DR4: `sigma_Z` now defaults to 0 (it was 0.0016 mas), because Lindegren et al. (2026, Sect. 6.3) state that the uncertainty of the bias function is already contained in the covariance of their Appendix E. This changes the parallax covariance: DR4 runs made before must be rerun, or their outputs reused with `on_mismatch="warn"` (or `release_args={"sigma_Z": 0.0016}` to reproduce them).
- Mixture models: `Sources_statistics.csv` gives the statistics of the responsibility of each component for each source (`prob_<component>`, with the same rows as the coordinates; the `mean` row is the membership probability) and `label_frac`. The weights are now included in the classification (`use_prior=True`, new argument of `save_statistics`; before they were replaced by equal ones), and the label is the component of highest membership probability (before, the most frequent per-draw label). New optional `min_prob` threshold ("uncertain" label). The classification is vectorised (seconds instead of hours for all the draws), `n_samples` takes an evenly spaced subset of all the chains (before, the last draws of the last chain), and `plot_model` classifies with all the draws. 1D mixture models can be classified again (the previous loop failed with NumPy 2). Existing labels can change when `save_statistics` is rerun.
- `run(init_learning_rate=...)`: learning rate of the variational fits (initialisation and the refits of a variational `nuts_sampler`); None keeps PyMC's default.
- `pyproject.toml`: the license is the SPDX expression `GPL-3.0-or-later` (setuptools ≥ 77), as setuptools will require from February 2027.
- Experimental: warm start of a new initialisation, `run(init_start="pathfinder"|"advi", init_start_kwargs=...)`: the full-rank (or mean-field) ADVI approximation starts from the mean, and optionally the spread, of a Pathfinder or a short mean-field ADVI fit. Recorded under `run.initialization.warm_start`. Being benchmarked (`Example/benchmark_warm_start_HR24.py`).
- Experimental: `nuts_sampler="pathfinder"` draws the posterior from Pathfinder approximations (Zhang et al. 2022; needs `pymc-extras`, e.g. 0.19.0 with PyMC 6.5.1, or 0.17.0 with PyMC 6.4.0), one independent fit per chain, and records the Pareto k of each fit in `Run_configuration.json`. In the first tests (β Pic and σ Ori FGMM) it was fast but wrong (Pareto k 10–20; wrong weights and scales), so it is not recommended for results. Kalkayotl also tested correctly with PyMC 6.5.1, PyTensor 3.4.1 and ArviZ 1.4.0.
- `Chains.nc` and `Prior.nc` that lack some of the model's variables (written in part, e.g. when the disk filled up) are renamed to `*.unreadable` and made again.

## 2.3.0

- Runs on PyMC ≥ 6.4 and ArviZ ≥ 1.3, and requires Python 3.12 to 3.14. Use version 2.2 (branch `v2.0`) for PyMC 5 and ArviZ 0.x. The models are unchanged.
- The output files keep their names and formats: the chains, prior and observed data are netCDF files written by xarray's DataTree, and the statistics CSV files keep the ArviZ 0.x columns, unrounded.
- The trace and prior-check plots use ArviZ's `plot_trace_dist` and `plot_prior_posterior`, so their look changes. `plot_chains` ignores the arguments `lines`, `legend`, `plot_kwargs`, `hist_kwargs` and `trace_kwargs`, which have no ArviZ 1 equivalent.
- Every run records its configuration in `Run_configuration.json`, and reused outputs are checked against it (see {doc}`configuration`).
- NumPyro, the default NUTS sampler, is a required dependency.

## 2.2.0

- Gaia DR3 and DR4 corrections applied by `load_data` (see {doc}`data`). The constant `zero_points` move from `Inference()` to `load_data`.
- Statistics of the linear velocity field: expansion, rotation and shear (see {doc}`outputs`).
- The workaround for the PyMC `CholeskyCovPacked` error is applied automatically; PyMC no longer needs to be patched.

## 2.0

- 3D and 6D modelling of stellar systems (Olivares et al. 2025).

## 1.0

- 1D distance inference (Olivares et al. 2020).
