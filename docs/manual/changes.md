# Changes

## Unreleased

- The initialisation is stored in `Initialization.npz` (a few MB) instead of `Initialization.pkl`, which reached several GB because PyMC kept the full history of the tracker in it. It keeps the loss history and a float32 history of the mean and standard deviation (about 2000 iterations of each fit), and is independent of the PyMC version. Existing `Initialization.pkl` files are converted on first use and removed.
- `init_refine` now defaults to `False`: an existing initialisation is used as it is, and refined only with `init_refine=True`. It used to fail when no initialisation existed.
- `Initialization.png` shows the history of all the fits, with the start of each refinement marked.
- All outputs are written to a temporary file and renamed when complete, so interrupted runs never leave truncated files. Unreadable outputs are renamed to `*.unreadable` and made again.
- The SVGD initialisation (`init_method="svgd"`) now works (it stopped because SVGD records no loss history).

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
