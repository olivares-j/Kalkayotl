# Kalkayotl
<a href="https://ascl.net/2011.003"><img src="https://img.shields.io/badge/ascl-2011.003-blue.svg?colorB=262255" alt="ascl:2011.003" /></a>

Kalkayotl is a Bayesian inference code that samples the joint posterior distribution of the parameters of a stellar system (star-forming region, association or open cluster) and of the individual positions and velocities of its stars, in 1D, 3D or 6D, from Gaia data.

The **manual** is [`docs/Kalkayotl_manual.pdf`](docs/Kalkayotl_manual.pdf). It explains how to install and run the code, the input data and the Gaia data-release corrections, the models and their priors, the sampling, the outputs and the run configuration, and it includes a reference of the functions generated from their documentation strings (see [Manual](#manual) to rebuild it). The `Example/example.py` file and its comments show a complete run. The prior families and the assumptions behind them are described in the associated papers: [paper I](https://www.aanda.org/articles/aa/pdf/2020/12/aa37846-20.pdf) (1D) and [paper II](https://www.aanda.org/articles/aa/pdf/2025/01/aa48362-23.pdf) (3D and 6D).

## Updates
- **2.4.0**: in the 6D linear velocity field, the priors are set on the rotation (`omega`) and the shear (`gamma`) vectors, optionally with an inferred (hierarchical) scale. The six off-diagonal elements of T, called `omega` until version 2.3, are now `T_off`. The default priors of `kappa`, `omega` and `gamma` are wider. See the *Changes* chapter of the manual before reusing a 2.3 script.
- **2.3.0**: runs on PyMC ≥ 6.4 and ArviZ ≥ 1.3 (see [PyMC 6 and ArviZ 1](#pymc-6-and-arviz-1)), and every run records its configuration (see [Run configuration](#run-configuration)). A manual, with a reference generated from the documentation strings of the code, is in `docs`. The models are unchanged.
- **2.2.0**: Gaia DR3 and DR4 corrections applied by `load_data` (see [Gaia data releases](#gaia-data-releases)), and statistics of the linear velocity field (expansion, rotation and shear; see [Outputs](#outputs)). Gaia DR4 does not publish a covariance model for the proper-motion systematics, so Kalkayotl uses the DR3 one scaled by the DR4/DR3 variance ratio (0.16 by default).
- **2.0**: 3D and 6D modelling of stellar systems.

## Installation

Kalkayotl is meant to run inside its own conda environment, which provides all its dependencies.

1. Get the code from https://github.com/olivares-j/Kalkayotl (fork, clone or download). Branches:
   - `v1.0`: the 1D version;
   - `v2.0`: version 2.2, for PyMC 5 and ArviZ 0.x;
   - `v2.3`: version 2.3, for PyMC ≥ 6.4 and ArviZ ≥ 1.3;
   - `v2.4`: version 2.4, as 2.3 with priors on the rotation and shear of the velocity field.

2. Create a conda environment with the dependencies (Python 3.12 to 3.14; tested with 3.14):

   For CPUs:
   ```
   conda create -n kalkayotl -c conda-forge python=3.14 "pymc>=6.4" "arviz>=1.3" h5py h5netcdf dill numpyro
   ```
   For Nvidia GPUs, ask for the CUDA build of JAX in the same command, so that NumPyro runs on the GPU:
   ```
   conda create -n kalkayotl -c conda-forge -c nvidia python=3.14 "pymc>=6.4" "arviz>=1.3" h5py h5netcdf dill numpyro jax "jaxlib=*=*cuda*" cuda-nvcc
   ```
   NumPyro is required: it is the default NUTS sampler of `run()`. It brings JAX with it.

   Optionally, for the BlackJAX sampler:
   ```
   conda install -n kalkayotl -c conda-forge blackjax
   ```

3. Activate the environment and check that PyMC loads silently:
   ```
   conda activate kalkayotl
   python -c "import pymc"
   ```
   If an error appears, follow the [PyMC](https://www.pymc.io/projects/docs/en/stable/installation.html) installation instructions.

4. Install Kalkayotl from the directory of step 1:
   ```
   pip install -e .
   ```
   The `-e` (editable) option makes the environment use the code in your clone, so a `git pull` or a change of branch takes effect without reinstalling, and the git commit is recorded with every run. Use `pip install .` for a fixed copy. This step also installs `gaiadr3-zeropoint` (Gaia DR3 parallax zero point), which is not on conda-forge.

5. Test the installation:
   ```
   cd Example
   python example.py
   ```
   It infers the source-level and population-level parameters of the β Pictoris moving group from its Gaia DR4 data. The outputs (chains, statistics and plots) are written inside the `Example` folder. If errors appear, check whether they come from Kalkayotl, PyMC or another dependency. For PyMC and the dependencies, follow the instructions on their web pages; for Kalkayotl, open an issue describing the error.

## Manual

The manual is written with [Sphinx](https://www.sphinx-doc.org): the chapters are Markdown files in `docs/manual`, and the reference is generated from the NumPy-style documentation strings of the functions, so editing a docstring updates the manual. To rebuild it (PyMC is not needed for this):

```
pip install -r docs/requirements.txt
cd docs
make html        # web version: _build/html/index.html
make latexpdf    # PDF: _build/latex/kalkayotl.pdf (needs TeX with xelatex)
```

Copy `_build/latex/kalkayotl.pdf` to `docs/Kalkayotl_manual.pdf` to update the copy kept in the repository (`git add -f`, since PDF files are ignored by git).

## Running the code

Whenever you run Kalkayotl, first activate its environment: `conda activate kalkayotl` (or the name you chose at installation).

The easiest way to run the code on your own data is to copy `Example/example.py` and modify it. Instructions are given in its comments, and each step is described in the manual. The sections below summarise the main options; the manual gives the details.

Before running Kalkayotl:

1. Verify that your input file contains the Gaia columns that Kalkayotl needs (see [Gaia data releases](#gaia-data-releases)). You can compare it with the input files of the example.
2. Remove duplicated sources and duplicated identifiers from the input file.
3. Run your script, e.g. `python example.py`.

### Gaia data releases
The data release of the input file is given to `load_data`:
```
kal.load_data(file_data, release="dr4")   # or "dr3", or None (legacy)
```
- `release=None` keeps the previous behaviour: only the constant `zero_points` are subtracted. Passing `zero_points` to `Inference()` still works but is deprecated; pass them to `load_data`.
- `release="dr3"` applies the Lindegren et al. (2021) parallax zero point, the Cantat-Gaudin & Brandt (2021) bright-star proper-motion correction, and the Katz et al. (2023), Blomme et al. (2023) and Babusiaux et al. (2023) radial-velocity corrections. Required columns: `phot_g_mean_mag`, `nu_eff_used_in_astrometry`, `pseudocolour`, `ecl_lat`, `astrometric_params_solved`; for 6D, also `grvs_mag` and `rv_template_teff` for the radial-velocity corrections.
- `release="dr4"` subtracts `tentative_parallax_bias` and uses the angular covariance of the remaining parallax systematics of Lindegren et al. (2026, Appendix E). No covariance of the proper-motion systematics has been published for DR4, so the DR3 one is scaled by the reduction of their variance found by Hernández et al. (2026). Kalkayotl expects the columns of the DR4 **`gaia_source`** table, not those of `all_source_rvs`: `tentative_parallax_bias`, `phot_g_mean_mag` and `ecl_lat`, and for 6D also `grvs_mag`. In `gaia_source` the radial velocities of hot stars that are not valid (Blomme et al. 2026) are already removed, so nothing else is done to them. If the input does carry `rv_template_teff` (i.e. it comes from `all_source_rvs`), those hot-star radial velocities are dropped by default (`release_args={"hot_rv": ...}` changes this).
- Defaults can be changed with `release_args` (see `kalkayotl.Gaia.DEFAULT_ARGS`). For example, the DR4 parallax uncertainties are not inflated by default; the factor 1.07 found by Lindegren et al. (2026) for quasars can be applied with `release_args={"inflation":{"parallax":1.07}}` (no factor has been published for the proper motions). The corrections actually applied are recorded in `Run_configuration.json` (see below).

### Sky uncertainties (`sky_error_factor`)
The sky positions in Gaia are far more precise, in physical units, than the line-of-sight information carried by the parallax. With the published ra and dec uncertainties the NUTS chains can hardly move, so `load_data` multiplies them by `sky_error_factor` (default `1e6`). The same angular precision is a smaller spatial allowance the closer the system is, so nearby systems need a larger factor: the β Pictoris example uses `1e7`.
```
kal.load_data(file_data, release="dr4", sky_error_factor=1.0e7)
```
A default that depends on the distance to the system is planned.

### Outputs
Besides the chains (`Chains.nc`), the prior (`Prior.nc`), the plots and the source and population statistics (`Sources_statistics.csv`, `Cluster_statistics.csv`), 6D models with a linear velocity field (parameters `kappa`, `omega` and `gamma`) write `Linear_velocity_field_statistics.csv`. From the posterior of the velocity gradient tensor T (v = v₀ + T r), it gives, in m s⁻¹ pc⁻¹:
- κ = diag(T), the expansion (positive) or contraction rates along each axis;
- ω = ½ ∇ × v, the rotation vector: ω_x = ½(T_zy − T_yz), ω_y = ½(T_xz − T_zx), ω_z = ½(T_yx − T_xy);
- γ, the shear vector, made of the symmetric off-diagonal terms: γ_x = ½(T_zy + T_yz), γ_y = ½(T_xz + T_zx), γ_z = ½(T_yx + T_xy);

together with the mean expansion rate (the trace of T divided by 3) and the norms of ω and γ.

### Run configuration
Every run writes `Run_configuration.json` in the output directory. It records, in readable form:
- `versions`: Kalkayotl (with its git commit when run from a clone), PyMC, PyTensor, ArviZ and the main dependencies.
- `init`: the arguments of `Inference`.
- `load_data`: the data file (path and SHA-256 checksum), the release, its arguments and the corrections applied (`recipe`).
- `setup`: the prior as `requested` (the arguments as given) and as `resolved` (the values used, after the defaults, the data-driven location and the contents of input files are filled in), with the checksums of any input files and the `statements` printed by `setup` (e.g. `loc [X] ~ Normal(loc=-551.5,scale=20.0) [pc]`).
- `run`: the sampler settings.

A copy is stored in `Chains.nc`, `Prior.nc` and `Initialization.npz`. When `run()` finds these files it compares their configuration with the current one and stops with an error if the data, the corrections or the prior differ. Delete the files (or use a new `dir_out`) to redo them, or pass `run(..., on_mismatch="warn")` to reuse them anyway; the differences are then listed under `mismatch` in the JSON. Outputs from older versions have no stored configuration and are reused with a warning. When only the analysis is redone (`load_data`, `setup`, `load_trace`), the sampler settings are recovered from `Chains.nc`.

### PyMC 6 and ArviZ 1
Since version 2.3.0 Kalkayotl requires PyMC ≥ 6.4 and ArviZ ≥ 1.3; use version 2.2 (branch `v2.0`) for PyMC 5 and ArviZ 0.x. The output files keep their names and formats: the chains, prior and observed data are netCDF files written by xarray's DataTree (read them with `xarray.open_datatree`), and the statistics CSV files keep the ArviZ 0.x columns (`mean, sd, hdi_2.5%, hdi_97.5%, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat`), unrounded. The trace and prior-check plots now use ArviZ's `plot_trace_dist` and `plot_prior_posterior`, so their look changes, and `plot_chains` ignores the arguments `lines`, `legend`, `plot_kwargs`, `hist_kwargs` and `trace_kwargs`, which have no ArviZ 1 equivalent.

## Troubleshooting

The most common problems you may face while running Kalkayotl are:

1. **`RuntimeError: Chain failed.`**
   This is generally caused by a zero derivative in a random variable. In most cases it is solved by running the code again, so that the chains start from other points of parameter space. `Chains.nc` is only written when the sampling finishes, so there is nothing to delete for the chains themselves. The initialisation (`Initialization.npz`), however, is reused: if it diverged, delete it from the output directory, otherwise the next run starts from it. If it had not converged, run again with `init_refine=True` to continue it. Interrupted runs (killed jobs, full disks) can simply be launched again: outputs are written to a temporary file and renamed when complete, and an unreadable file is renamed to `<name>.unreadable` and made again.

2. **Low effective sample size and/or divergences.**
   The first is caused by poor sampling, while divergences are related to numerical issues. Few effective samples give low parameter precision. Many divergences indicate that the posterior is hard to sample, usually because the data are not informative enough to constrain the parameters of a complex model. A few divergences are generally not an issue, but still take a look at the chains.

   Possible solutions:
   * Increase the number of tuning iterations (`tuning_iters`).
   * Increase the `target_accept` parameter of `run()`, from its default 0.6 to 0.9 or 0.95.
   * Constrain the model with more informative hyper-parameters, e.g. the scale prior: `hyper_parameters={"scale":{"loc":[10.,10.,10.,2.,2.,2.],"scl":[5.,5.,5.,1.,1.,1.]}, ...}` (pc and km s⁻¹; the defaults shown are for 6D).
   * Try the two parametrizations, `"central"` and `"non-central"`. The former works better for constraining data sets (i.e. populous and nearby clusters at less than 500 pc).
   * For nearby systems, increase `sky_error_factor` (see [Sky uncertainties](#sky-uncertainties-sky_error_factor)).
   * Fix some parameters, e.g. `parameters={"gamma":5, ...}` in the EFF prior, which gives a Plummer profile.

3. **Execution killed by the system.**
   In stellar systems with a few hundred stars, the `fullrank_advi` initialization method may use too much RAM, and the system kills the process. In such cases pass `init_tracker=False` to `run()`, which skips recording the history of the mean and standard deviation of the parameters. If this still fails, use `init_method="advi"` (the default of `run()`).

Advice: whenever possible, use simpler models.

As noted in the article, the Gaussian Mixture Model is problematic due to its complexity. If you need it, compute the statistics with only one chain. Due to the lack of identifiability the Gaussian components can be interchanged: components A and B can be first and second in one chain and second and first in another. Statistics computed from the mixed chains are then wrong.

**If you face problems during the installation or while running the code, please open an issue instead of sending an e-mail. Your question may help other users.**

Finally, if you have comments, improvements or suggestions, please let me know, and do not forget to cite the v1.0 [paper](http://arxiv.org/abs/2010.00272), the v2.0 [paper](https://arxiv.org/abs/2411.16012) and the [ASCL entry](https://ascl.net/2011.003) if you use the code ;).

Kalkayotl is built on several open-source packages (PyMC, NumPyro, ArviZ, NumPy, SciPy, among others) and methods (NUTS, ADVI); their references are listed in the Citation chapter of the manual.

### Citation
```
@ARTICLE{2020A&A...644A...7O,
       author = {{Olivares}, J. and {Sarro}, L.~M. and {Bouy}, H. and {Miret-Roig}, N. and {Casamiquela}, L. and {Galli}, P.~A.~B. and {Berihuete}, A. and {Tarricq}, Y.},
        title = "{Kalkayotl: A cluster distance inference code}",
      journal = {\aap},
     keywords = {methods: statistical, parallaxes, open clusters and associations: general, stars: distances, virtual observatory tools, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Astrophysics of Galaxies, Astrophysics - Solar and Stellar Astrophysics},
         year = 2020,
        month = dec,
       volume = {644},
          eid = {A7},
        pages = {A7},
          doi = {10.1051/0004-6361/202037846},
archivePrefix = {arXiv},
       eprint = {2010.00272},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2020A&A...644A...7O},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{2025A&A...693A..12O,
       author = {{Olivares}, J. and {Bouy}, H. and {Dorn-Wallenstein}, T.~Z. and {Berihuete}, A.},
        title = "{Kalkayotl 2.0: Bayesian phase-space modelling of star-forming regions, stellar associations, and open clusters}",
      journal = {\aap},
     keywords = {methods: statistical, stars: kinematics and dynamics, open clusters and associations: general, open clusters and associations: individual: {\ensuremath{\beta}} Pictoris, open clusters and associations: individual: Hyades, open clusters and associations: individual: Praesepe, Astrophysics - Astrophysics of Galaxies, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2025,
        month = jan,
       volume = {693},
          eid = {A12},
        pages = {A12},
          doi = {10.1051/0004-6361/202348362},
archivePrefix = {arXiv},
       eprint = {2411.16012},
 primaryClass = {astro-ph.GA},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2025A&A...693A..12O},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```
