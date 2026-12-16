# Outputs

All the outputs are written to the output directory (`dir_out` of {py:class}`~kalkayotl.inference.Inference`).

## Files

Every step updates `Run_configuration.json`, the record of the run: versions, arguments, data, corrections, prior and sampler settings (see {doc}`configuration`). The other files are written by these methods:

{py:meth}`~kalkayotl.inference.Inference.load_data`
: `Identifiers.csv`, the identifiers of the sources used, in the order of the model; `Observations.nc`, the observed data after the corrections.

{py:meth}`~kalkayotl.inference.Inference.run`
: `Initialization.npz`, the variational approximation used to initialise the chains and the history of its fit, and `Initialization.png`, the plot of that history; `Chains.nc`, the posterior samples; `Prior.nc`, the prior predictive samples (with `prior_predictive=True`).

{py:meth}`~kalkayotl.inference.Inference.plot_chains`
: `Traces.pdf`, trace plots of the population parameters (and of chosen sources).

{py:meth}`~kalkayotl.inference.Inference.plot_prior_check`
: `Prior_check.pdf`, prior and posterior distributions of the population parameters.

{py:meth}`~kalkayotl.inference.Inference.plot_model`
: `Model.pdf`, projections of the sources and of the posterior (and prior) model.

{py:meth}`~kalkayotl.inference.Inference.save_statistics`
: `Sources_statistics.csv`, statistics of the position (and velocity) and distance of each source, and its group (component) in mixture models; `Cluster_statistics.csv`, statistics of the population parameters; `Sources_probabilities.csv`, membership probabilities of each source to each component, for mixture models with `save_probabilities=True`; and, for 6D models with `kappa`, `Lindegren_velocity_statistics.csv` (velocity-field parameters in the notation of Lindegren et al. 2000) and `Linear_velocity_field_statistics.csv` (expansion, rotation and shear vectors, see below).

{py:meth}`~kalkayotl.inference.Inference.save_samples`
: `Samples.h5`, the posterior samples, in the groups `Cluster` (population parameters) and `Sources` (one data set per source).

The chains and prior can be read with `xarray.open_datatree` or with ArviZ.

## Statistics files

The statistics files have one row per parameter and the columns

`mean, sd, hdi_2.5%, hdi_97.5%, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat`

(with `stat_focus="median"`, ArviZ's median-based statistics replace the mean and the standard deviation). The HDI columns follow the `hdi_prob` of {py:meth}`~kalkayotl.inference.Inference.save_statistics`, e.g. `hdi_2.5%` and `hdi_97.5%` for 0.95. The values are not rounded, except in `Cluster_statistics.csv` (five decimals).

## Linear velocity field

6D models with a velocity field (parameter `kappa`) write `Linear_velocity_field_statistics.csv`. From the posterior samples of the velocity gradient tensor $T$, with $\mathbf{v} = \mathbf{v}_0 + T\,\mathbf{r}$ and $T_{ij} = \partial v_i/\partial r_j$, it gives, in m s⁻¹ pc⁻¹:

- the expansion (positive) or contraction rates along each axis, $\boldsymbol{\kappa} = (T_{xx}, T_{yy}, T_{zz})$, and their mean $\mathrm{tr}(T)/3$;
- the rotation vector, half the curl of the velocity field, $\boldsymbol{\omega} = \tfrac{1}{2}\nabla\times\mathbf{v}$:

  $$\omega_x = \tfrac{1}{2}(T_{zy} - T_{yz}),\quad \omega_y = \tfrac{1}{2}(T_{xz} - T_{zx}),\quad \omega_z = \tfrac{1}{2}(T_{yx} - T_{xy}),$$

  and its norm $|\boldsymbol{\omega}|$;
- the shear vector, made of the symmetric off-diagonal terms:

  $$\gamma_x = \tfrac{1}{2}(T_{zy} + T_{yz}),\quad \gamma_y = \tfrac{1}{2}(T_{xz} + T_{zx}),\quad \gamma_z = \tfrac{1}{2}(T_{yx} + T_{xy}),$$

  and its norm $|\boldsymbol{\gamma}|$.

The decomposition is done by {py:meth}`~kalkayotl.inference.Inference.linear_velocity_field`.

## Mixture models

In mixture models (`"GMM"`, `"FGMM"`) the components are not identifiable: components A and B can be first and second in one chain and second and first in another. Statistics computed from the mixed chains are then wrong. Compute them from a single chain, e.g. `save_statistics(chains=[0])`.
