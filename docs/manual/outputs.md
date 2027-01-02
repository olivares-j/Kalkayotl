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
: `Sources_statistics.csv`, statistics of the position (and velocity) and distance of each source, and, in mixture models, its group (component) and membership probabilities (see below); `Cluster_statistics.csv`, statistics of the population parameters; `Sources_probabilities.csv`, the responsibilities of each component for each source and posterior draw, for mixture models with `save_probabilities=True`; and, for 6D models with `kappa`, `Lindegren_velocity_statistics.csv` (velocity-field parameters in the notation of Lindegren et al. 2000) and `Linear_velocity_field_statistics.csv` (expansion, rotation and shear vectors, see below).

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

The full tensor is also in `Cluster_statistics.csv` (rows `6D::T[X, X]`, `6D::T[X, Y]`, ..., in km s⁻¹ pc⁻¹), and its prior and posterior are compared in `Prior_check.pdf`.

The decomposition is done by {py:meth}`~kalkayotl.inference.Inference.linear_velocity_field`.

## Mixture models

In mixture models (`"GMM"`, `"FGMM"`) the components are not identifiable: with NUTS, components A and B can be first and second in one chain and second and first in another. Statistics computed from the mixed chains are then wrong. Compute them from a single chain, e.g. `save_statistics(chains=[0])`. With the variational samplers (`nuts_sampler="advi"`, `"fullrank_advi"` or `"svgd"`) every chain continues the same approximation, so the labels do not switch between chains.

### Membership probabilities

For every posterior draw, the responsibility of component $k$ for source $i$ is

$$
r_{ik} = \frac{w_k\,\mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_j w_j\,\mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)},
$$

computed from the latent values $\mathbf{x}_i$ of the source and the weights, locations and covariances of the components in that draw. {py:meth}`~kalkayotl.inference.Inference.save_statistics` adds to `Sources_statistics.csv`:

- `prob_<component>`: the statistics of $r_{ik}$ over the draws, in the same rows as the coordinates (`mean`, `sd`, HDIs, MCSE, ESS, $\hat{R}$, `mode`). The `mean` row is the membership probability. Since $r_{ik}$ is bounded and often piles up near 0 or 1, its HDI describes it better than its `sd`;
- `label` (and its index `group`): the component of highest membership probability;
- `label_frac`: the fraction of draws in which that component has the highest responsibility.

`group`, `label` and `label_frac` are one value per source, repeated in every row.

By default all the draws of all the chains are used; `n_samples` takes an evenly spaced subset of them. `use_prior=False` replaces the weights by equal ones (the behaviour of earlier versions). `min_prob` (default: none) labels as `"uncertain"` (group −1, grey in the plots) the sources whose highest membership probability is below it.

The probabilities are only as good as the model. A source that no component explains (e.g. a radial velocity far from that of the group, when the field component is narrow in velocity) has its latent values pulled into the nearest component, and its probability stays high. A field component broad enough to explain such sources is needed for the probabilities to flag them.
