# Models and priors

The model is defined by the arguments of {py:class}`~kalkayotl.inference.Inference` (dimension, reference system, sampling space) and of {py:meth}`~kalkayotl.inference.Inference.setup` (prior family, parameters, hyper-parameters and parametrization).

## Dimension, reference system and sampling space

`dimension`
: 1, 3 or 6 (see {doc}`introduction`).

`reference_system`
: `"Galactic"` (default) or `"ICRS"`: the Cartesian frame of the positions and velocities, for 3D and 6D. X, Y and Z are in pc, and U, V and W in km/s.

`sampling_space`
: `"physical"` (default) or `"observed"`. Only the 1D model can be sampled in the parallax space (`"observed"`); 3D and 6D models are always sampled in the physical space. The units of the parameters and hyper-parameters must be those of the chosen space.

## Prior families

The prior family, given to `setup(prior=...)`, is the distribution of the source positions (and velocities) in the population.

| Prior | Dimensions | Description |
|---|---|---|
| `"Gaussian"` | 1, 3, 6 | Multivariate normal. |
| `"StudentT"` | 1, 3, 6 | Multivariate Student's t, with heavier tails; adds the degrees of freedom `nu`. |
| `"GMM"` | 1, 3, 6 | Gaussian mixture of several components. |
| `"FGMM"` | 1, 3, 6 | Gaussian mixture whose last component is a wide "field" component of fixed size (`field_scale`). |
| `"Uniform"` | 1 | Uniform distance distribution. |

The 1D priors of version 1 (`"EDSD"`, `"GGD"`, `"EFF"`, `"King"`) are not available in the current version of the models.

## Parameters and hyper-parameters

`parameters` and `hyper_parameters` are dictionaries with one entry per population parameter:

- in `parameters`, `None` means that the parameter is inferred, and a value means that it is kept fixed at that value. A file name (a `Cluster_statistics.csv` from a previous run) fixes `location`, `scale` or `weights` to the values in that file, read from the column named by `input_statistic` of {py:class}`~kalkayotl.inference.Inference` (default `"mean"`);
- in `hyper_parameters`, `None` means that the default prior is used for that parameter, and a dictionary sets the prior.

The defaults that were actually used are printed by `setup` and recorded under `setup.resolved` in `Run_configuration.json`.

`location`
: Hyper-parameter `{"loc": [...], "scl": [...]}`. Default: a normal prior centred on the mean of the data transformed to the physical space, with standard deviations of 20 pc (positions) and 5 km/s (velocities); in 1D, 20% of the mean distance.

`scale`
: Hyper-parameter `{"loc": [...], "scl": [...], "distribution": ...}`. Default: a Gamma prior with mode at `loc`, by default 10 pc and 2 km/s. The distributions `"Exponential"`, `"TruncatedNormal"` and `"Gamma+Exponential"` are available only for the velocity-field models.

correlations
: Hyper-parameter `eta`: concentration of the LKJ prior on the correlation matrix (default 1).

`weights`
: Hyper-parameter `{"a": [...]}` or `{"n_components": n}`: Dirichlet prior with concentrations `a` (default: ones), for `"GMM"` and `"FGMM"`.

`field_scale`
: Fixed size of the field component of `"FGMM"` (a list with one value per dimension). It has no hyper-parameter.

`nu`
: Hyper-parameter `{"alpha": ..., "beta": ..., "min": ...}`: Gamma prior on the degrees of freedom of `"StudentT"`, by default Gamma(1, 0.1), truncated at ν ≥ `min` (default 0.1). The truncation removes only the region ν < 0.1, where the Student-t is degenerate and its random draws (prior predictive) can divide by zero; below ν = 1 the distribution has no mean, and below ν = 2 no variance.

In 1D, `location` and `scale` are single numbers. In 3D and 6D, `loc` and `scl` are lists with one value per coordinate (X, Y, Z, U, V, W).

Example (6D, from `Example/example.py`):

```python
prior = {"type": "FGMM",
         "parameters": {"location": None,
                        "scale": None,
                        "weights": None,
                        "field_scale": [20., 20., 20., 5., 5., 5.]},
         "hyper_parameters": {"location": None,
                              "scale": None,
                              "weights": {"a": np.array([8, 2])},
                              "eta": None}}

kal.setup(prior=prior["type"],
          parameters=prior["parameters"],
          hyper_parameters=prior["hyper_parameters"],
          parametrization="central")
```

## Velocity models (6D)

The velocity model is chosen by the parameters included in the `parameters` dictionary:

`joint`
: `kappa` is not included. Positions and velocities follow a joint distribution in phase space. Available for all prior families.

`constant`
: Only `kappa` is included. The velocity field expands or contracts at constant rates along each axis.

`linear`
: `kappa` is included with `omega` (rotation), `gamma` (shear) or both. A term that is not included is zero, e.g. `kappa` and `gamma` give a field without rotation. The velocity field is a linear function of the position, $\mathbf{v} = \mathbf{v}_0 + T\,\mathbf{r}$, with expansion/contraction ($\kappa$), rotation ($\omega$) and shear ($\gamma$). Its statistics are written to `Linear_velocity_field_statistics.csv` (see {doc}`outputs`).

The `constant` and `linear` models are available for the `"Gaussian"` and `"StudentT"` priors. Their hyper-parameters:

`kappa`
: Hyper-parameter `{"loc": ..., "scl": ..., "distribution": ..., "parametrization": ...}`. Default: Normal(0, 1) km s⁻¹ pc⁻¹. When the age is inferred, `scl` (default 0.001) is the scale of the Exponential prior of the dispersion of `kappa` around the rate implied by the age. In the age model, `"distribution": "StudentT"` gives heavier tails, so that one axis can depart from the expansion rate implied by the age; its degrees of freedom have a Gamma(2, `beta`) prior (`beta` = 1 by default) truncated at ν ≥ `nu_min` (default 0.1).

`omega` and `gamma`
: The rotation and shear vectors, with the components X, Y, Z defined in {doc}`outputs`. Hyper-parameter `{"loc": ..., "scl": ..., "parametrization": ...}`; `None`, or a missing key, takes the defaults:

  | | `loc` (X, Y, Z) | `scl` | `parametrization` |
  |---|---|---|---|
  | `omega` | 0, 0, −0.0119 | 0.7071 | `"central"` |
  | `gamma` | 0, 0, 0.0153 | 0.7071 | `"central"` |

  in km s⁻¹ pc⁻¹. The locations are those of the local Galactic velocity field, $\omega_z = B$ and $\gamma_z = A$, with the Oort constants $A = 15.3$ and $B = -11.9$ km s⁻¹ kpc⁻¹ of Bovy (2017, MNRAS 468, L63). They assume the Galactic reference system; set `"loc": 0.0` for a prior centred on zero. With `scl` $= 1/\sqrt{2}$ the off-diagonal elements of $T$ have a standard deviation of 1, as those of `kappa`.

`T_off` (legacy)
: The six off-diagonal elements of $T$, `[[T_xy, T_xz, T_yz], [T_yx, T_zx, T_zy]]`, called `omega` until version 2.3. It replaces `omega` and `gamma`, and serves to reproduce older runs. Hyper-parameter: a number, the standard deviation of its Normal prior centred on zero. It has no default (it was 0.1).

The parametrization of `omega` and `gamma` is chosen for each of them, e.g.

```python
"hyper_parameters": {"location": None, "scale": None, "eta": None,
                     "kappa": None,
                     "omega": {"parametrization": "non-central"},
                     "gamma": None}
```

- `"central"`: each component has the prior Normal(`loc`, `scl`), with a fixed scale;
- `"non-central"`: the scale is inferred, $\omega_i = \mathrm{loc}_i + \sigma_\omega z_i$, with $z_i \sim$ Normal(0, 1) and $\sigma_\omega \sim$ Exponential(`scl`), where `scl` is the mean of $\sigma_\omega$. The scale is the variable `omega_sigma` (or `gamma_sigma`). This prior pulls poorly constrained components towards `loc`.

For `omega` and `gamma`, `"non-central"` therefore **changes the prior**. For `kappa` it does not: it only changes how the same prior is sampled. Neither is the `parametrization` argument of `setup`, which refers to the positions and velocities of the sources (next section).

## Kinematic age (6D)

Adding `age` to the parameters of a `linear` (or `constant`) model infers the kinematic age of the system, in Myr. Its hyper-parameter is a dictionary with `loc` and `scl` (Myr) and `distribution`: `"GeneralizedGamma"` (default), `"TruncatedNormal"` or `"SkewNormal"`. It is available for the `"Gaussian"` and `"StudentT"` priors. See `Example/example.py` for two configurations.

## Parametrization

`parametrization` is `"central"` or `"non-central"`. The former works better for constraining data sets (populous and nearby systems, at less than about 500 pc), the latter for distant systems. Mixture models (`"GMM"`, `"FGMM"`) accept only the central parametrization.
