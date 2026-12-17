# Input data

Kalkayotl reads a CSV file with one row per source and the Gaia column names. The file is read by {py:meth}`~kalkayotl.inference.Inference.load_data`, which also applies the corrections of the Gaia data release.

## Columns

The identifier column is `source_id` by default (argument `id_name` of {py:class}`~kalkayotl.inference.Inference`). The identifiers must be unique.

| Dimension | Gaia columns |
|---|---|
| 1D | `ra`, `dec`, `parallax`, `parallax_error` |
| 3D | `ra`, `dec`, `parallax`, `ra_error`, `dec_error`, `parallax_error`, `ra_dec_corr`, `ra_parallax_corr`, `dec_parallax_corr` |
| 6D | the 3D columns plus `pmra`, `pmdec`, `radial_velocity`, their errors, and all the correlations between `ra`, `dec`, `parallax`, `pmra` and `pmdec` |

The data release adds a few columns (see below). Extra columns in the file are ignored.

Sources with a missing value in any of the columns above are dropped, except in 6D for `radial_velocity` and `radial_velocity_error`: the radial velocity may be missing, and Kalkayotl then infers it.

```{note}
For 3D and 6D models in the Galactic reference system, the right ascensions must not straddle 0/360 deg. If the members are on both sides, convert the right ascension to the interval (−180, 180] deg before running Kalkayotl, and make sure there are no sources close to ±180 deg.
```

## Gaia data releases

The data release of the input file is given to `load_data`:

```python
kal.load_data(file_data, release="dr4")   # or "dr3", or None (legacy)
```

The corrections are implemented in the module {doc}`../api/gaia`, which can be imported without PyMC.

### `release=None` (legacy)

Only constant offsets, given with `zero_points`, are subtracted:

```python
zero_points = {"ra": 0., "dec": 0., "parallax": -0.017,
               "pmra": 0., "pmdec": 0., "radial_velocity": 0.}
kal.load_data(file_data, release=None, zero_points=zero_points)
```

Passing `zero_points` to {py:class}`~kalkayotl.inference.Inference` still works but is deprecated; pass them to `load_data`. With `release="dr3"` or `"dr4"` the published recipes replace the constant offsets, and `zero_points` must not be given.

### `release="dr3"`

- Parallax zero point of Lindegren et al. (2021), computed source by source with the `gaiadr3-zeropoint` package. Sources for which it is not defined get the median of the others by default (`release_args={"missing_bias": "median"}`; `"drop"` removes them and `"error"` stops).
- Bright-star (G < 13) proper-motion correction of Cantat-Gaudin & Brandt (2021).
- Radial velocities: offsets of Katz et al. (2023) for cool stars and Blomme et al. (2023) for hot stars, and the uncertainty correction of Babusiaux et al. (2023).
- Angular covariance of the parallax and proper-motion systematics: Lindegren et al. (2021).

Required columns: `phot_g_mean_mag`, `nu_eff_used_in_astrometry`, `pseudocolour`, `ecl_lat` and `astrometric_params_solved`; for 6D, also `grvs_mag` and `rv_template_teff` for the radial-velocity corrections.

### `release="dr4"`

Kalkayotl expects the columns of the Gaia DR4 **`gaia_source`** table, not those of `all_source_rvs`.

- Parallax: the per-source `tentative_parallax_bias` is subtracted (`missing_bias` as for DR3; `bias_units` is `"mas"` or `"uas"`).
- Angular covariance of the parallax systematics that remain after the bias is subtracted: Lindegren et al. (2026), Appendix E, Eqs. (E.4)–(E.14). It depends on the angular separation and on the G magnitude and ecliptic latitude of each source; its diagonal reproduces their Table 5 (2.0–4.8 µas for G ≤ 17, larger at low ecliptic latitudes). No separate zero-point uncertainty is added (`sigma_Z = 0`), because Lindegren et al. (2026, Sect. 6.3) state that the uncertainty of the bias function is already contained in the covariance of Appendix E.
- Angular covariance of the proper-motion systematics: no covariance model has been published for DR4 (Lindegren et al. 2026 treat only the parallaxes). The DR3 function of Lindegren et al. (2021) is used, scaled by `pm_cov_scale = 0.16`. This is the square of the ratio of the DR4 and DR3 RMS of the proper-motion systematics of quasars on scales above 10° in Table 12 of Hernández et al. (2026); on scales above 1° the same ratio gives 0.094.
- Radial velocities: the magnitude-dependent offset and the uncertainty correction are already applied in the DR4 archive, so nothing is re-applied. In `gaia_source` the radial velocities of hot stars that are not valid (Blomme et al. 2026) are already removed. If the input does carry `rv_template_teff` (i.e. it comes from `all_source_rvs`), the invalid hot-star velocities are removed by default, i.e. set as missing while the sources are kept (`release_args={"hot_rv": "drop"}`); `"keep"` keeps them, and `"inflate"` adds `sigma_hot` (km/s, no default) in quadrature to their uncertainties.

Required columns: `tentative_parallax_bias`, `phot_g_mean_mag` and `ecl_lat` (the last two only if `indep_measures=False`); for 6D, also `grvs_mag`.

### Changing the defaults

The defaults of each release are in `kalkayotl.Gaia.DEFAULT_ARGS` and can be changed with `release_args`. For example, the uncertainties are not inflated by default. Lindegren et al. (2026, Sect. 6.3) find that the DR4 parallax uncertainties of quasars need a factor of about 1.07, which can be applied with

```python
kal.load_data(file_data, release="dr4",
              release_args={"inflation": {"parallax": 1.07}})
```

No factor has been published for the proper motions; Hernández et al. (2026, Sect. 7.4) find that the formal uncertainties are generally underestimated by a factor of 1.05–1.3, without a general prescription.

The corrections actually applied, and how many sources each one affected, are recorded in `Run_configuration.json` (see {doc}`configuration`).

## Correlations between sources

The systematics of the Gaia astrometry are correlated between sources that are close in the sky. By default (`indep_measures=False` in {py:class}`~kalkayotl.inference.Inference`) Kalkayotl includes these angular covariances of the parallaxes and proper motions, using the function of the data release (`corr_func` in `load_data` overrides it). With `indep_measures=True` the sources are treated as independent and the angular covariances are neglected.

## Sky uncertainties

The sky positions in Gaia are far more precise, in physical units, than the line-of-sight information carried by the parallax. With the published `ra` and `dec` uncertainties the NUTS chains can hardly move, so `load_data` multiplies them by `sky_error_factor` (default $10^6$). The same angular precision is a smaller spatial allowance the closer the system is, so nearby systems need a larger factor: the β Pictoris example uses $10^7$.

```python
kal.load_data(file_data, release="dr4", sky_error_factor=1.0e7)
```

A default that depends on the distance to the system is planned.
