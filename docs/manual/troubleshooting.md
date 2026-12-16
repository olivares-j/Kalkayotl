# Troubleshooting

The most common problems you may face while running Kalkayotl are listed below.

## `RuntimeError: Chain failed.`

This is generally caused by a zero derivative in a random variable. In most cases it is solved by running the code again, so that the chains start from other points of parameter space. `Chains.nc` is only written when the sampling finishes, so there is nothing to delete for the chains themselves. The initialisation, however, is reused: if it diverged, delete `Initialization.npz` from the output directory, otherwise the next run starts from it. Delete it too if you want the chains to start from a new initial solution. If it had not converged, run again with `init_refine=True` to continue it.

## Interrupted runs and full disks

A run that is killed, or stopped by a full disk, can simply be launched again: no output is ever left half-written under its final name, and an unreadable file is renamed to `<name>.unreadable` and made again (see {ref}`safe-outputs`).

## Low effective sample size and divergences

The first is caused by poor sampling, while divergences are related to numerical issues. Few effective samples give low parameter precision. Many divergences indicate that the posterior is hard to sample, usually because the data are not informative enough to constrain the parameters of a complex model. A few divergences are generally not an issue, but still take a look at the chains.

Possible solutions:

- Increase the number of tuning iterations (`tuning_iters`).
- Increase the `target_accept` parameter of `run()`, from its default 0.6 to 0.9 or 0.95.
- Constrain the model with more informative hyper-parameters, e.g. the scale prior: `hyper_parameters={"scale": {"loc": [10., 10., 10., 2., 2., 2.], "scl": [5., 5., 5., 1., 1., 1.]}, ...}` (pc and km/s; the values shown are the 6D defaults).
- Try the two parametrizations, `"central"` and `"non-central"`. The former works better for constraining data sets (populous and nearby systems, at less than about 500 pc).
- For nearby systems, increase `sky_error_factor` (see {doc}`data`).
- Fix some parameters, giving their values in `parameters` instead of `None`.

## Execution killed by the system

In stellar systems with a few hundred stars, the `fullrank_advi` initialisation may use too much memory, and the system kills the process. In such cases pass `init_tracker=False` to `run()`, which skips recording the history of the mean and standard deviation of the parameters. If this still fails, use `init_method="advi"` (the default of `run()`).

## `run()` stops because the configuration differs

The output directory holds chains, prior samples or an initialisation made with other data, corrections or prior. Delete them, use a new `dir_out`, or pass `on_mismatch="warn"` to reuse them anyway (see {doc}`configuration`).

## General advice

Whenever possible, use simpler models.

As noted in the article, the Gaussian mixture model is problematic due to its complexity. If you need it, compute the statistics with only one chain (see {doc}`outputs`).

If you face problems during the installation or while running the code, please open an issue on [GitHub](https://github.com/olivares-j/Kalkayotl/issues) instead of sending an e-mail: your question may help other users.
