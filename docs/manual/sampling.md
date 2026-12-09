# Sampling

{py:meth}`~kalkayotl.inference.Inference.run` samples the posterior in two stages: an initialisation with variational inference (ADVI; Kucukelbir et al. 2017), and the sampling with the No-U-Turn Sampler (NUTS; Hoffman & Gelman 2014). The references of these methods and of the packages that implement them are in {doc}`citation`. Both stages store their results in the output directory and are reused in later runs of the same model.

## Initialisation

The starting points of the chains are drawn from a variational approximation of the posterior, fitted with `init_method`:

`"advi"` (default)
: Mean-field ADVI: fast and light on memory.

`"fullrank_advi"`
: Full-rank ADVI: captures the correlations between parameters, so it gives better starting points, but it may use too much memory in systems with a few hundred stars.

`"svgd"`
: Stein variational gradient descent.

The fit stops after `init_iters` iterations or when the parameters converge (`init_absolute_tol`, `init_relative_tol`). The approximation is saved to `Initialization.pkl` and the history of its loss to `Initialization.png`. If `Initialization.pkl` exists, the next run starts from it instead of starting from scratch: with `init_refine=True` (default) the fit continues from the stored approximation, and with `init_refine=False` the stored approximation is used as it is.

```{important}
If the initialisation failed, diverged or was stopped, delete `Initialization.pkl` from the output directory; otherwise the next run starts from it.
```

With `init_tracker=True` (default) the mean and standard deviation of the parameters are tracked during the fit and plotted in `Initialization.png`. Set it to `False` to save memory.

## NUTS sampling

`tuning_iters`
: Number of tuning iterations of each chain, discarded afterwards. If the sampler shows warnings, increase it.

`sample_iters`
: Number of posterior samples of each chain. The chains give `sample_iters × chains` samples in total.

`chains`, `cores`
: Number of chains (at least two, to assess convergence) and of processes running them.

`target_accept`
: Target acceptance probability of NUTS (default 0.6). Increasing it (to 0.9 or 0.95) reduces divergences at the cost of a longer run.

`step_size`
: Initial step size of NUTS, used only with `nuts_sampler="pymc"` (the other samplers adapt it themselves).

`nuts_sampler`
: The NUTS implementation: `"numpyro"` (default), `"pymc"`, or any other sampler accepted by `pymc.sample` (e.g. `"blackjax"`, `"nutpie"`) if it is installed. `nuts_sampler_kwargs` passes extra options to NumPyro. With `"advi"`, `"fullrank_advi"` or `"svgd"` the samples are drawn instead from the variational approximation of the initialisation, refitted for `tuning_iters` iterations for each chain.

`random_seed`
: Seed for reproducible runs.

The chains are saved to `Chains.nc` when the sampling finishes.

## Prior predictive samples

With `prior_predictive=True`, `run()` also draws `prior_iters` samples from the prior and saves them to `Prior.nc`. They are needed by {py:meth}`~kalkayotl.inference.Inference.plot_prior_check` and are drawn in {py:meth}`~kalkayotl.inference.Inference.plot_model`.

## Reuse of existing outputs

When `Chains.nc` exists, `run()` does not sample again. Before reusing `Chains.nc`, `Prior.nc` or `Initialization.pkl`, it checks that they were made with the same data, corrections and prior (see {doc}`configuration`).
