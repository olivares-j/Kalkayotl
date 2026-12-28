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

The fit stops after `init_iters` iterations or when the parameters converge (`init_absolute_tol`, `init_relative_tol`). The result is saved to `Initialization.npz`: the method, the parameters of the approximation, the history of the loss (negative ELBO) and, with `init_tracker=True`, a history of the mean and standard deviation of the approximation (float32, about 2000 iterations of each fit). The file takes a few MB at most. `Initialization.png` plots these histories.

When `Initialization.npz` exists, a new run (for example after deleting `Chains.nc`, or after a crash during the sampling) does not start the initialisation again:

`init_refine=False` (default)
: The stored approximation is used as it is.

`init_refine=True`
: The fit continues from the stored approximation for `init_iters` more iterations. Use it when `Initialization.png` shows that the initialisation had not converged. The histories of all the fits are kept, and `Initialization.png` marks where each refinement started with a dotted line.

An `Initialization.pkl` written by Kalkayotl 2.3.0 or earlier is converted to `Initialization.npz` the first time it is needed, and removed.

```{important}
If the initialisation diverged, delete `Initialization.npz` from the output directory; otherwise the next run starts from it. A file left incomplete by a crash is not a problem: see {ref}`safe-outputs`.
```

With `init_tracker=True` (default) the mean and standard deviation of the parameters are recorded during the fit and plotted in `Initialization.png`. Set it to `False` to skip them.

### Warm start (experimental)

A new initialisation can start from a cheaper fit instead of PyMC's default point, with `init_start` (only with `init_method="fullrank_advi"` or `"advi"`, and only when `Initialization.npz` is made):

`init_start="pathfinder"`
: A multi-path Pathfinder fit (Zhang et al. 2022; needs `pymc-extras`). The draws of the path with the highest ELBO are used.

`init_start="advi"`
: A short mean-field ADVI fit (`init_start_kwargs={"iterations": 20000}` by default).

`init_start_kwargs["covariance"]` sets what is taken from the warm start: `"none"` (only the mean), `"diag"` (default; the mean and standard deviations) or `"full"` (the mean and the covariance of the draws, shrunk towards its diagonal by `shrinkage`, default 0.5; only for full-rank ADVI). The warm start is recorded under `run.initialization.warm_start` in `Run_configuration.json`, and kept in `Initialization.npz`, so that the record survives later refinements (it is then marked `from_file`). A fit that starts close to the solution can jump away from it with the default learning rate of the optimiser (0.001); `init_learning_rate` (e.g. `1e-4`) sets a smaller one for the initialisation and for the refits of a variational `nuts_sampler`. Whether it saves iterations is being benchmarked. Used as a sampler (`nuts_sampler="pathfinder"`), Pathfinder alone was not reliable for these models in the tests.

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

The samples are drawn in one go. If that fails with a numerical error (such as the `ZeroDivisionError` of the numba backend) or gives non-finite values, they are drawn again in ten chunks, and a failing chunk is redrawn with a new seed (up to five times), so that a rare numerical event does not stop the run. The seed, the number of draws and chunks, and any failures are recorded under `prior_sampling` in the `run` section of `Run_configuration.json`; with `random_seed` the prior samples are reproducible.

## Reuse of existing outputs

When `Chains.nc` exists, `run()` does not sample again. Before reusing `Chains.nc`, `Prior.nc` or `Initialization.npz`, it checks that they were made with the same data, corrections and prior (see {doc}`configuration`).

(safe-outputs)=
## Interrupted runs

Every output file (`Initialization.npz`, `Chains.nc`, `Prior.nc`, `Observations.nc`, `Run_configuration.json`, `Initialization.png`) is first written to a temporary file in the same folder, and renamed only when it is complete. A crash, a full disk or a killed job therefore never leaves a truncated file under the final name, and a relaunch simply continues: from the existing initialisation if there is one, otherwise from scratch.

A file that still cannot be read (for example one truncated by an older version), or a `Chains.nc` or `Prior.nc` that lacks some of the model's variables, is renamed to `<name>.unreadable`, with a warning, and made again. It is renamed rather than deleted so that it can be inspected; delete it once it is no longer needed. The `initialization` entry of the `run` section of `Run_configuration.json` records what happened: the number of iterations, whether the initialisation was refined, converted from an `Initialization.pkl`, or replaced because it was unreadable.
