# Introduction

Kalkayotl infers, from Gaia data, the joint posterior distribution of

- the **population parameters** of a stellar system: the location and size of its distribution in phase space, its internal velocity field (expansion, rotation and shear) and, optionally, its kinematic age; and
- the **source parameters**: the distance (1D), position (3D) or position and velocity (6D) of each of its stars.

The population parameters act as a prior for the source parameters, so the model is hierarchical: the stars inform the population and the population, in turn, regularises the noisy individual measurements. The Gaia observables (positions, parallaxes, proper motions and radial velocities), their uncertainties and correlations, and the spatially correlated systematics of the Gaia astrometry are all taken into account.

The posterior is sampled with the Hamiltonian Monte Carlo sampler NUTS through [PyMC](https://www.pymc.io), after an initialisation with variational inference.

## Dimensions

1D
: Distances of the sources from their parallaxes. See [paper I](https://www.aanda.org/articles/aa/pdf/2020/12/aa37846-20.pdf) (Olivares et al. 2020).

3D
: Positions (X, Y, Z) from the sky positions and parallaxes.

6D
: Positions and velocities (X, Y, Z, U, V, W) from the full astrometry and the radial velocities, which may be missing for some sources. See [paper II](https://www.aanda.org/articles/aa/pdf/2025/01/aa48362-23.pdf) (Olivares et al. 2025).

The prior families and the assumptions behind them are described in these two papers.

## Workflow

A typical analysis is a short Python script (see `Example/example.py`) with these steps:

1. {py:class}`~kalkayotl.inference.Inference` creates the inference object, with the dimension and the output directory.
2. {py:meth}`~kalkayotl.inference.Inference.load_data` reads the Gaia data and applies the corrections of the data release.
3. {py:meth}`~kalkayotl.inference.Inference.setup` defines the prior and builds the model.
4. {py:meth}`~kalkayotl.inference.Inference.run` initialises and samples the posterior.
5. {py:meth}`~kalkayotl.inference.Inference.load_trace`, {py:meth}`~kalkayotl.inference.Inference.convergence`, the plotting functions and {py:meth}`~kalkayotl.inference.Inference.save_statistics` analyse the result.

Each step is described in the following chapters.
