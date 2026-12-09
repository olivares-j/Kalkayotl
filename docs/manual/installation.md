# Installation

Kalkayotl is meant to run inside its own conda environment, which provides all its dependencies.

## Get the code

Get the code from <https://github.com/olivares-j/Kalkayotl> (fork, clone or download). Branches:

| Branch | Version | Use |
|---|---|---|
| `v1.0` | 1.x | the 1D version |
| `v2.0` | 2.2 | PyMC 5 and ArviZ 0.x |
| `v2.3` | 2.3 | PyMC ≥ 6.4 and ArviZ ≥ 1.3 |

## Create the environment

Kalkayotl 2.3 needs Python 3.12 to 3.14 (it is tested with 3.14).

For CPUs:

```bash
conda create -n kalkayotl -c conda-forge python=3.14 "pymc>=6.4" "arviz>=1.3" h5py h5netcdf dill numpyro
```

For Nvidia GPUs, ask for the CUDA build of JAX in the same command, so that NumPyro runs on the GPU:

```bash
conda create -n kalkayotl -c conda-forge -c nvidia python=3.14 "pymc>=6.4" "arviz>=1.3" h5py h5netcdf dill numpyro jax "jaxlib=*=*cuda*" cuda-nvcc
```

NumPyro is required: it is the default NUTS sampler of {py:meth}`~kalkayotl.inference.Inference.run`. It brings JAX with it.

Optionally, for the BlackJAX sampler:

```bash
conda install -n kalkayotl -c conda-forge blackjax
```

## Check PyMC

Activate the environment and check that PyMC loads silently:

```bash
conda activate kalkayotl
python -c "import pymc"
```

If an error appears, follow the [PyMC installation instructions](https://www.pymc.io/projects/docs/en/stable/installation.html).

## Install Kalkayotl

From the directory of the code:

```bash
pip install -e .
```

The `-e` (editable) option makes the environment use the code in your clone, so a `git pull` or a change of branch takes effect without reinstalling, and the git commit is recorded with every run (see {doc}`configuration`). Use `pip install .` for a fixed copy. This step also installs `gaiadr3-zeropoint` (the Gaia DR3 parallax zero point), which is not on conda-forge.

## Test the installation

```bash
cd Example
python example.py
```

It infers the source-level and population-level parameters of the β Pictoris moving group from its Gaia DR4 data. The outputs (chains, statistics and plots) are written inside the `Example` folder. If errors appear, check whether they come from Kalkayotl, PyMC or another dependency. For PyMC and the dependencies, follow the instructions on their web pages; for Kalkayotl, open an issue on GitHub describing the error.

## Build this manual

The manual lives in the `docs` folder. To build it you need Sphinx and two extensions:

```bash
pip install -r docs/requirements.txt
cd docs
make html       # web version: _build/html/index.html
make latexpdf   # PDF: _build/latex/kalkayotl.pdf (needs TeX with xelatex)
```

PyMC and the other heavy dependencies are not needed to build the manual: they are replaced by mock modules.
