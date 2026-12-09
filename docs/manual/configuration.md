# Run configuration

Every run writes `Run_configuration.json` in the output directory. It records, in readable form, everything that defines the run:

`versions`
: Kalkayotl (with its git commit and branch when run from a clone), PyMC, PyTensor, ArviZ, NumPy, SciPy, xarray, pandas and Python.

`init`
: The arguments of {py:class}`~kalkayotl.inference.Inference`.

`load_data`
: The data file (path and SHA-256 checksum), the release, its arguments and the corrections applied (`recipe`), with the number of sources affected by each.

`setup`
: The prior as `requested` (the arguments as given) and as `resolved` (the values used, after the defaults, the data-driven location and the contents of input files are filled in), with the checksums of any input files and the `statements` printed by `setup` (e.g. `loc [X] ~ Normal(loc=-551.5,scale=20.0) [pc]`).

`run`
: The sampler settings.

The file is built step by step: each call to `load_data`, `setup` and `run` updates it, and a new `load_data` or `setup` removes the later sections, which no longer apply.

## Checks on reused outputs

A copy of the configuration is stored in `Chains.nc`, `Prior.nc` and `Initialization.pkl`. When {py:meth}`~kalkayotl.inference.Inference.run` finds these files, it compares their configuration with the current one (the `init`, `load_data` and `setup.resolved` sections, ignoring the output directory, the printing precision and the path of the data file, which is compared through its checksum) and:

- stops with an error listing the differences if the data, the corrections or the prior differ (`on_mismatch="error"`, the default);
- reuses the files anyway with `run(..., on_mismatch="warn")`; the differences are then listed under `mismatch` in the JSON;
- skips the check with `on_mismatch="ignore"`.

To redo a run after a change, delete the files or use a new `dir_out`.

If the sampler settings differ from those used for the existing chains, a note is printed and the chains, with the settings they were sampled with, are kept. Outputs from older versions have no stored configuration and are reused with a warning. When only the analysis is redone (`load_data`, `setup`, `load_trace`), the sampler settings are recovered from `Chains.nc`.

The functions behind these checks are in {doc}`../api/configuration`.
