# Running the code

Whenever you run Kalkayotl, first activate its environment: `conda activate kalkayotl` (or the name you chose at installation).

The easiest way to run the code on your own data is to copy `Example/example.py` and modify it. Its comments explain every option; this chapter follows its structure.

Before running Kalkayotl:

1. Verify that your input file contains the Gaia columns that Kalkayotl needs (see {doc}`data`). You can compare it with the input files of the example.
2. Remove duplicated sources and duplicated identifiers from the input file.
3. Run your script, e.g. `python example.py`.

## A minimal script

```python
import os
os.environ["MKL_NUM_THREADS"] = "1"  # avoids overlapping of processes
os.environ["OMP_NUM_THREADS"] = "1"
from kalkayotl.inference import Inference

dir_out = "6D_Gaussian"
os.makedirs(dir_out, exist_ok=True)

#--- 1. Inference object ---
kal = Inference(dimension=6,
                dir_out=dir_out,
                reference_system="Galactic")

#--- 2. Data and Gaia release corrections ---
kal.load_data("BetaPic_Miret-Roig+2020_GaiaDR4.csv",
              release="dr4",
              sky_error_factor=1.0e7)

#--- 3. Prior and model ---
kal.setup(prior="Gaussian",
          parameters={"location": None, "scale": None},
          hyper_parameters={"location": None, "scale": None, "eta": None},
          parametrization="central")

#--- 4. Sampling ---
kal.run(tuning_iters=1000,
        sample_iters=1000,
        chains=2,
        cores=2,
        prior_predictive=True)

#--- 5. Analysis ---
kal.load_trace()
kal.convergence()
kal.plot_chains()
kal.plot_prior_check()
kal.plot_model()
kal.save_statistics(hdi_prob=0.95)
kal.save_samples()
```

`None` in `parameters` means "infer this parameter"; `None` in `hyper_parameters` means "use the default prior". Both are explained in {doc}`models`.

## Re-analysing existing chains

{py:meth}`~kalkayotl.inference.Inference.run` does not sample again when the output directory already holds the chains of the same model (`Chains.nc`): it reuses them. So the same script can be run again to redo only the analysis, for example after changing the plots or the HDI probability. If the data, the corrections or the prior have changed, `run()` stops with an error instead of reusing chains of another model (see {doc}`configuration`).

An analysis-only script can also skip `run()`:

```python
kal = Inference(dimension=6, dir_out=dir_out)
kal.load_data(file_data, release="dr4", sky_error_factor=1.0e7)
kal.setup(prior="Gaussian", parameters=..., hyper_parameters=..., parametrization="central")
kal.load_trace()
kal.save_statistics()
```

## Threads and cores

Each chain runs in its own process. Setting `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1, before importing Kalkayotl, avoids that the processes compete for the same cores. The example uses two chains (the minimum needed to assess convergence) and two cores, one per chain.
