# Citation

If you use Kalkayotl, please cite the v1.0 [paper](http://arxiv.org/abs/2010.00272) (Olivares et al. 2020), the v2.0 [paper](https://arxiv.org/abs/2411.16012) (Olivares et al. 2025) and the [ASCL entry](https://ascl.net/2011.003) (ascl:2011.003).

```bibtex
@ARTICLE{2020A&A...644A...7O,
       author = {{Olivares}, J. and {Sarro}, L.~M. and {Bouy}, H. and {Miret-Roig}, N. and {Casamiquela}, L. and {Galli}, P.~A.~B. and {Berihuete}, A. and {Tarricq}, Y.},
        title = "{Kalkayotl: A cluster distance inference code}",
      journal = {\aap},
     keywords = {methods: statistical, parallaxes, open clusters and associations: general, stars: distances, virtual observatory tools, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Astrophysics of Galaxies, Astrophysics - Solar and Stellar Astrophysics},
         year = 2020,
        month = dec,
       volume = {644},
          eid = {A7},
        pages = {A7},
          doi = {10.1051/0004-6361/202037846},
archivePrefix = {arXiv},
       eprint = {2010.00272},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2020A&A...644A...7O},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{2025A&A...693A..12O,
       author = {{Olivares}, J. and {Bouy}, H. and {Dorn-Wallenstein}, T.~Z. and {Berihuete}, A.},
        title = "{Kalkayotl 2.0: Bayesian phase-space modelling of star-forming regions, stellar associations, and open clusters}",
      journal = {\aap},
     keywords = {methods: statistical, stars: kinematics and dynamics, open clusters and associations: general, open clusters and associations: individual: {\ensuremath{\beta}} Pictoris, open clusters and associations: individual: Hyades, open clusters and associations: individual: Praesepe, Astrophysics - Astrophysics of Galaxies, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2025,
        month = jan,
       volume = {693},
          eid = {A12},
        pages = {A12},
          doi = {10.1051/0004-6361/202348362},
archivePrefix = {arXiv},
       eprint = {2411.16012},
 primaryClass = {astro-ph.GA},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2025A&A...693A..12O},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## Software used by Kalkayotl

Kalkayotl is built on the following open-source packages and methods. If your work relies on Kalkayotl, please consider citing them too.

Probabilistic programming and sampling

: - **PyMC**, the probabilistic programming framework in which the models are written: [Abril-Pla et al. (2023)](https://doi.org/10.7717/peerj-cs.1516), *PeerJ Computer Science* 9, e1516.
  - **PyTensor**, the tensor library on which PyMC builds its models: <https://github.com/pymc-devs/pytensor>.
  - **NumPyro**, the default NUTS sampler: [Phan, Pradhan & Jankowiak (2019)](https://arxiv.org/abs/1912.11554), and Pyro: [Bingham et al. (2019)](https://arxiv.org/abs/1810.09538), *Journal of Machine Learning Research* 20(28), 1–6.
  - **JAX**, on which NumPyro runs: Bradbury et al. (2018), <https://github.com/jax-ml/jax>.
  - **The No-U-Turn Sampler (NUTS)**: [Hoffman & Gelman (2014)](https://arxiv.org/abs/1111.4246), *Journal of Machine Learning Research* 15, 1593–1623.
  - **Automatic differentiation variational inference (ADVI)**, used to initialise the chains: [Kucukelbir et al. (2017)](https://arxiv.org/abs/1603.00788), *Journal of Machine Learning Research* 18(14), 1–45.
  - **The LKJ prior** on the correlation matrices: [Lewandowski, Kurowicka & Joe (2009)](https://doi.org/10.1016/j.jmva.2009.04.008), *Journal of Multivariate Analysis* 100, 1989–2001.
  - **The generalized gamma distribution**, the default age prior: [Stacy (1962)](https://doi.org/10.1214/aoms/1177704481), *Annals of Mathematical Statistics* 33, 1187–1192.

Analysis of the samples

: - **ArviZ**, for the convergence diagnostics, statistics and plots: [Kumar et al. (2019)](https://doi.org/10.21105/joss.01143), *Journal of Open Source Software* 4(33), 1143, and, for ArviZ 1.x, [Martin et al. (2026)](https://doi.org/10.21105/joss.09889), *Journal of Open Source Software* 11(119), 9889.
  - **xarray**, in which the chains are stored: [Hoyer & Hamman (2017)](https://doi.org/10.5334/jors.148), *Journal of Open Research Software* 5(1), 10.

Scientific Python

: - **NumPy**: [Harris et al. (2020)](https://doi.org/10.1038/s41586-020-2649-2), *Nature* 585, 357–362.
  - **SciPy**: [Virtanen et al. (2020)](https://doi.org/10.1038/s41592-019-0686-2), *Nature Methods* 17, 261–272.
  - **pandas**: [McKinney (2010)](https://doi.org/10.25080/Majora-92bf1922-00a), *Proceedings of the 9th Python in Science Conference*, 56–61.
  - **Matplotlib**: [Hunter (2007)](https://doi.org/10.1109/MCSE.2007.55), *Computing in Science & Engineering* 9(3), 90–95.
  - **h5py**, for `Samples.h5`: Collette (2013), *Python and HDF5*, O'Reilly; <https://www.h5py.org>.
  - **dill**, to read the `Initialization.pkl` files of earlier versions: [McKerns et al. (2011)](https://arxiv.org/abs/1202.1056).

Gaia

: - **gaiadr3-zeropoint**, the Gaia DR3 parallax zero point: [Lindegren et al. (2021)](https://doi.org/10.1051/0004-6361/202039653), *Astronomy & Astrophysics* 649, A4.
  - **Gaia DR4 parallax bias and the angular covariance of its parallax systematics**: [Lindegren et al. (2026)](https://doi.org/10.1051/0004-6361/202661211), *Astronomy & Astrophysics*, in press.
  - **Gaia DR4 astrometric solution**, from which the scaling of the proper-motion covariance is derived: [Hernández et al. (2026)](https://arxiv.org/abs/2612.03167).
  - **PyGaia** (A. Brown), from which the coordinate transformations are adapted: <https://github.com/agabrown/PyGaia>.

This manual is built with [Sphinx](https://www.sphinx-doc.org) and [MyST-Parser](https://myst-parser.readthedocs.io).

If you use the Gaia data-release corrections, please also cite the papers of the corresponding recipes (see {doc}`data`).

Comments, improvements and suggestions are welcome.
