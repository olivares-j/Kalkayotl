Gaia data-release corrections
=============================

.. module:: kalkayotl.Gaia

The module ``kalkayotl.Gaia`` gathers every correction that depends on the Gaia data release:
parallax zero points, proper-motion and radial-velocity corrections, uncertainty inflation, and the
angular covariance of the astrometric systematics. It depends only on NumPy and SciPy (plus the
``gaiadr3-zeropoint`` package for the DR3 parallax zero point), so it can be imported without PyMC,
e.g. by codes that simulate Gaia data and need to inject the same systematics.

:meth:`kalkayotl.inference.Inference.load_data` calls :func:`columns`, :func:`resolve_args`,
:func:`apply_corrections`, :func:`covariances` and :func:`make_positive_definite`.

Releases and defaults
---------------------

.. data:: RELEASES

   The accepted values of ``release``: ``None`` (legacy), ``"dr3"`` and ``"dr4"``.

.. data:: DEFAULT_ARGS

   Default parameters of each release, which ``release_args`` can override:

   ``corr_func``
      Angular covariance function: ``"Lindegren+2020"`` (DR3 and legacy) or ``"Lindegren+2026"`` (DR4).
      ``"Lindegren+2018"`` and ``"Vasiliev+2019"`` are also accepted.
   ``missing_bias``
      What to do with sources without parallax bias: ``"median"`` (they get the median of the
      others), ``"drop"`` or ``"error"``.
   ``sigma_Z``
      Uncertainty of the zero point shared by all sources [mas]: 0 for DR3, 0.0016 for DR4.
   ``inflation``
      Factors multiplying the parallax and proper-motion uncertainties, ``{"parallax": 1.0, "pm": 1.0}``.
   ``pm_correction``, ``rv_corrections``
      (DR3) Apply the bright-star proper-motion and the radial-velocity corrections (``True``).
   ``bias_units``
      (DR4) Units of ``tentative_parallax_bias``: ``"mas"`` or ``"uas"``.
   ``hot_rv``, ``sigma_hot``
      (DR4, ``all_source_rvs`` input) Treatment of invalid hot-star radial velocities: ``"drop"``,
      ``"inflate"`` (adds ``sigma_hot`` km/s in quadrature) or ``"keep"``.
   ``pm_cov_scale``
      (DR4) Variance ratio DR4/DR3 applied to the DR3 proper-motion covariance (0.16).
   ``jitter_max``
      Largest diagonal term [mas²] added to make a covariance matrix positive definite.

.. data:: PUBLISHED_INFLATION

   Published uncertainty inflation factors, reported but not applied by default:
   ``{"dr4": {"parallax": 1.07, "pm": 1.3}}`` (Lindegren et al. 2026).

Input columns and parameters
----------------------------

.. autofunction:: columns
.. autofunction:: resolve_args

Corrections
-----------

.. autofunction:: apply_corrections
.. autofunction:: dr3_parallax_zero_point
.. autofunction:: cgb21_pm_correction
.. autofunction:: katz23_rv_correction
.. autofunction:: blomme23_rv_correction
.. autofunction:: babusiaux23_rv_error_factor
.. autofunction:: dr4_hot_star_flag

Angular covariances
-------------------

.. autofunction:: covariances
.. autofunction:: CovarianceParallax
.. autofunction:: CovariancePM
.. autofunction:: lindegren26_parallax_covariance
.. autofunction:: make_positive_definite
