Models
======

.. module:: kalkayotl.Models

The PyMC models. :meth:`kalkayotl.inference.Inference.setup` chooses and builds one of them from
the dimension and the parameters:

* :class:`Model1D`: distances (1D);
* :class:`Model3D6D`: positions (3D), or positions and velocities with a joint distribution (6D);
* :class:`Model6D_linear`: 6D with a constant (``kappa``) or linear (``kappa`` with ``omega``,
  ``gamma`` or ``T_off``) velocity field;
* :class:`Model6D_age`: 6D with a velocity field tied to a kinematic age (``age``).

In all of them the sources are drawn from the population prior, transformed to the observables
with the forward model of :mod:`kalkayotl.Transformations`, and compared with the observed values
through a normal (independent measurements) or multivariate normal likelihood.

.. autoclass:: Model1D
   :members:

.. autoclass:: Model3D6D
   :members:

.. autoclass:: Model6D_linear
   :members:

.. autoclass:: Model6D_age
   :members:

Generalized gamma distribution
------------------------------

.. module:: kalkayotl.GGD

.. autoclass:: GeneralizedGamma
   :members: dist, logp, logcdf, moment
