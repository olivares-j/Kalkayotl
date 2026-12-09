Coordinate transformations
==========================

.. module:: kalkayotl.Transformations

Transformations between the Gaia observables (right ascension, declination, parallax, proper
motions and radial velocity) and Cartesian positions and velocities, in the ICRS and Galactic
frames. Most of them are adapted from `PyGaia <https://github.com/agabrown/PyGaia>`_ (A. Brown).

The functions whose names start with ``np_`` work on NumPy arrays and are used to initialise the
models and to analyse the results. The others work on PyTensor variables: they are the forward
models that map the physical coordinates of the sources to the observables inside the PyMC models.

1D
--

.. autofunction:: pc2mas
.. autofunction:: mas2pc
.. autofunction:: Iden

3D
--

.. autofunction:: icrs_xyz_to_radecplx
.. autofunction:: galactic_xyz_to_radecplx
.. autofunction:: np_radecplx_to_icrs_xyz
.. autofunction:: np_radecplx_to_galactic_xyz

6D
--

.. autofunction:: icrs_xyzuvw_to_astrometry_and_rv
.. autofunction:: galactic_xyzuvw_to_astrometry_and_rv
.. autofunction:: np_astrometry_and_rv_to_icrs_xyzuvw
.. autofunction:: np_astrometry_and_rv_to_galactic_xyzuvw
.. autofunction:: astrometry_and_rv_to_phase_space
.. autofunction:: np_icrs_xyzuvw_to_galactic_xyzuvw
.. autofunction:: np_galactic_xyzuvw_to_icrs_xyzuvw

Helpers
-------

.. autofunction:: elementary_rotation_matrix
.. autofunction:: normalTriad
.. autofunction:: np_normalTriad
