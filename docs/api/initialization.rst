Initialisation file and safe writing
====================================

.. module:: kalkayotl.Initialization

The module ``kalkayotl.Initialization`` stores the variational initialisation in
``Initialization.npz`` and rebuilds it from the model when a run is relaunched (see
:doc:`../manual/sampling`). It also provides the atomic writing used for every output file. These
functions are called by :meth:`kalkayotl.inference.Inference.run`; users do not normally need
them, except :func:`load` to read the stored histories, e.g. to make their own diagnostic plots.

.. autofunction:: load
.. autofunction:: save
.. autofunction:: state
.. autofunction:: restore
.. autofunction:: make
.. autofunction:: from_pickle
.. autofunction:: tracker_history
.. autofunction:: join_trackers
.. autoclass:: ThinTracker
.. autoclass:: Counter
.. autofunction:: interval
.. autofunction:: atomic_path
.. autofunction:: set_aside
