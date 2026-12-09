Run configuration
=================

.. module:: kalkayotl.Configuration

The module ``kalkayotl.Configuration`` writes ``Run_configuration.json`` and checks that reused
outputs match the current configuration (see :doc:`../manual/configuration`). These functions are
called by :class:`~kalkayotl.inference.Inference`; users do not normally need them, except
:func:`read_netcdf` to read the configuration stored in an output file.

.. autofunction:: read_netcdf
.. autofunction:: check
.. autofunction:: model_part
.. autofunction:: differences
.. autofunction:: versions
.. autofunction:: jsonable
.. autofunction:: dumps
.. autofunction:: file_checksum
.. autofunction:: describe_file
