Inference
=========

.. module:: kalkayotl.inference

The class :class:`Inference` is the interface of Kalkayotl: it reads the data, builds the model,
samples the posterior and analyses the result. A run calls its methods in this order:
:meth:`~Inference.load_data`, :meth:`~Inference.setup`, :meth:`~Inference.run`, then
:meth:`~Inference.load_trace` and the analysis methods.

.. autoclass:: Inference
   :members: load_data, setup, run, load_trace, convergence, plot_chains, plot_prior_check,
             plot_model, save_statistics, save_samples, linear_velocity_field,
             save_posterior_predictive, plot_pgm, evidence
   :member-order: bysource
