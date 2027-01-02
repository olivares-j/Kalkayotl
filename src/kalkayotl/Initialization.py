'''
Copyright 2026 Javier Olivares Romero

This file is part of Kalkayotl.

	Kalkayotl is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published by
	the Free Software Foundation, either version 3 of the License, or
	(at your option) any later version.

	Kalkayotl is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details.

	You should have received a copy of the GNU General Public License
	along with Kalkayotl.  If not, see <http://www.gnu.org/licenses/>.
'''
import os
import sys
import contextlib
import json
import numpy as np

"""
Storage of the variational initialisation and safe writing of output files.

The initialisation is kept in ``Initialization.npz``, a plain NumPy file with
the values needed to rebuild it: the method, the parameters of the variational
approximation, the history of the loss (negative ELBO) and a thinned history
of the mean and standard deviation of the approximation. The variational object
is rebuilt from the model when the file is read, so the file is small and does
not depend on the PyMC or PyTensor version.
"""

#: Methods and the PyMC classes that implement them.
METHODS = ["advi", "fullrank_advi", "svgd"]

#: Approximate number of rows of the tracker history stored for each fit.
TRACKER_ROWS = 2000

#: Suffix given to an output file that cannot be read.
UNREADABLE_SUFFIX = ".unreadable"

#=========================== Safe writing ========================================
@contextlib.contextmanager
def atomic_path(path):
	"""Temporary path that replaces ``path`` only once it has been written completely.

	The temporary file is in the same folder, and has the same extension, as
	``path``. If the block raises, or the process is killed, ``path`` keeps its
	previous content (or does not exist), so a crash never leaves a truncated
	file under the final name.

	Parameters
	----------
	path : str
	    Final path of the file.

	Yields
	------
	str
	    Temporary path to write to.

	Examples
	--------
	>>> with atomic_path("Chains.nc") as tmp:
	...     trace.to_netcdf(tmp)
	"""
	root, ext = os.path.splitext(path)
	tmp = "{0}.tmp{1}{2}".format(root, os.getpid(), ext)
	try:
		yield tmp
		with open(tmp, "rb+") as f:
			os.fsync(f.fileno())
		os.replace(tmp, path)
	finally:
		if os.path.exists(tmp):
			os.remove(tmp)

def set_aside(path, reason):
	"""Renames an unreadable output file to ``<path>.unreadable`` and prints why.

	The file is renamed, not deleted, so that it can still be inspected.

	Parameters
	----------
	path : str
	    The unreadable file.
	reason : str
	    The error raised when reading it.

	Returns
	-------
	str
	    The new name of the file.
	"""
	new = path + UNREADABLE_SUFFIX
	os.replace(path, new)
	print("WARNING: {0} could not be read ({1}). It was renamed to {2} and will be made again.".format(
		os.path.basename(path), reason, os.path.basename(new)))
	return new

#=========================== Variational object ==================================
def make(method, model):
	"""Creates the PyMC variational object of an initialisation method.

	Parameters
	----------
	method : {"advi", "fullrank_advi", "svgd"}
	    Initialisation method.
	model : pymc.Model
	    The model.

	Returns
	-------
	pymc.variational.Inference
	"""
	import pymc as pm
	match method.lower():
		case "advi":
			return pm.ADVI(model=model)
		case "fullrank_advi":
			return pm.FullRankADVI(model=model)
		case "svgd":
			return pm.SVGD(n_particles=100, jitter=1, model=model)
		case _:
			sys.exit("Unrecognized init_method: {0}".format(method))

class ThinTracker:
	"""Callback that records the mean and standard deviation of the approximation every ``every`` iterations.

	The values are stored as float32. It replaces PyMC's ``Tracker``, which
	keeps every iteration in float64 (about 16 bytes per parameter and
	iteration) and made the old ``Initialization.pkl`` files several GB large.

	Parameters
	----------
	every : int
	    Recording interval, in iterations.
	offset : int, default 0
	    Iterations done in earlier fits, added to the recorded iteration numbers.
	"""
	def __init__(self, every, offset=0):
		self.every = max(1, int(every))
		self.offset = int(offset)
		self.iteration = []
		self.mean = []
		self.std = []

	def __call__(self, approx, loss_hist, i):
		if i % self.every == 0 or i == 1:
			self.iteration.append(self.offset + i)
			self.mean.append(np.asarray(approx.mean.eval(), dtype=np.float32))
			self.std.append(np.asarray(approx.std.eval(), dtype=np.float32))

	def arrays(self):
		"""Recorded iterations, means and standard deviations, as arrays."""
		if len(self.iteration) == 0:
			return None
		return (np.asarray(self.iteration, dtype=np.int64),
				np.vstack(self.mean), np.vstack(self.std))

class Counter:
	"""Callback that counts the iterations of a fit (SVGD records no loss history to count them)."""
	def __init__(self):
		self.n = 0
	def __call__(self, approx, loss_hist, i):
		self.n = i

def interval(n_iterations, rows=TRACKER_ROWS):
	"""Recording interval that stores about ``rows`` rows for a fit of ``n_iterations``."""
	return max(1, int(np.ceil(n_iterations / rows)))

#=========================== Saving and loading ==================================
# def state(vi, method, configuration, tracker=None, fit_starts=None, iterations=None): # until 24 Dec 2026
# def state(vi, method, configuration, tracker=None, fit_starts=None, iterations=None, warm_start=None): # until 2 Jan 2027
def state(vi, method, configuration, tracker=None, fit_starts=None, iterations=None, warm_start=None, variables=None):
	"""Collects what an initialisation file holds.

	Parameters
	----------
	vi : pymc.variational.Inference
	    The fitted variational object.
	method : str
	    Initialisation method.
	configuration : str
	    JSON text of the run configuration.
	tracker : tuple of ndarray, optional
	    Tracker history: iterations, means and standard deviations.
	fit_starts : array_like of int, optional
	    Iteration at which each fit started (0 for the first). Default: one fit.
	iterations : int, optional
	    Total number of iterations of all the fits. Default: the length of the
	    loss history.
	warm_start : dict, optional
	    Record of the warm start of the first fit (see ``Inference.run``), kept so
	    that it survives later refinements (24 Dec 2026).
	variables : list of str, optional
	    Names of the model variables of the approximation, in their order
	    (see :func:`variable_names`). :func:`restore` compares them with those of
	    the model (2 Jan 2027).

	Returns
	-------
	dict
	"""
	data = {
		"format": np.array(1),
		"method": np.array(method.lower()),
		"configuration": np.array(configuration),
		"hist": np.asarray(vi.hist, dtype=np.float64),
		"param_names": np.array([p.name for p in vi.approx.params]),
		"fit_starts": np.asarray([0] if fit_starts is None else fit_starts, dtype=np.int64),
		"iterations": np.array(len(vi.hist) if iterations is None else iterations, dtype=np.int64),
	}
	for p in vi.approx.params:
		data["param_" + p.name] = np.asarray(p.get_value())
	if tracker is not None:
		data["tracker_iteration"], data["tracker_mean"], data["tracker_std"] = tracker
	if warm_start is not None:
		data["warm_start"] = np.array(json.dumps(warm_start, default=float))
	if variables is not None:
		data["variables"] = np.array(json.dumps(list(variables)))
	return data

def variable_names(model):
	"""Names of the free variables of a model, in the order of its variational approximation."""
	return [v.name for v in model.free_RVs]

def save(path, data):
	"""Writes an initialisation file atomically (see :func:`atomic_path`).

	Parameters
	----------
	path : str
	    The ``.npz`` file.
	data : dict
	    As returned by :func:`state`.
	"""
	with atomic_path(path) as tmp:
		with open(tmp, "wb") as f:
			np.savez_compressed(f, **data)

def load(path):
	"""Reads an initialisation file.

	Parameters
	----------
	path : str
	    The ``.npz`` file.

	Returns
	-------
	dict
	    Its arrays; ``method`` and ``configuration`` as str.

	Raises
	------
	Exception
	    Any error from reading a truncated or damaged file.
	"""
	with np.load(path, allow_pickle=False) as z:
		data = {k: z[k] for k in z.files}
	data["method"] = str(data["method"])
	data["configuration"] = str(data["configuration"])
	data["iterations"] = int(data["iterations"]) if "iterations" in data else len(data["hist"])
	data["warm_start"] = json.loads(str(data["warm_start"])) if "warm_start" in data else None
	data["variables"] = json.loads(str(data["variables"])) if "variables" in data else None
	for key in ["param_names", "hist"]:
		if key not in data:
			raise KeyError("missing '{0}'".format(key))
	return data

def restore(data, model):
	"""Rebuilds the variational object of an initialisation file.

	Parameters
	----------
	data : dict
	    As returned by :func:`load`.
	model : pymc.Model
	    The model, built with the same configuration.

	Returns
	-------
	pymc.variational.Inference
	    With the stored parameters and loss history.

	Raises
	------
	ValueError
	    If the stored variables or parameters do not match those of the model's
	    approximation.
	"""
	#------- Variables (2 Jan 2027) ---------------------------------------------------
	# The shapes alone are not enough: T_off (6 values, "omega" until version 2.3) and
	# omega + gamma (3 + 3) give approximations of the same size.
	names = variable_names(model)
	stored = data.get("variables")
	if stored is not None and stored != names:
		raise ValueError("the stored approximation has other variables ({0})".format(
			", ".join(sorted(set(stored) ^ set(names))) or "in another order"))
	if stored is None and any(n.split("::")[-1] in ["omega", "gamma", "T_off", "offset_omega", "offset_gamma"] for n in names):
		raise ValueError("the stored approximation is from Kalkayotl <= 2.3, whose linear velocity field had other variables")
	#----------------------------------------------------------------------------------
	vi = make(data["method"], model)
	for p in vi.approx.params:
		key = "param_" + p.name
		if key not in data or data[key].shape != p.get_value().shape:
			raise ValueError("the stored approximation does not match the model ({0})".format(p.name))
		p.set_value(data[key].astype(p.get_value().dtype))
	vi.hist = np.asarray(data["hist"], dtype=np.float64)
	return vi

def tracker_history(data):
	"""Tracker history stored in an initialisation file, or None."""
	if "tracker_iteration" not in data:
		return None
	return data["tracker_iteration"], data["tracker_mean"], data["tracker_std"]

def join_trackers(old, new):
	"""Appends the tracker history of a new fit to the stored one."""
	if old is None:
		return new
	if new is None:
		return old
	return (np.concatenate([old[0], new[0]]),
			np.vstack([old[1], new[1]]),
			np.vstack([old[2], new[2]]))

def from_pickle(path):
	"""Reads an ``Initialization.pkl`` written by Kalkayotl 2.3.0 or earlier.

	Parameters
	----------
	path : str
	    The pickle file.

	Returns
	-------
	data : dict
	    As :func:`state`, with the tracker history thinned to about
	    :data:`TRACKER_ROWS` rows when the pickle has one.

	Raises
	------
	Exception
	    Any error from reading a truncated, damaged or incompatible pickle.
	"""
	import dill
	with open(path, "rb") as f:
		vi = dill.load(f)
	method = {"ADVI": "advi", "FullRankADVI": "fullrank_advi", "SVGD": "svgd"}[type(vi).__name__]
	tracker = None
	callbacks = getattr(getattr(vi, "state", None), "callbacks", None) or []
	for cb in callbacks:
		if type(cb).__name__ == "Tracker" and len(cb.hist.get("mean", [])) > 0:
			n = len(cb.hist["mean"])
			k = interval(n)
			idx = np.arange(0, n, k)
			start = len(vi.hist) - n
			tracker = (start + idx + 1,
					np.vstack([np.asarray(cb.hist["mean"][j], dtype=np.float32) for j in idx]),
					np.vstack([np.asarray(cb.hist["std"][j], dtype=np.float32) for j in idx]))
	return state(vi, method, getattr(vi, "kalkayotl_configuration", None) or "", tracker)
