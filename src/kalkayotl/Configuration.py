'''
Run configuration of Kalkayotl.

Records everything that defines a run (Inference arguments, data and Gaia release
corrections, prior and sampler settings, package versions) in a human-readable JSON
file (Run_configuration.json), stores a copy in the netCDF outputs (Chains.nc, Prior.nc)
and in Initialization.npz, and checks that reused outputs match the current configuration.
'''
import io
import os
import sys
import json
import hashlib
import datetime
import subprocess
import warnings
import numpy as np

FILE_NAME = "Run_configuration.json"
ATTRIBUTE = "kalkayotl_configuration"

# Sections that define the posterior. A mismatch in them makes stored outputs invalid.
MODEL_SECTIONS = ["init","load_data","setup"]
# Keys left out of the comparison: they do not change the model.
IGNORED_KEYS = {"init":["dir_out","precision"],
				"load_data":["file_data"],     # compared through its checksum
				"setup":["statements","requested","input_files"]}

#=========================== JSON conversion ====================================
def jsonable(obj,path="configuration"):
	"""Converts an object into JSON-compatible types.

	NumPy arrays become lists, non-finite floats become the strings "NaN",
	"Infinity" and "-Infinity", pandas objects become dictionaries, and anything
	else that JSON cannot hold (e.g. a function) becomes its text representation,
	with a warning.

	Parameters
	----------
	obj : object
	    Object to convert.
	path : str, default "configuration"
	    Location of the object, used in the warnings.

	Returns
	-------
	object
	    JSON-compatible copy of ``obj``.
	"""
	if obj is None or isinstance(obj,(bool,str)):
		return obj
	if isinstance(obj,(np.bool_,)):
		return bool(obj)
	if isinstance(obj,(int,np.integer)):
		return int(obj)
	if isinstance(obj,(float,np.floating)):
		x = float(obj)
		if np.isfinite(x):
			return x
		return "NaN" if np.isnan(x) else ("Infinity" if x > 0 else "-Infinity")
	if isinstance(obj,dict):
		return {str(k):jsonable(v,"{0}.{1}".format(path,k)) for k,v in obj.items()}
	if isinstance(obj,(list,tuple)):
		return [jsonable(v,"{0}[{1}]".format(path,i)) for i,v in enumerate(obj)]
	if isinstance(obj,np.ndarray):
		return jsonable(obj.tolist(),path)
	if hasattr(obj,"to_dict"):   # pandas objects
		return jsonable(obj.to_dict(),path)
	text = repr(obj)
	warnings.warn("{0} cannot be stored in JSON; its text '{1}' is recorded instead.".format(path,text))
	return text

def dumps(configuration):
	"""Canonical JSON text (sorted keys) of a configuration, used for storage and comparison.
	"""
	return json.dumps(jsonable(configuration),sort_keys=True)
#================================================================================

#=========================== Provenance helpers =================================
def file_checksum(path):
	"""SHA-256 checksum of a file (hexadecimal string), or None if it cannot be read.
	"""
	try:
		h = hashlib.sha256()
		with open(path,"rb") as f:
			for chunk in iter(lambda: f.read(1 << 20),b""):
				h.update(chunk)
		return h.hexdigest()
	except OSError:
		return None

def describe_file(path):
	"""Absolute path and SHA-256 checksum of a file, as a dictionary.
	"""
	return {"path":os.path.abspath(path),"sha256":file_checksum(path)}

def versions():
	"""Versions of Kalkayotl, its main dependencies and Python.

	Returns
	-------
	dict
	    Package versions (None for packages not installed), the git commit and
	    branch of the source tree when it is a git clone (``kalkayotl_git``),
	    and the source folder (``kalkayotl_source``).
	"""
	from importlib import metadata
	out = {}
	for pkg in ["kalkayotl","pymc","pytensor","arviz","numpy","scipy","xarray","pandas"]:
		try:
			out[pkg] = metadata.version(pkg)
		except metadata.PackageNotFoundError:
			out[pkg] = None
	out["python"] = sys.version.split()[0]
	src = os.path.dirname(os.path.abspath(__file__))
	try:
		commit = subprocess.run(["git","-C",src,"describe","--always","--dirty","--tags"],
					capture_output=True,text=True,timeout=10)
		branch = subprocess.run(["git","-C",src,"rev-parse","--abbrev-ref","HEAD"],
					capture_output=True,text=True,timeout=10)
		if commit.returncode == 0:
			out["kalkayotl_git"] = {"commit":commit.stdout.strip(),"branch":branch.stdout.strip()}
	except (OSError,subprocess.SubprocessError):
		pass
	out["kalkayotl_source"] = src
	return out

def now():
	"""Current local time in ISO 8601 format, with seconds and time zone.
	"""
	return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

class Tee(io.TextIOBase):
	"""Text stream that writes to another stream (the terminal) and keeps a copy of the text.
	"""
	def __init__(self,stream):
		self.stream = stream
		self.buffer = io.StringIO()
	def write(self,text):
		self.stream.write(text)
		self.buffer.write(text)
		return len(text)
	def flush(self):
		self.stream.flush()
	def lines(self):
		"""Non-empty lines written so far, without trailing spaces.
		"""
		return [l.rstrip() for l in self.buffer.getvalue().splitlines() if l.strip() != ""]
#================================================================================

#=========================== Comparison =========================================
def model_part(configuration):
	"""The part of a configuration that defines the model.

	The sections ``init``, ``load_data`` and ``setup``, without the keys that do
	not change the model (output directory, printing precision, path of the data
	file, which is compared through its checksum, and the printed statements).

	Parameters
	----------
	configuration : dict or str
	    Configuration, or its JSON text.

	Returns
	-------
	dict
	"""
	cfg = json.loads(dumps(configuration)) if not isinstance(configuration,str) else json.loads(configuration)
	out = {}
	for section in MODEL_SECTIONS:
		sec = dict(cfg.get(section) or {})
		for key in IGNORED_KEYS.get(section,[]):
			sec.pop(key,None)
		out[section] = sec
	return out

def differences(stored,current,prefix=""):
	"""Keys whose values differ between two JSON-compatible objects.

	Floats are compared with a relative tolerance of 1e-12.

	Parameters
	----------
	stored, current : object
	    The two objects.
	prefix : str, default ""
	    Prefix of the key names (used in the recursion).

	Returns
	-------
	list of str
	    Dotted names of the differing keys, marked "(new)" or "(removed)" when a
	    key is in only one of the objects.
	"""
	if isinstance(stored,dict) and isinstance(current,dict):
		diff = []
		for key in sorted(set(stored) | set(current)):
			name = "{0}.{1}".format(prefix,key) if prefix else key
			if key not in stored:
				diff.append(name+" (new)")
			elif key not in current:
				diff.append(name+" (removed)")
			else:
				diff += differences(stored[key],current[key],name)
		return diff
	if isinstance(stored,list) and isinstance(current,list) and len(stored) == len(current):
		diff = []
		for i,(a,b) in enumerate(zip(stored,current)):
			diff += differences(a,b,"{0}[{1}]".format(prefix,i))
		return diff
	if isinstance(stored,float) and isinstance(current,float):
		return [] if np.isclose(stored,current,rtol=1e-12,atol=0.0) else [prefix]
	return [] if stored == current else [prefix]

def check(stored_text,current,what,on_mismatch="error"):
	"""Compares the configuration stored with an output with the current one.

	Parameters
	----------
	stored_text : str or None
	    JSON text stored with the output, or None if the output has none (outputs
	    of older versions, reused with a warning).
	current : dict
	    Current configuration.
	what : str
	    Name of the output, used in the messages (e.g. "Chains.nc").
	on_mismatch : {"error", "warn", "ignore"}, default "error"
	    What to do if the model parts differ: raise an error, warn, or skip the
	    check.

	Returns
	-------
	list of str
	    The differing keys (empty if they match or the check is skipped).

	Raises
	------
	RuntimeError
	    If the configurations differ and ``on_mismatch="error"``.
	"""
	assert on_mismatch in ["error","warn","ignore"], "Error: on_mismatch must be error, warn or ignore"
	if on_mismatch == "ignore":
		return []
	if stored_text is None:
		print("WARNING: {0} has no stored configuration (made by an older Kalkayotl): ".format(what)+
			"it is reused without checking that it matches the current one.")
		return []
	diff = differences(model_part(stored_text),model_part(current))
	if len(diff) > 0:
		msg = ("{0} was made with a different configuration. Differences in: {1}. "+
			"Delete it (or use a new dir_out) to redo it, or pass on_mismatch='warn' to reuse it anyway.").format(
			what,", ".join(diff[:20]) + (" ..." if len(diff) > 20 else ""))
		if on_mismatch == "error":
			raise RuntimeError("Error: "+msg)
		print("WARNING: "+msg)
	return diff

def unreadable_netcdf(file,required=None):
	"""Checks that a netCDF output (``Chains.nc``, ``Prior.nc``) can be read and is complete.

	Parameters
	----------
	file : str
	    The netCDF file.
	required : dict, optional
	    Variables that must be present, by group, e.g.
	    ``{"posterior": ["6D::loc", ...]}``. A file written only in part (for
	    example when the disk filled up) can open and read normally but lack
	    some of them.

	Returns
	-------
	str or None
	    None if the file can be read and has the required variables,
	    otherwise what is wrong with it.
	"""
	import xarray
	try:
		with xarray.open_datatree(file) as dt:
			for node in dt.subtree:
				for var in node.data_vars.values():
					var.isel({d:slice(-1,None) for d in var.dims}).load()
			for group,names in (required or {}).items():
				if group not in dt.children:
					return "group '{0}' is missing".format(group)
				missing = [n for n in names if n not in dt[group].data_vars]
				if len(missing) > 0:
					return "incomplete, missing in '{0}': {1}".format(group,", ".join(missing))
	except Exception as e:
		return "{0}: {1}".format(type(e).__name__,e)
	return None

def read_netcdf(file):
	"""Configuration stored in a netCDF output (``Chains.nc`` or ``Prior.nc``).

	Parameters
	----------
	file : str
	    The netCDF file.

	Returns
	-------
	str or None
	    The JSON text of the configuration, or None if the file has none or
	    cannot be read.

	Examples
	--------
	>>> import json
	>>> from kalkayotl import Configuration
	>>> cfg = json.loads(Configuration.read_netcdf("6D_Gaussian/Chains.nc"))
	>>> cfg["load_data"]["release"]
	'dr4'
	"""
	import xarray
	try:
		with xarray.open_datatree(file) as dt:
			return dt.attrs.get(ATTRIBUTE)
	except Exception:
		return None
#================================================================================
