'''
Run configuration of Kalkayotl.

Records everything that defines a run (Inference arguments, data and Gaia release
corrections, prior and sampler settings, package versions) in a human-readable JSON
file (Run_configuration.json), stores a copy in the netCDF outputs (Chains.nc, Prior.nc)
and in Initialization.pkl, and checks that reused outputs match the current configuration.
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
	'''
	Converts obj into JSON-compatible types.
	NumPy arrays become lists, non-finite floats become the strings
	"NaN", "Infinity" and "-Infinity", and anything else that JSON cannot hold
	(e.g. a function) becomes its text representation, with a warning.
	'''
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
	'''Canonical JSON text (sorted keys), used for storage and comparison.'''
	return json.dumps(jsonable(configuration),sort_keys=True)
#================================================================================

#=========================== Provenance helpers =================================
def file_checksum(path):
	'''SHA-256 of a file, or None if it cannot be read.'''
	try:
		h = hashlib.sha256()
		with open(path,"rb") as f:
			for chunk in iter(lambda: f.read(1 << 20),b""):
				h.update(chunk)
		return h.hexdigest()
	except OSError:
		return None

def describe_file(path):
	return {"path":os.path.abspath(path),"sha256":file_checksum(path)}

def versions():
	'''Versions of Kalkayotl and its main dependencies, plus the git commit of the source tree.'''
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
	return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

class Tee(io.TextIOBase):
	'''Writes to the terminal and keeps a copy of the text.'''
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
		return [l.rstrip() for l in self.buffer.getvalue().splitlines() if l.strip() != ""]
#================================================================================

#=========================== Comparison =========================================
def model_part(configuration):
	'''The model-defining part of a configuration, as canonical JSON-compatible data.'''
	cfg = json.loads(dumps(configuration)) if not isinstance(configuration,str) else json.loads(configuration)
	out = {}
	for section in MODEL_SECTIONS:
		sec = dict(cfg.get(section) or {})
		for key in IGNORED_KEYS.get(section,[]):
			sec.pop(key,None)
		out[section] = sec
	return out

def differences(stored,current,prefix=""):
	'''List of the keys whose values differ between two JSON-compatible objects.'''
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
	'''
	Compares the configuration stored with an output (JSON text, or None if absent)
	with the current one. on_mismatch: "error", "warn" or "ignore".
	Returns the list of differing keys.
	'''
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

def read_netcdf(file):
	'''Configuration stored in a netCDF output, or None.'''
	import xarray
	try:
		with xarray.open_datatree(file) as dt:
			return dt.attrs.get(ATTRIBUTE)
	except Exception:
		return None
#================================================================================
