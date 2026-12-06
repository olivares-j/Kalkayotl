name = "Kalkayotl"

def __getattr__(attr):
	# Lazy import: "from kalkayotl import Inference" loads PyMC only when needed,
	# so that light modules (e.g. kalkayotl.Gaia) can be imported without it.
	if attr == "Inference":
		from kalkayotl.inference import Inference
		return Inference
	raise AttributeError("module 'kalkayotl' has no attribute '{0}'".format(attr))
