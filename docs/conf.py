# Configuration file for the Sphinx documentation builder of Kalkayotl.
#
# Build the manual from this folder with
#     make html        (web version in _build/html)
#     make latexpdf    (PDF in _build/latex/kalkayotl.pdf; needs a TeX distribution with xelatex)
import os
import sys
import tomllib
from datetime import date

#------------ Make the package importable without installing it ---------------
sys.path.insert(0, os.path.abspath("../src"))

#------------ Project information (version read from pyproject.toml) ----------
with open(os.path.join(os.path.dirname(__file__), "..", "pyproject.toml"), "rb") as f:
	_project = tomllib.load(f)["project"]

project   = "Kalkayotl"
author    = "Javier Olivares"
copyright = "2019-{0}, Javier Olivares".format(date.today().year)
release   = _project["version"]
version   = ".".join(release.split(".")[:2])

#------------ Extensions -------------------------------------------------------
extensions = [
	"sphinx.ext.autodoc",    # API reference from the docstrings
	"sphinx.ext.napoleon",   # NumPy-style docstrings
	"sphinx.ext.mathjax",    # equations in the HTML version
	"sphinx.ext.viewcode",   # links to the highlighted source (HTML)
	"myst_parser",           # chapters written in Markdown
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build"]

myst_enable_extensions = ["dollarmath", "amsmath", "deflist"]
myst_heading_anchors = 3

#------------ Autodoc ----------------------------------------------------------
# The heavy dependencies are replaced by mock modules, so the manual can be built
# with only Sphinx, NumPy, SciPy, pandas and Matplotlib installed.
autodoc_mock_imports = ["pymc", "pytensor", "xarray", "h5py", "dill",
						"jax", "numpyro", "blackjax", "graphviz", "zero_point"]
# ArviZ is set at import time (az.rcParams[...] = ...), which needs a mock that
# supports item assignment; the real package is used when it is installed.
try:
	import arviz  # noqa: F401
except ImportError:
	from unittest.mock import MagicMock
	sys.modules["arviz"] = MagicMock()
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "undoc-members": False}

napoleon_google_docstring = False
napoleon_numpy_docstring  = True
napoleon_use_rtype        = False
napoleon_use_param        = True

#------------ HTML -------------------------------------------------------------
html_theme = "furo"
html_title = "Kalkayotl {0}".format(release)
html_static_path = ["_static"]

#------------ LaTeX / PDF ------------------------------------------------------
latex_engine = "xelatex"   # handles the Unicode symbols (κ, ω, γ, ≥) of the text
latex_documents = [
	(root_doc, "kalkayotl.tex", "Kalkayotl manual", author, "manual"),
]
latex_elements = {
	"papersize": "a4paper",
	"pointsize": "11pt",
	"fontpkg": r"""
\setmainfont{DejaVu Serif}
\setsansfont{DejaVu Sans}
\setmonofont{DejaVu Sans Mono}[Scale=0.85]
""",
	"preamble": r"""
\setcounter{tocdepth}{2}
\setlength{\headheight}{14pt}
""",
}
latex_show_urls = "footnote"
latex_use_xindy = False        # makeindex is part of every TeX distribution; xindy is not
latex_domain_indices = False   # no "Python Module Index" chapter in the PDF
