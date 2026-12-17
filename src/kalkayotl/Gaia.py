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

Gaia data-release recipes.

This module gathers every correction that depends on the Gaia data release:
parallax zero points, proper-motion and radial-velocity corrections,
uncertainty inflation, and the angular covariance of the astrometric
systematics. It depends only on numpy, pandas and scipy (plus the
gaiadr3_zeropoint package for the DR3 parallax zero point), so that it can
be imported without PyMC (e.g. by Amasijo).

Releases:
	None  : legacy behaviour. Only the constant zero_points are subtracted.
	"dr3" : Gaia (E)DR3 recipes.
		- Parallax zero point: Lindegren et al. 2021, A&A 649, A4
		  (gaiadr3_zeropoint package).
		- Bright-star proper-motion spin (G < 13): Cantat-Gaudin & Brandt 2021,
		  A&A 649, A124, Eq. (5), Table 1 and Appendix A.
		- Radial velocities: Katz et al. 2023, A&A 674, A5, Eq. (5) (cool stars),
		  Blomme et al. 2023, A&A 674, A7, Eq. (1) (hot stars), and
		  Babusiaux et al. 2023, A&A 674, A32, Sect. 2.1, Fig. 8 (uncertainties).
		- Angular covariance: Lindegren et al. 2021, A&A 649, A2, Eqs. (24)-(25).
	"dr4" : Gaia DR4 recipes.
		- Parallax bias: the per-source tentative_parallax_bias column of
		  Lindegren et al. 2026, "Gaia Data Release 4. A tentative recipe for the
		  parallax bias versus magnitude, colour, and position", A&A (in press),
		  doi:10.1051/0004-6361/202661211.
		- Hot-star radial velocities: flagged with the thresholds of
		  Blomme et al. 2026 (Sect. 4.5).
		- Angular covariance of the parallax systematics that remain after
		  subtracting the bias: Lindegren et al. 2026, App. E, Eqs. (E.4)-(E.14).
		  It reproduces their Table 5 (RMS of 2.0-4.8 muas for G* <= 17). Their
		  Sect. 6.3 states that the formal uncertainty of the bias function
		  (sigma_Z) is already contained in this covariance.
		- Angular covariance of the proper-motion systematics: no DR4 function
		  has been published. The DR3 function (Lindegren et al. 2021, A&A 649,
		  A2, Eq. 25) is scaled by pm_cov_scale, the squared ratio of the DR4 and
		  DR3 RMS of the quasar proper-motion systematics in Table 12 of
		  Hernandez et al. 2026, "Gaia Data Release 4: The astrometric solution",
		  arXiv:2612.03167: (3.2/8.0)^2 = 0.16 on scales > 10 deg and
		  (4.1/13.4)^2 = 0.094 on scales > 1 deg (their Sect. 7.5 quotes an RMS
		  reduced by a factor 0.3-0.4).
		- Uncertainty inflation (not applied by default): eta ~ 1.07 for the
		  parallaxes (Lindegren et al. 2026, Sect. 6.3, from quasars). Hernandez
		  et al. 2026 (Sect. 7.4) find the formal uncertainties generally
		  underestimated by 1.05-1.3, but give no general prescription and no
		  value specific to the proper motions.
		The magnitude-dependent RV offset and the RV uncertainty correction are
		already applied in the DR4 archive (Blomme et al. 2026, App. B.3).
'''
import warnings
from copy import deepcopy
import numpy as np
from numpy.polynomial import legendre
from scipy.special import j0

RELEASES = [None,"dr3","dr4"]

#================================ Defaults ======================================
# All angles in degrees, parallaxes in mas, proper motions in mas/yr, RVs in km/s.
DEFAULT_ARGS = {
	None:{
		"corr_func":"Lindegren+2020",
		},
	"dr3":{
		"corr_func":"Lindegren+2020",
		"missing_bias":"median",      # "median", "drop" or "error"
		"sigma_Z":0.0,                # [mas] shared uncertainty of the zero point
		"inflation":{"parallax":1.0,"pm":1.0},
		"pm_correction":True,         # Cantat-Gaudin & Brandt 2021
		"rv_corrections":True,        # Katz+2023, Blomme+2023, Babusiaux+2023
		"jitter_max":1e-6,            # [mas^2] largest diagonal term allowed
		},
	"dr4":{
		"corr_func":"Lindegren+2026",
		"missing_bias":"median",      # "median", "drop" or "error"
		"sigma_Z":0.0,                # [mas] Lindegren+2026 Sect. 6.3: the bias uncertainty is already contained
		                              # in the Eq. (E.14) covariance and must not be added separately.
		                              # (Was 0.0016, sigma_Z,1 at G*=20 of their Table 5, until 17 Dec 2026.)
		"bias_units":"mas",           # units of tentative_parallax_bias: "mas" or "uas"
		"inflation":{"parallax":1.0,"pm":1.0},
		"hot_rv":"drop",              # "drop", "inflate" or "keep" (all_source_rvs input only)
		"sigma_hot":None,             # [km/s] extra RV error when hot_rv="inflate"
		"pm_cov_scale":0.16,          # DR4/DR3 variance ratio of the PM systematics: squared RMS ratios of the
		                              # quasars in Hernandez+2026 Table 12 (0.16 at > 10 deg, 0.094 at > 1 deg)
		"jitter_max":1e-6,            # [mas^2] largest diagonal term allowed
		},
	}

#------ Published values reported (not applied) ----------------
PUBLISHED_INFLATION = {
	"dr4":{"parallax":1.07}, # eta of Lindegren+2026 Sect. 6.3 (quasars). No value published for the PMs.
	}
PUBLISHED_INFLATION_NOTE = {
	"dr4":"Formal uncertainties are generally underestimated by 1.05-1.3 (Hernandez et al. 2026, Sect. 7.4).",
	}

#------ Cantat-Gaudin & Brandt 2021, Table 1 [G_min, G_max, wX, wY, wZ] in muas/yr --
CGB21_TABLE1 = np.array([
	[ 0.0 , 9.0  , 18.4, 33.8, -11.3],
	[ 9.0 , 9.5  , 14.0, 30.7, -19.4],
	[ 9.5 , 10.0 , 12.8, 31.4, -11.8],
	[10.0 , 10.5 , 13.6, 35.7, -10.5],
	[10.5 , 11.0 , 16.2, 50.0,   2.1],
	[11.0 , 11.5 , 19.4, 59.9,   0.2],
	[11.5 , 11.75, 21.8, 64.2,   1.0],
	[11.75, 12.0 , 17.7, 65.6,  -1.9],
	[12.0 , 12.25, 21.3, 74.8,   2.1],
	[12.25, 12.5 , 25.7, 73.6,   1.0],
	[12.5 , 12.75, 27.3, 76.6,   0.5],
	[12.75, 13.0 , 34.9, 68.9,  -2.9]])

#------ Babusiaux et al. 2023, Fig. 8: f = a + b g + c g^2 -----------
BABUSIAUX23 = {
	"faint":(16.554,-2.4899,0.09933),  # G_RVS > 12
	"bright":(0.318,0.3884,-0.02778),  # G_RVS < 12
	}

#------ Katz et al. 2023, Eq. 5 (subtracted for Teff < 8500 K, G_RVS >= 11) --
KATZ23 = (0.02755,-0.55863,2.81129)

#------ Blomme et al. 2023, Eq. 1 ---------------------------------------
BLOMME23 = {"a":7.98,"b":1.135,"teff":(8500.,14500.),"grvs":(6.,12.)}

#------ Blomme et al. 2026, Sect. 4.5: DR4 hot-star thresholds -----------
DR4_HOT = {"grvs_limit":12.0,"teff_bright":14500.,"teff_faint":8500.}
#================================================================================

#============================== Columns ==========================================
def columns(release,dimension,indep_measures=False):
	"""Extra columns needed by a data release, besides the Gaia observables.

	Parameters
	----------
	release : {None, "dr3", "dr4"}
	    Gaia data release.
	dimension : {1, 3, 6}
	    Dimension of the model.
	indep_measures : bool, default False
	    If True the angular covariances are not computed, so the DR4 columns they
	    need (``phot_g_mean_mag``, ``ecl_lat``) are not required.

	Returns
	-------
	required : list of str
	    Columns that must be present.
	optional : list of str
	    Columns used when present (``grvs_mag``, ``rv_template_teff`` in 6D).
	"""
	assert release in RELEASES, "Error: release must be one of {0}".format(RELEASES)
	required = []
	optional = []
	if release == "dr3":
		required = ["phot_g_mean_mag","nu_eff_used_in_astrometry","pseudocolour",
					"ecl_lat","astrometric_params_solved"]
		if dimension == 6:
			optional = ["grvs_mag","rv_template_teff"]
	elif release == "dr4":
		required = ["tentative_parallax_bias"]
		if not indep_measures:
			required += ["phot_g_mean_mag","ecl_lat"]
		if dimension == 6:
			# rv_template_teff is only in all_source_rvs: gaia_source holds valid RVs only
			optional = ["grvs_mag","rv_template_teff"]
	return required,optional

def resolve_args(release,release_args=None):
	"""Merges the user's ``release_args`` with the defaults of the release.

	Parameters
	----------
	release : {None, "dr3", "dr4"}
	    Gaia data release.
	release_args : dict, optional
	    Overrides of ``DEFAULT_ARGS[release]``. ``inflation`` may give only one of
	    its keys (``parallax``, ``pm``).

	Returns
	-------
	dict
	    The parameters to use.

	Raises
	------
	AssertionError
	    If a key is unknown for the release or a value is not valid (e.g.
	    ``hot_rv="inflate"`` without a positive ``sigma_hot``).
	"""
	assert release in RELEASES, "Error: release must be one of {0}".format(RELEASES)
	args = deepcopy(DEFAULT_ARGS[release])
	if release_args is None:
		return args
	assert isinstance(release_args,dict), "Error: release_args must be a dictionary"
	unknown = set(release_args.keys()) - set(args.keys())
	assert len(unknown) == 0, "Error: unknown release_args for release {0}: {1}".format(release,sorted(unknown))
	for key,val in release_args.items():
		if key == "inflation":
			assert isinstance(val,dict), "Error: inflation must be a dictionary"
			assert set(val.keys()).issubset(set(["parallax","pm"])),\
			"Error: inflation keys must be parallax and/or pm"
			args["inflation"].update(val)
		else:
			args[key] = val
	if "missing_bias" in args:
		assert args["missing_bias"] in ["median","drop","error"],\
		"Error: missing_bias must be median, drop or error"
	if "hot_rv" in args:
		assert args["hot_rv"] in ["drop","inflate","keep"],\
		"Error: hot_rv must be drop, inflate or keep"
		if args["hot_rv"] == "inflate":
			assert args["sigma_hot"] is not None and args["sigma_hot"] > 0.0,\
			"Error: hot_rv='inflate' requires a positive sigma_hot [km/s]"
	return args
#=================================================================================

#============================ Corrections ========================================
def dr3_parallax_zero_point(data):
	"""Gaia DR3 parallax zero point of Lindegren et al. (2021), source by source.

	Computed with the official ``gaiadr3-zeropoint`` package.

	Parameters
	----------
	data : pandas.DataFrame
	    Must contain ``phot_g_mean_mag``, ``nu_eff_used_in_astrometry``,
	    ``pseudocolour``, ``ecl_lat`` and ``astrometric_params_solved``.

	Returns
	-------
	ndarray
	    Zero point in mas, to be subtracted from the parallaxes. NaN for sources
	    whose ``astrometric_params_solved`` is not 31 or 95.
	"""
	try:
		from zero_point import zpt
	except ImportError as e:
		raise ImportError("The DR3 recipe needs the gaiadr3_zeropoint package: pip install gaiadr3-zeropoint") from e
	zpt.load_tables()

	aps = data["astrometric_params_solved"].to_numpy(dtype=float)
	ok  = np.isin(aps,[31,95])
	zp  = np.full(len(data),np.nan)
	if np.any(ok):
		with warnings.catch_warnings(record=True) as caught:
			warnings.simplefilter("always")
			zp[ok] = zpt.get_zpt(
				data["phot_g_mean_mag"].to_numpy(dtype=float)[ok],
				data["nu_eff_used_in_astrometry"].to_numpy(dtype=float)[ok],
				data["pseudocolour"].to_numpy(dtype=float)[ok],
				data["ecl_lat"].to_numpy(dtype=float)[ok],
				aps[ok],
				_warnings=True)
		for w in caught:
			print("WARNING (gaiadr3_zeropoint): {0}".format(" ".join(str(w.message).split())))
	return zp

def _fill_missing_bias(data,bias,policy,report):
	"""Applies the ``missing_bias`` policy ("median", "drop" or "error") to the sources without parallax bias. Returns ``(data, bias)``.
	"""
	missing = ~np.isfinite(bias)
	n_missing = int(missing.sum())
	report["n_missing_bias"] = n_missing
	if n_missing == 0:
		return data,bias
	if policy == "error":
		raise ValueError("Error: {0} sources have no parallax bias: {1}".format(
			n_missing,list(data.index[missing])))
	elif policy == "drop":
		print("WARNING: dropping {0} sources without parallax bias.".format(n_missing))
		report["dropped_missing_bias"] = list(map(str,data.index[missing]))
		keep = ~missing
		return data.loc[keep].copy(),bias[keep]
	else:
		assert np.any(~missing), "Error: no source has a parallax bias value."
		median = np.nanmedian(bias)
		print("WARNING: {0} sources without parallax bias get the median of the rest: {1:.4f} mas.".format(
			n_missing,median))
		report["median_bias_mas"] = float(median)
		bias = bias.copy()
		bias[missing] = median
		return data,bias

def cgb21_pm_correction(ra,dec,g):
	"""Bright-star proper-motion correction of Cantat-Gaudin & Brandt (2021).

	Eq. (5) and Appendix A, with the spin components of their Table 1.

	Parameters
	----------
	ra, dec : array_like
	    Positions in degrees.
	g : array_like
	    G magnitudes.

	Returns
	-------
	dpmra, dpmdec : ndarray
	    Corrections in mas/yr, to be subtracted from the (E)DR3 proper motions.
	    Zero for G >= 13 or missing G.
	"""
	ra  = np.deg2rad(np.asarray(ra,dtype=float))
	dec = np.deg2rad(np.asarray(dec,dtype=float))
	g   = np.asarray(g,dtype=float)
	wx = np.zeros_like(g)
	wy = np.zeros_like(g)
	wz = np.zeros_like(g)
	for gmin,gmax,x,y,z in CGB21_TABLE1:
		idx = (g >= gmin) & (g < gmax)
		wx[idx],wy[idx],wz[idx] = x,y,z
	dpmra  = -np.sin(dec)*np.cos(ra)*wx - np.sin(dec)*np.sin(ra)*wy + np.cos(dec)*wz
	dpmdec =  np.sin(ra)*wx - np.cos(ra)*wy
	return dpmra/1000.,dpmdec/1000.

def katz23_rv_correction(grvs,teff):
	"""Radial-velocity offset of Katz et al. (2023), Eq. (5), for Gaia DR3.

	Parameters
	----------
	grvs : array_like
	    ``grvs_mag``.
	teff : array_like
	    ``rv_template_teff`` in K.

	Returns
	-------
	correction : ndarray
	    Offset in km/s, to be subtracted from ``radial_velocity``. Zero unless
	    Teff < 8500 K and grvs_mag >= 11.
	used : ndarray of bool
	    Sources to which the correction applies.
	"""
	grvs = np.asarray(grvs,dtype=float)
	teff = np.asarray(teff,dtype=float)
	a,b,c = KATZ23
	corr = a*grvs**2 + b*grvs + c
	use  = (teff < 8500.) & (grvs >= 11.)
	return np.where(use,corr,0.0),use

def blomme23_rv_correction(grvs,teff):
	"""Radial-velocity offset of hot stars of Blomme et al. (2023), Eq. (1), for Gaia DR3.

	The corrected velocity is RV - 7.98 + 1.135 grvs_mag, for
	8500 K <= Teff <= 14500 K and 6 <= grvs_mag <= 12.

	Parameters
	----------
	grvs : array_like
	    ``grvs_mag``.
	teff : array_like
	    ``rv_template_teff`` in K.

	Returns
	-------
	offset : ndarray
	    Offset in km/s, to be subtracted from ``radial_velocity``; zero outside
	    the ranges above.
	used : ndarray of bool
	    Sources to which the correction applies.
	"""
	grvs = np.asarray(grvs,dtype=float)
	teff = np.asarray(teff,dtype=float)
	offset = BLOMME23["a"] - BLOMME23["b"]*grvs
	use = ((teff >= BLOMME23["teff"][0]) & (teff <= BLOMME23["teff"][1]) &
		   (grvs >= BLOMME23["grvs"][0]) & (grvs <= BLOMME23["grvs"][1]))
	return np.where(use,offset,0.0),use

def babusiaux23_rv_error_factor(grvs):
	"""Factor of the Gaia DR3 radial-velocity uncertainties (Babusiaux et al. 2023, Sect. 2.1, Fig. 8).

	A quadratic function of grvs_mag, with different coefficients for
	grvs_mag < 12 and grvs_mag >= 12.

	Parameters
	----------
	grvs : array_like
	    ``grvs_mag``.

	Returns
	-------
	ndarray
	    Factor multiplying ``radial_velocity_error``; 1 where grvs_mag is missing.
	"""
	grvs = np.asarray(grvs,dtype=float)
	af,bf,cf = BABUSIAUX23["faint"]
	ab,bb,cb = BABUSIAUX23["bright"]
	f = np.where(grvs >= 12.,af + bf*grvs + cf*grvs**2,ab + bb*grvs + cb*grvs**2)
	return np.where(np.isfinite(grvs),f,1.0)

def dr4_hot_star_flag(grvs,teff):
	"""Invalid radial velocities of hot stars in Gaia DR4 (Blomme et al. 2026, Sect. 4.5).

	A radial velocity is invalid when grvs_mag <= 12 and rv_template_teff > 14500 K,
	or grvs_mag > 12 and rv_template_teff > 8500 K. These velocities are published
	in ``all_source_rvs`` but not in ``gaia_source``. A missing grvs_mag uses the
	stricter 8500 K threshold.

	Parameters
	----------
	grvs : array_like
	    ``grvs_mag``.
	teff : array_like
	    ``rv_template_teff`` in K (a column of ``all_source_rvs``).

	Returns
	-------
	hot : ndarray of bool
	    Invalid hot-star velocities.
	unknown : ndarray of bool
	    Sources without ``rv_template_teff``.
	"""
	grvs = np.asarray(grvs,dtype=float)
	teff = np.asarray(teff,dtype=float)
	bright = grvs <= DR4_HOT["grvs_limit"]
	limit  = np.where(bright,DR4_HOT["teff_bright"],DR4_HOT["teff_faint"])
	hot    = np.isfinite(teff) & (teff > limit)
	unknown = ~np.isfinite(teff)
	return hot,unknown

def apply_corrections(data,release,dimension,zero_points=None,release_args=None):
	"""Applies the corrections of a Gaia data release to a table of observables.

	The corrections are applied in this order: parallax bias (DR3 zero point or
	DR4 ``tentative_parallax_bias``), constant zero points (legacy only),
	proper-motion and radial-velocity recipes (6D), invalid hot-star radial
	velocities (DR4, ``all_source_rvs`` input), and uncertainty inflation.

	Parameters
	----------
	data : pandas.DataFrame
	    Gaia observables, with the columns listed by :func:`columns`, indexed by
	    source identifier.
	release : {None, "dr3", "dr4"}
	    Gaia data release.
	dimension : {1, 3, 6}
	    Dimension of the model.
	zero_points : dict, optional
	    Constant offsets per observable. Only with ``release=None``.
	release_args : dict, optional
	    Overrides of the release defaults (see :func:`resolve_args`).

	Returns
	-------
	data : pandas.DataFrame
	    Corrected copy of the input. Sources may be dropped with
	    ``missing_bias="drop"``.
	args : dict
	    The parameters actually used.
	report : dict
	    What was applied and to how many sources, recorded in
	    ``Run_configuration.json``.
	"""
	assert release in RELEASES, "Error: release must be one of {0}".format(RELEASES)
	args   = resolve_args(release,release_args)
	data   = data.copy()
	report = {"release":release}

	#===================== Legacy =====================================
	if release is None:
		if zero_points is not None:
			assert isinstance(zero_points,dict), "Error: zero_points must be a dictionary"
			for key,val in zero_points.items():
				if key in data.columns:
					print("Subtracting zero-point value of {0:2.3f} to {1}.".format(val,key))
					data[key] -= val
			report["zero_points"] = dict(zero_points)
		return data,args,report
	#==================================================================

	if zero_points is not None and len(zero_points) > 0:
		raise ValueError("Error: zero_points are only applied with release=None. "+
			"The {0} recipes replace them.".format(release))

	#=============== Parallax bias ===================================
	if release == "dr3":
		bias = dr3_parallax_zero_point(data)
		report["parallax_bias"] = "Lindegren+2021"
	else:
		bias = data["tentative_parallax_bias"].to_numpy(dtype=float)
		if args["bias_units"] == "uas":
			bias = 1e-3*bias
		else:
			assert args["bias_units"] == "mas", "Error: bias_units must be mas or uas"
			if np.nanmedian(np.abs(bias)) > 1.0:
				raise ValueError("Error: tentative_parallax_bias looks like microarcseconds "+
					"(median |bias| > 1 mas). Set release_args['bias_units']='uas'.")
		report["parallax_bias"] = "tentative_parallax_bias"

	data,bias = _fill_missing_bias(data,bias,args["missing_bias"],report)
	data["parallax"] -= bias
	report["parallax_bias_median_mas"] = float(np.median(bias))
	print("Parallax bias subtracted ({0}): median {1:.4f} mas.".format(
		report["parallax_bias"],report["parallax_bias_median_mas"]))
	#==================================================================

	#=============== Proper motions and radial velocities =============
	if dimension == 6:
		has_grvs = "grvs_mag" in data.columns
		has_teff = "rv_template_teff" in data.columns
		has_rv = np.isfinite(data["radial_velocity"].to_numpy(dtype=float))

		if release == "dr3" and args["pm_correction"]:
			dpmra,dpmdec = cgb21_pm_correction(data["ra"],data["dec"],data["phot_g_mean_mag"])
			data["pmra"]  -= dpmra
			data["pmdec"] -= dpmdec
			report["n_pm_corrected"] = int(np.sum((dpmra != 0.0) | (dpmdec != 0.0)))
			print("Bright-star proper-motion correction applied to {0} sources.".format(report["n_pm_corrected"]))

		if release == "dr3":
			if not (has_grvs and has_teff):
				print("WARNING: grvs_mag and/or rv_template_teff missing: the DR3 RV recipes are skipped. "+
					"Both columns are in DR3 gaia_source.")
				report["rv_recipes"] = "skipped (missing columns)"

			elif args["rv_corrections"]:
				grvs = data["grvs_mag"].to_numpy(dtype=float)
				teff = data["rv_template_teff"].to_numpy(dtype=float)
				katz,use_k   = katz23_rv_correction(grvs,teff)
				blom,use_b   = blomme23_rv_correction(grvs,teff)
				factor       = babusiaux23_rv_error_factor(grvs)
				data["radial_velocity"]       -= katz + blom
				data["radial_velocity_error"] *= factor
				report["n_rv_katz23"]    = int(np.sum(use_k & has_rv))
				report["n_rv_blomme23"]  = int(np.sum(use_b & has_rv))
				report["n_rv_babusiaux23"] = int(np.sum(np.isfinite(grvs) & has_rv))
				print("DR3 RV corrections: Katz+2023 {0}, Blomme+2023 {1}, Babusiaux+2023 {2} sources.".format(
					report["n_rv_katz23"],report["n_rv_blomme23"],report["n_rv_babusiaux23"]))

		elif release == "dr4":
			if not has_teff:
				#---- gaia_source input: the invalid (hot-star) RVs are already excluded ----
				print("NOTE: no rv_template_teff column, so the RVs are taken to come from DR4 gaia_source, "+
					"which holds only valid RVs: the hot-star filter is not needed. "+
					"For RVs from all_source_rvs, add its rv_template_teff column (join on source_id).")
				report["hot_rv"] = "not applicable (gaia_source: valid RVs only)"
			else:
				grvs = data["grvs_mag"] if has_grvs else np.full(len(data),np.nan)
				hot,unknown = dr4_hot_star_flag(grvs,data["rv_template_teff"])
				hot     = hot & has_rv
				unknown = unknown & has_rv
				report["n_rv_hot"] = int(hot.sum())
				report["n_rv_teff_unknown"] = int(unknown.sum())
				report["hot_rv"] = args["hot_rv"]
				if not has_grvs:
					print("WARNING: grvs_mag missing: the stricter 8500 K hot-star threshold is used for all RVs.")
				if hot.any():
					if args["hot_rv"] == "drop":
						data.loc[hot,["radial_velocity","radial_velocity_error"]] = np.nan
					elif args["hot_rv"] == "inflate":
						data.loc[hot,"radial_velocity_error"] = np.sqrt(
							data.loc[hot,"radial_velocity_error"]**2 + args["sigma_hot"]**2)
				print("DR4 hot-star RVs (all_source_rvs): {0} invalid ({1}), {2} without rv_template_teff.".format(
					report["n_rv_hot"],args["hot_rv"],report["n_rv_teff_unknown"]))
	#==================================================================

	#=============== Uncertainty inflation ============================
	inflation = args["inflation"]
	targets = {"parallax":["parallax_error"],"pm":["pmra_error","pmdec_error"]}
	for key,cols in targets.items():
		if inflation[key] != 1.0:
			for col in cols:
				if col in data.columns:
					data[col] *= inflation[key]
			print("Inflating {0} uncertainties by {1}.".format(key,inflation[key]))
	if release in PUBLISHED_INFLATION and all(v == 1.0 for v in inflation.values()):
		print("NOTE: formal uncertainties not inflated. Published {0} values: {1}. {2}".format(
			release,PUBLISHED_INFLATION[release],PUBLISHED_INFLATION_NOTE.get(release,"")))
	report["inflation"] = dict(inflation)
	#==================================================================

	return data,args,report
#=================================================================================

#========================= Angular covariances ===================================
def CovariancePM(a,case,scale=1.0):
	"""Angular covariance of the proper-motion systematics.

	Parameters
	----------
	a : array_like
	    Angular separations in degrees.
	case : str
	    The covariance function: "Lindegren+2018" (Eq. 18 of Lindegren et al.
	    2018), "Vasiliev+2019", "Lindegren+2020" (Eq. 25 of Lindegren et al. 2021,
	    Gaia EDR3) or "Lindegren+2026". No proper-motion covariance has been
	    published for Gaia DR4 (Lindegren et al. 2026 treat only the parallaxes),
	    so "Lindegren+2026" uses the EDR3 function, scaled by ``scale``.
	scale : float, default 1.0
	    Factor multiplying the covariance. For DR4, ``pm_cov_scale``: the
	    DR4/DR3 variance ratio derived from the quasar RMS of Table 12 of
	    Hernandez et al. (2026, arXiv:2612.03167).

	Returns
	-------
	ndarray
	    Covariance in (mas/yr)^2, with the shape of ``a``.
	"""
	if case == "Lindegren+2018":
		'''
		Assumes that the covariance is given by Eq. 18 of Lindegren et al. 2018.
		'''
		result = 0.0008*np.exp(-a/20.0)

	elif case == "Vasiliev+2019":
		'''
		Assumes that the covariance is given by Eq. 1 of Vasiliev et al. 2018.
		'''
		result = 0.0008*np.exp(-a/20.0) + 0.004*np.sinc((a/0.5)+0.25)

	elif case in ["Lindegren+2020","Lindegren+2026"]:
		'''
		Eq. 25 of Lindegren et al. 2021, A&A 649, A2 (Gaia EDR3: The astrometric solution):
		V_mu(theta) = 292 muas^2 yr^-2 exp(-theta/12 deg).
		The key "Lindegren+2020" is kept for backward compatibility (arXiv:2012.03380, Dec 2020).
		For "Lindegren+2026" (DR4) no proper-motion covariance has been published:
		the DR3 function is used, scaled by the variance ratio given in scale
		(squared DR4/DR3 RMS ratio of Hernandez et al. 2026, Table 12).
		'''
		result = 0.000292*np.exp(-a/12.0)

	else:
		raise ValueError("Correlation reference not valid: {0}".format(case))

	return scale*result

def _legendre(l,x):
	"""Legendre polynomial of degree ``l`` evaluated at ``x``.
	"""
	c = np.zeros(l+1)
	c[l] = 1.0
	return legendre.legval(x,c)

def lindegren26_parallax_covariance(theta,g_star,ecl_lat):
	"""Angular covariance of the Gaia DR4 parallax systematics (Lindegren et al. 2026, App. E).

	Covariance of the parallax systematics that remain after subtracting
	``tentative_parallax_bias``, Eqs. (E.4)-(E.14) of Lindegren et al. (2026,
	A&A, doi:10.1051/0004-6361/202661211): a quasar term A (Legendre P4, P5
	and damped P9) and a Magellanic-Cloud term B (damped J0), with amplitudes
	that depend on the G magnitude and ecliptic latitude of each source. The
	square root of the diagonal reproduces their Table 5 (2.0-4.8 muas for
	G* <= 17, 5.7-10.7 muas at G* = 20). Following their Sect. 6.3, this
	covariance already contains the formal uncertainty of the bias function.
	The paper uses G*, which is brighter than ``phot_g_mean_mag`` by 0.00356
	mag on average; ``phot_g_mean_mag`` is used here.

	Parameters
	----------
	theta : array_like, shape (N, N)
	    Angular separations in degrees.
	g_star : array_like, shape (N,)
	    G magnitudes.
	ecl_lat : array_like, shape (N,)
	    Ecliptic latitudes in degrees.

	Returns
	-------
	ndarray, shape (N, N)
	    Covariance in mas^2.
	"""
	theta   = np.asarray(theta,dtype=float)
	g_star  = np.asarray(g_star,dtype=float)
	ecl_lat = np.asarray(ecl_lat,dtype=float)
	assert np.all(np.isfinite(g_star)), "Error: the DR4 parallax covariance needs phot_g_mean_mag for every source."
	assert np.all(np.isfinite(ecl_lat)), "Error: the DR4 parallax covariance needs ecl_lat for every source."

	x = np.cos(np.deg2rad(theta))
	#------------ Shapes (E.4) and (E.7) ----------------------------
	A = (0.12*_legendre(4,x) + 0.18*_legendre(5,x) +
		 0.70*_legendre(9,x)*np.exp(-theta/20.0))
	B = j0(6.37*theta)*np.exp(-theta/10.0)
	#----------------------------------------------------------------

	#----------- Amplitudes (E.5), (E.6), (E.8), (E.9) [muas^2] ------
	V_A = np.sqrt(11.0**2 + 10.0**(1.4*(g_star - 17.96)))
	V_B = np.sqrt( 3.0**2 + 10.0**(1.4*(g_star - 17.9)))
	low = np.abs(ecl_lat) < 45.0
	D_A = np.where(low,1.4,0.1)
	D_B = np.where(low,2.5,1.0)
	S_A = np.sqrt(D_A*V_A)
	S_B = np.sqrt(D_B*V_B)
	#----------------------------------------------------------------

	#----------- Covariance (E.14) [muas^2 -> mas^2] -----------------
	V = np.outer(S_A,S_A)*A + np.outer(S_B,S_B)*B
	return 1e-6*V

def CovarianceParallax(a,case,g_star=None,ecl_lat=None):
	"""Angular covariance of the parallax systematics.

	Parameters
	----------
	a : array_like
	    Angular separations in degrees.
	case : str
	    The covariance function: "Lindegren+2018" (Eq. 16 of Lindegren et al.
	    2018), "Vasiliev+2019", "Lindegren+2020" (Eq. 24 of Lindegren et al. 2021,
	    Gaia EDR3) or "Lindegren+2026" (Gaia DR4, see
	    :func:`lindegren26_parallax_covariance`).
	g_star, ecl_lat : array_like, optional
	    G magnitudes and ecliptic latitudes (degrees) of the sources; needed by
	    "Lindegren+2026".

	Returns
	-------
	ndarray
	    Covariance in mas^2, with the shape of ``a``.
	"""
	if case == "Lindegren+2018":
		'''
		Assumes that the covariance is given by Eq. 16 of Lindegren et al. 2018.
		'''
		result = 0.000285*np.exp(-a/14.0)

	elif case == "Vasiliev+2019":
		'''
		Assumes that the covariance is given by Vasiliev et al. 2018.
		'''
		result = 0.0003*np.exp(-a/20.0) + 0.002*np.sinc((a/0.5)+0.25)

	elif case == "Lindegren+2020":
		'''
		Eq. 24 of Lindegren et al. 2021, A&A 649, A2 (Gaia EDR3: The astrometric solution):
		V_parallax(theta) = 142 muas^2 exp(-theta/16 deg).
		The key "Lindegren+2020" is kept for backward compatibility (arXiv:2012.03380, Dec 2020).
		'''
		result = 0.000142*np.exp(-a/16.0)

	elif case == "Lindegren+2026":
		'''
		Lindegren et al. 2026 (Gaia DR4), Appendix E. Needs G and ecliptic latitude per source.
		'''
		assert g_star is not None and ecl_lat is not None,\
		"Error: Lindegren+2026 needs g_star and ecl_lat"
		result = lindegren26_parallax_covariance(a,g_star,ecl_lat)

	else:
		raise ValueError("Correlation reference not valid: {0}".format(case))

	return result

def covariances(theta,data,args,dimension):
	"""Covariance matrices of the parallax and proper-motion systematics between sources.

	The uncertainty of the zero point shared by all sources (``sigma_Z``) is added
	to every pair of parallaxes. It is 0 by default for DR4 because Lindegren
	et al. (2026, Sect. 6.3) state that this uncertainty is already contained
	in their covariance (Eq. E.14).

	Parameters
	----------
	theta : array_like, shape (N, N)
	    Angular separations between the sources, in degrees.
	data : pandas.DataFrame
	    The sources; DR4 needs ``phot_g_mean_mag`` and ``ecl_lat``.
	args : dict
	    Release parameters (see :func:`resolve_args`): ``corr_func``,
	    ``sigma_Z`` and ``pm_cov_scale``.
	dimension : {1, 3, 6}
	    Dimension of the model.

	Returns
	-------
	cov_plx : ndarray, shape (N, N)
	    Parallax covariance in mas^2.
	cov_pm : ndarray, shape (N, N), or None
	    Proper-motion covariance in (mas/yr)^2; None unless ``dimension`` is 6.
	"""
	case = args["corr_func"]
	if case == "Lindegren+2026":
		cov_plx = CovarianceParallax(theta,case,
					g_star=data["phot_g_mean_mag"].to_numpy(dtype=float),
					ecl_lat=data["ecl_lat"].to_numpy(dtype=float))
	else:
		cov_plx = CovarianceParallax(theta,case)

	sigma_Z = args.get("sigma_Z",0.0)
	if sigma_Z > 0.0:
		cov_plx = cov_plx + sigma_Z**2

	cov_pm = None
	if dimension == 6:
		scale = args.get("pm_cov_scale",1.0) if case == "Lindegren+2026" else 1.0
		cov_pm = CovariancePM(theta,case,scale=scale)

	return cov_plx,cov_pm

def make_positive_definite(cov,jitter_max,name="covariance"):
	"""Makes a covariance matrix positive definite, if needed, with a small diagonal term.

	The matrix is tested with a Cholesky decomposition. If it fails, a diagonal
	term starting at 1e-12 is added and increased tenfold until the
	decomposition succeeds or the term exceeds ``jitter_max``.

	Parameters
	----------
	cov : ndarray, shape (N, N)
	    Covariance matrix.
	jitter_max : float
	    Largest diagonal term allowed, in the units of ``cov``.
	name : str, default "covariance"
	    Name used in the messages.

	Returns
	-------
	cov : ndarray
	    The (possibly modified) matrix.
	jitter : float
	    The diagonal term added (0 if none).

	Raises
	------
	ValueError
	    If the matrix is not positive definite even with ``jitter_max``.
	"""
	try:
		np.linalg.cholesky(cov)
		return cov,0.0
	except np.linalg.LinAlgError:
		pass
	jitter = 1e-12
	while jitter <= jitter_max:
		try:
			cov_j = cov + jitter*np.eye(cov.shape[0])
			np.linalg.cholesky(cov_j)
			print("WARNING: {0} matrix made positive definite with a diagonal term of {1:.1e}.".format(name,jitter))
			return cov_j,jitter
		except np.linalg.LinAlgError:
			jitter *= 10.0
	raise ValueError("Error: the {0} matrix is not positive definite even after a diagonal term of {1:.1e}.".format(
		name,jitter_max))
#=================================================================================
