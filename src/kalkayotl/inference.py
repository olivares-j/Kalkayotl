'''
Copyright 2019 Javier Olivares Romero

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
from __future__ import absolute_import, unicode_literals, print_function
import os
import sys
import json
import random
import pymc as pm
from pymc.variational import callbacks as pm_callbacks
import numpy as np
import pandas as pn
import xarray
import warnings
import arviz as az
import h5py
import dill
import scipy.stats as st
from scipy.linalg import inv as inverse
from string import ascii_uppercase
import pytensor.tensor as at
from typing import cast
import string
from scipy.special import gamma,logsumexp
from copy import deepcopy
from contextlib import redirect_stdout,contextmanager

#---------------- Matplotlib -------------------------------------
import matplotlib
matplotlib.use('PDF')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Ellipse
from matplotlib.colors import TwoSlopeNorm,Normalize
from matplotlib import lines as mlines
import matplotlib.ticker as ticker
#------------------------------------------------------------------

#------------ Local libraries ------------------------------------------
from kalkayotl.Models import Model1D,Model3D6D,Model6D_linear,Model6D_age
from kalkayotl.Functions import AngularSeparation,get_principal,my_mode,circmean_deg
from kalkayotl import Gaia
from kalkayotl import Configuration
from kalkayotl import Initialization
# from kalkayotl.Evidence import Evidence1D
from kalkayotl.Transformations import astrometry_and_rv_to_phase_space
from kalkayotl.Transformations import Iden,pc2mas,mas2pc # 1D
from kalkayotl.Transformations import icrs_xyz_to_radecplx,galactic_xyz_to_radecplx #3D
from kalkayotl.Transformations import np_radecplx_to_icrs_xyz,np_radecplx_to_galactic_xyz #3D
from kalkayotl.Transformations import icrs_xyzuvw_to_astrometry_and_rv #6D
from kalkayotl.Transformations import galactic_xyzuvw_to_astrometry_and_rv #6D
from kalkayotl.Transformations import np_astrometry_and_rv_to_icrs_xyzuvw #6D
from kalkayotl.Transformations import np_astrometry_and_rv_to_galactic_xyzuvw #6D
#------------------------------------------------------------------------

az.rcParams["plot.max_subplots"] = 200

#----------- Default priors of the rotation and shear of the 6D velocity field (2 Jan 2027) -----------
# In km s-1 pc-1. loc: local Galactic field, from the Oort constants A = 15.3 and B = -11.9 km s-1 kpc-1 of
# Bovy (2017, MNRAS 468, L63). With X towards the Galactic centre and Y along the Galactic rotation,
# T_xy = A - B and T_yx = A + B, so that gamma_z = A and omega_z = B. scl: 1/sqrt(2), which gives the
# off-diagonal elements of T a standard deviation of 1, as that of kappa.
VELOCITY_TERMS = {
	"omega":{"loc":[0.0,0.0,-0.0119],"scl":0.7071},
	"gamma":{"loc":[0.0,0.0, 0.0153],"scl":0.7071}}
#-------------------------------------------------------------------------------------------------------

@contextmanager
def _tensor_names_as_given():
	"""Lets ``pytensor.tensor.tensor`` take names such as "6D::loc" (23 Dec 2026).

	``tensor()`` rejects names that NumPy can read as a dtype, but its check only catches
	``TypeError``; for names that start like a dtype code ("6D::...") NumPy raises
	``ValueError``, which escapes. pymc-extras' Pathfinder builds tensors named after the
	model variables, so every Kalkayotl model failed. Within this context the check is
	skipped; the original function is restored afterwards.
	"""
	import pytensor
	import pytensor.tensor as ptt
	from pytensor.tensor import type as ptype
	original = ptype.tensor
	def tensor(name=None,*,dtype=None,shape=None,**kwargs):
		dtype = pytensor.config.floatX if dtype is None else dtype
		return ptype.TensorType(dtype=dtype,shape=shape,**kwargs)(name=name)
	ptype.tensor = tensor
	ptt.tensor = tensor
	try:
		yield
	finally:
		ptype.tensor = original
		ptt.tensor = original

class Inference:
	"""Bayesian inference of the phase-space structure of a stellar system.

	An ``Inference`` object reads the Gaia data of the members of a stellar system,
	builds the hierarchical model, samples its posterior and analyses the result.
	The methods are called in this order: :meth:`load_data`, :meth:`setup`,
	:meth:`run`, and then :meth:`load_trace` and the analysis methods
	(:meth:`convergence`, :meth:`plot_chains`, :meth:`plot_prior_check`,
	:meth:`plot_model`, :meth:`save_statistics`, :meth:`save_samples`).

	Parameters
	----------
	dimension : {1, 3, 6}
	    Dimension of the model: distances (1), positions (3), or positions and
	    velocities (6).
	dir_out : str
	    Output directory. It must exist. All outputs, including
	    ``Run_configuration.json``, are written there.
	zero_points : dict, optional
	    Deprecated: pass the constant zero points to :meth:`load_data`.
	indep_measures : bool, default False
	    If True, the measurements of different sources are treated as independent
	    and the angular covariances of the Gaia systematics are neglected.
	reference_system : {"Galactic", "ICRS"}, default "Galactic"
	    Frame of the Cartesian positions (pc) and velocities (km/s) in 3D and 6D.
	sampling_space : {"physical", "observed"}, default "physical"
	    Space in which the sources are sampled. "observed" (parallax space) is
	    valid only in 1D. The units of the parameters and hyper-parameters given to
	    :meth:`setup` must be those of this space.
	id_name : str, default "source_id"
	    Name of the column with the source identifiers.
	precision : int, default 2
	    Number of decimals of the NumPy arrays printed on screen.
	input_statistic : str, default "mean"
	    Column read from a Kalkayotl statistics file when a parameter of
	    :meth:`setup` is given as a file name.
	**kwargs
	    Recorded in ``Run_configuration.json``; not used otherwise.

	Examples
	--------
	>>> from kalkayotl.inference import Inference
	>>> kal = Inference(dimension=6, dir_out="6D_Gaussian")
	>>> kal.load_data("members.csv", release="dr4")
	>>> kal.setup(prior="Gaussian",
	...           parameters={"location": None, "scale": None},
	...           hyper_parameters={"location": None, "scale": None, "eta": None},
	...           parametrization="central")
	>>> kal.run(tuning_iters=1000, sample_iters=1000)
	>>> kal.load_trace()
	>>> kal.save_statistics()
	"""
	def __init__(self,dimension,
				dir_out,
				zero_points=None,
				indep_measures=False,
				reference_system="Galactic",
				sampling_space="physical",
				id_name='source_id',
				precision=2,
				input_statistic="mean",
				**kwargs):
		"""Creates the inference object. See the class documentation for the parameters.
		"""
		np.set_printoptions(precision=precision,suppress=True)
		gaia_observables = ["ra","dec","parallax","pmra","pmdec","radial_velocity",
					"ra_error","dec_error","parallax_error","pmra_error","pmdec_error","radial_velocity_error",
					"ra_dec_corr","ra_parallax_corr","ra_pmra_corr","ra_pmdec_corr",
					"dec_parallax_corr","dec_pmra_corr","dec_pmdec_corr",
					"parallax_pmra_corr","parallax_pmdec_corr",
					"pmra_pmdec_corr"]

		

		assert dimension in [1,3,6], "Dimension must be 1, 3 or 6"
		if zero_points is not None:
			assert isinstance(zero_points,dict), "zero_points must be a dictionary"
			print("WARNING: zero_points in Inference() is deprecated. Pass them to load_data().")
		assert reference_system in ["ICRS","Galactic"], "Unrecognized reference system!"
		assert sampling_space in ["observed","physical"],"Unrecognized sampling space"

		self.D                = dimension 
		self.zero_points      = zero_points
		self.dir_out          = dir_out
		self.indep_measures   = indep_measures
		
		self.reference_system = reference_system
		self.sampling_space   = sampling_space
		self.input_statistic  = input_statistic

		self.file_ids         = self.dir_out+"/Identifiers.csv"
		self.file_obs         = self.dir_out+"/Observations.nc"
		self.file_chains      = self.dir_out+"/Chains.nc"
		self.file_start       = self.dir_out+"/Initialization.npz"
		self.file_start_pkl   = self.dir_out+"/Initialization.pkl" # Kalkayotl <= 2.3.0, converted on first use
		self.file_prior       = self.dir_out+"/Prior.nc"
		self.file_vi_loss     = self.dir_out+"/Initialization.png"
		self.file_config      = self.dir_out+"/"+Configuration.FILE_NAME

		#------------- Run configuration (Run_configuration.json) ---------------
		self.configuration = {
			"created":Configuration.now(),
			"versions":Configuration.versions(),
			"init":{
				"dimension":dimension,
				"dir_out":dir_out,
				"zero_points":zero_points,
				"indep_measures":indep_measures,
				"reference_system":reference_system,
				"sampling_space":sampling_space,
				"id_name":id_name,
				"precision":precision,
				"input_statistic":input_statistic,
				"kwargs":kwargs},
			}
		#-------------------------------------------------------------------------

		self.mas2deg  = 1.0/(60.*60.*1000.)

		self.idx_pma    = 3
		self.idx_pmd    = 4
		self.idx_plx    = 2

		if self.D == 1:
			index_obs   = [0,1,2,8]
			index_mu    = [2]
			index_sd    = [8]
			index_corr  = []
			self.idx_plx = 0
			index_nan   = index_obs.copy()

			coordinates = ["distance"]

		elif self.D == 3:
			index_obs  = [0,1,2,6,7,8,12,13,16]
			index_mu   = [0,1,2]
			index_sd   = [6,7,8]
			index_corr = [12,13,16]
			index_nan  = index_obs.copy()

			coordinates = ["X","Y","Z"]

		elif self.D == 6:
			index_obs  = list(range(22))
			index_mu   = [0,1,2,3,4,5]
			index_sd   = [6,7,8,9,10,11]
			index_corr = [12,13,14,15,16,17,18,19,20,21]
			idx_plx    = 2
			#---- Allow missing in radial_velocity ----
			index_nan  = index_obs.copy()
			index_nan.remove(5)
			index_nan.remove(11)

			coordinates = ["X","Y","Z","U","V","W"]

		else:
			sys.exit("Dimension not valid!")

		self.names_obs  = [gaia_observables[i] for i in index_obs]
		self.names_mu   = [gaia_observables[i] for i in index_mu]
		self.names_sd   = [gaia_observables[i] for i in index_sd]
		self.names_corr = [gaia_observables[i] for i in index_corr]
		self.names_nan  = [gaia_observables[i] for i in index_nan]
		self.names_coords = coordinates

		self.id_name = id_name
		self.dim_observables = sum([[id_name],self.names_obs],[]) 

		#============= Transformations ====================================
		if reference_system == "ICRS":
			if self.D == 3:
				self.forward  = icrs_xyz_to_radecplx
				self.backward = np_radecplx_to_icrs_xyz

			elif self.D == 6:
				self.forward  = icrs_xyzuvw_to_astrometry_and_rv
				self.backward = np_astrometry_and_rv_to_icrs_xyzuvw

			else:
				if self.sampling_space == "physical":
					self.forward  = pc2mas
					self.backward = mas2pc
				else:
					self.forward  = Iden
					self.backward = Iden
			
		elif reference_system == "Galactic":
			if self.D == 3:
				self.forward  = galactic_xyz_to_radecplx
				self.backward = np_radecplx_to_galactic_xyz

			elif self.D == 6:
				self.forward  = galactic_xyzuvw_to_astrometry_and_rv
				self.backward = np_astrometry_and_rv_to_galactic_xyzuvw

			else:
				if self.sampling_space == "physical":
					self.forward  = pc2mas
					self.backward = mas2pc
				else:
					self.forward  = Iden
					self.backward = Iden
		else:
			sys.exit("Reference system not accepted")
		#==================================================================

		if self.D in [3,6]:
			assert self.sampling_space == "physical", "3D and 6D models work only in the physical space."



	def load_data(self,file_data,
		release=None,
		release_args=None,
		zero_points=None,
		corr_func=None,
		sky_error_factor=1.e6,
		*args,
		**kwargs):
		"""Reads the data and applies the corrections of the Gaia data release.

		The input is a CSV file with one row per source and the Gaia column names.
		The columns needed depend on the dimension and on the release (see
		:func:`kalkayotl.Gaia.columns`). Sources with missing values are dropped,
		except in 6D for the radial velocity, which may be missing. The identifiers
		of the sources used are written to ``Identifiers.csv`` and the corrected data
		to ``Observations.nc``.

		Parameters
		----------
		file_data : str
		    Path to the CSV file.
		release : {None, "dr3", "dr4"}, default None
		    Gaia data release of the input data. None keeps the legacy behaviour (only
		    the constant ``zero_points`` are subtracted); "dr3" and "dr4" apply the
		    published recipes (see :func:`kalkayotl.Gaia.apply_corrections`). For DR4
		    the columns of the ``gaia_source`` table are expected.
		release_args : dict, optional
		    Overrides of the release defaults (see ``kalkayotl.Gaia.DEFAULT_ARGS``),
		    e.g. ``{"inflation": {"parallax": 1.07}}``.
		zero_points : dict, optional
		    Constant offsets subtracted from each observable, e.g.
		    ``{"parallax": -0.017}``. Only with ``release=None``.
		corr_func : str, optional
		    Angular covariance function of the systematics: "Lindegren+2018",
		    "Vasiliev+2019", "Lindegren+2020" or "Lindegren+2026". None uses the
		    default of the release. Not used with ``indep_measures=True``.
		sky_error_factor : float, default 1e6
		    Factor multiplying the ra and dec uncertainties (3D and 6D). The sky
		    positions are far more precise, in physical units, than the parallaxes, and
		    without this inflation the chains can hardly move. Nearby systems need a
		    larger factor (e.g. 1e7 for the beta Pictoris moving group).
		*args, **kwargs
		    Passed to :func:`pandas.read_csv`.

		Raises
		------
		ValueError
		    If required columns are missing, if ``zero_points`` are given together with
		    a release, or if ``release_args`` are given without a release.

		Notes
		-----
		The arguments and the corrections applied (with the number of sources affected
		by each) are recorded in the ``load_data`` section of ``Run_configuration.json``.
		"""
		assert release in Gaia.RELEASES, "Error: release must be one of {0}".format(Gaia.RELEASES)

		#------------ Zero points (also accepted from __init__, deprecated) -------
		if zero_points is None:
			zero_points = self.zero_points
		elif self.zero_points is not None and zero_points != self.zero_points:
			raise ValueError("Error: different zero_points given to Inference() and load_data().")
		if release is not None and zero_points is not None and len(zero_points) > 0:
			raise ValueError("Error: zero_points are only applied with release=None. "+
				"The {0} recipes replace them.".format(release))
		#--------------------------------------------------------------------------

		#------------ Release parameters ------------------------------------------
		if release is None and release_args is not None:
			raise ValueError("Error: release_args need a release (dr3 or dr4).")
		release_args = {} if release_args is None else dict(release_args)
		if corr_func is not None:
			release_args["corr_func"] = corr_func
		rel_args = Gaia.resolve_args(release,release_args)
		if release == "dr4" and rel_args["corr_func"] != "Lindegren+2026":
			print("WARNING: using the {0} correlation function with DR4 data.".format(rel_args["corr_func"]))
		#--------------------------------------------------------------------------

		#------- Columns ----------------------------------------------------------
		extra_req,extra_opt = Gaia.columns(release,self.D,self.indep_measures)
		header = pn.read_csv(file_data,nrows=0,*args,**kwargs).columns
		missing = [c for c in self.dim_observables + extra_req if c not in header]
		if len(missing) > 0:
			raise ValueError("Error: missing columns for release {0}: {1}".format(release,missing))
		extra_opt = [c for c in extra_opt if c in header]
		extra_cols = [c for c in extra_req + extra_opt if c not in self.dim_observables]
		#--------------------------------------------------------------------------

		#------- Reads the data ---------------------------------------------------
		data  = pn.read_csv(file_data,usecols=self.dim_observables + extra_cols,*args,**kwargs) 

		#---------- Order ----------------------------------
		data  = data.reindex(columns=self.dim_observables + extra_cols)

		#------- ID as string ----------------------------
		data[self.id_name] = data[self.id_name].astype('str')

		#----- ID as index ----------------------
		data.set_index(self.id_name,inplace=True,verify_integrity=True)

		#-------- Drop NaNs ----------------------------
		data.dropna(subset=self.names_nan,inplace=True,
						thresh=len(self.names_nan))
		#----------------------------------------------

		if self.D in [3,6]:
			if (np.any(data["ra"]> 350.0) and 
				np.any(data["ra"] < 10.0) and 
				self.reference_system == "Galactic"):
				print("Error: There are sources at both sides of the singular point 360.0 deg.")
				print("This will cause sampling errors.")
				print("Convert Right Ascension to the interval [-180,180] deg.")
				print("Make sure there are no sources close to -180 or 180 deg.")
				sys.exit()

			#--- Sky uncertainty from mas to degrees ------
			data["ra_error"]  *= self.mas2deg
			data["dec_error"] *= self.mas2deg
			#------------------------------------------

			#--- Increase uncertainty ------------------------
			data["ra_error"]  *= sky_error_factor
			data["dec_error"] *= sky_error_factor
			#-------------------------------------------------

		#---------- Release corrections and zero-points ----------
		data,self.release_args,report = Gaia.apply_corrections(data,
				release=release,
				dimension=self.D,
				zero_points=zero_points if release is None else None,
				release_args=release_args)
		self.release = release
		#---------------------------------------------------------

		#--------- Mean values -----------------------------
		mean_observed = data[self.names_mu].mean()
		if "ra" in self.names_mu:
			mean_observed["ra"] = circmean_deg(data["ra"])
		self.mean_observed = mean_observed.values
		#---------------------------------------------------

		#------------- Observed --------------------------------
		observed = data[self.names_mu].copy()
		if self.D == 6:
			observed.fillna(value={
				"radial_velocity":mean_observed["radial_velocity"]},
				inplace=True)
		observed["parallax"] = observed["parallax"].clip(1e-3,np.inf)
		self.observed = observed.to_numpy()
		assert np.all(np.isfinite(self.observed)),"Error: non finite starting point!"
		#-------------------------------------------------------

		#----- Track ID -------------
		self.ID = data.index.values
		#----------------------------

		self.n_sources,D = np.shape(data)
		if D != 2 :
			RuntimeError("Data have incorrect shape!")

		#==================== Set Mu and Sigma =========================================
		mu_data = np.zeros(self.n_sources*self.D)
		sg_data = np.zeros((self.n_sources*self.D,self.n_sources*self.D))
		idx_tru = np.triu_indices(self.D,k=1)
		if self.D == 6:
			#----- There is no correlation with r_vel ---
			idi = np.where(idx_tru[1] != 5)[0]
			idx_tru = (idx_tru[0][idi],idx_tru[1][idi])

		for i,(ID,datum) in enumerate(data.iterrows()):
			#--------------------------
			ida  = range(i*self.D,i*self.D + self.D)
			mu   = np.array(datum[self.names_mu])
			sd   = np.array(datum[self.names_sd])
			corr = np.array(datum[self.names_corr])

			#-------- Correlation matrix of uncertainties ---------------
			rho  = np.zeros((self.D,self.D))
			rho[idx_tru] = corr
			rho  = rho + rho.T + np.eye(self.D)

			#-------- Covariance matrix of uncertainties ----------------------
			sigma = np.diag(sd).dot(rho.dot(np.diag(sd)))
			
			#---------- Insert source data --------------
			mu_data[ida] = mu
			sg_data[np.ix_(ida,ida)] = sigma
		#=========================================================================

		#----- Save identifiers --------------------------
		df = pn.DataFrame(self.ID,columns=[self.id_name])
		df.to_csv(path_or_buf=self.file_ids,index=False)
		#------------------------------------------------

		#-------- Observations to InferenceData ---------------
		df = pn.DataFrame(mu_data,
			columns=["obs"],
			index=pn.MultiIndex.from_product(
			iterables=[[0],[0],self.ID,self.names_mu],
			names=['chain', 'draw','source_id','observable']))
		xdata = xarray.Dataset.from_dataframe(df)
		observed = xarray.DataTree.from_dict({"observed_data":xdata})
		with Initialization.atomic_path(self.file_obs) as tmp:
			observed.to_netcdf(tmp)
		#------------------------------------------------------

		#===================== Set correlations amongst stars ===========================
		corr_func = self.release_args["corr_func"]
		report["corr_func"] = corr_func
		report["jitter_parallax_mas2"] = 0.0
		report["jitter_pm_mas2yr2"] = 0.0
		ida_plx = [i*self.D + self.idx_plx for i in range(self.n_sources)]
		if not self.indep_measures :
			print("Using {} spatial correlation function".format(corr_func))
			#------ Obtain array of positions ------------
			positions = data[["ra","dec"]].to_numpy()

			#------ Angular separations ----------
			theta = AngularSeparation(positions)

			#------ Covariances in parallax and PM ------
			cov_plx,cov_pms = Gaia.covariances(theta,data,self.release_args,self.D)

			#-------- Test positive definiteness ------------------------------------------------
			if release is None:
				try:
					np.linalg.cholesky(cov_plx)
				except np.linalg.LinAlgError as e:
					sys.exit("Covariance matrix of parallax correlations is not positive definite!")
			else:
				cov_plx,jitter = Gaia.make_positive_definite(cov_plx,
								self.release_args["jitter_max"],name="Parallax covariance")
				report["jitter_parallax_mas2"] = jitter
			#------------------------------------------------------------------------------------

			#------ Add parallax covariance -----------------------
			sg_data[np.ix_(ida_plx,ida_plx)] += cov_plx
			#------------------------------------------------------
			
			if self.D == 6:
				#------ Covariance in PM ----------------------------
				# Same for mu_alpha and mu_delta

				#-------- Test positive definiteness ------------------------------------------------
				if release is None:
					try:
						np.linalg.cholesky(cov_pms)
					except np.linalg.LinAlgError as e:
						sys.exit("Covariance matrix of proper motions correlations is not positive definite!")
				else:
					cov_pms,jitter = Gaia.make_positive_definite(cov_pms,
								self.release_args["jitter_max"],name="Proper-motion covariance")
					report["jitter_pm_mas2yr2"] = jitter
				#------------------------------------------------------------------------------------

				#------ Add PM covariances -----------------------
				ida_pma = [i*self.D + self.idx_pma for i in range(self.n_sources)]
				ida_pmd = [i*self.D + self.idx_pmd for i in range(self.n_sources)]

				sg_data[np.ix_(ida_pma,ida_pma)] += cov_pms
				sg_data[np.ix_(ida_pmd,ida_pmd)] += cov_pms

		elif self.release_args.get("sigma_Z",0.0) > 0.0:
			#------ Independent measures: the shared zero-point uncertainty can only enter the diagonal ---
			print("WARNING: indep_measures=True: sigma_Z is added to each parallax variance "+
				"and therefore averages down instead of acting as a common offset.")
			sg_data[ida_plx,ida_plx] += self.release_args["sigma_Z"]**2

		#----------- Provenance ---------------------------------------
		report["release_args"] = self.release_args
		report["indep_measures"] = self.indep_measures
		report["n_sources"] = int(self.n_sources)
		self.configuration["load_data"] = {
			"file_data":Configuration.describe_file(file_data)["path"],
			"file_data_sha256":Configuration.file_checksum(file_data),
			"release":release,
			"release_args":release_args,
			"zero_points":zero_points,
			"corr_func":corr_func,
			"sky_error_factor":sky_error_factor,
			"args":list(args),
			"kwargs":kwargs,
			"recipe":report}
		self.configuration.pop("setup",None)  # a new data set invalidates a previous setup
		self.configuration.pop("run",None)
		self._write_configuration()
		#--------------------------------------------------------------

		#------------ Project into observed subspace -------------
		idx_obs = np.where(np.isfinite(mu_data))[0]
		mu_data = mu_data[idx_obs]
		sg_data = sg_data[np.ix_(idx_obs,idx_obs)]
		#-------------------------------------------------------

		#------- Compute sd or cholesky -----------
		if self.indep_measures:
			tau_data = np.sqrt(np.diag(sg_data))
		else:
			tau_data = np.linalg.cholesky(sg_data)
		#------------------------------------------

		#---- Save as class variables -------
		self.idx_data  = idx_obs
		self.mu_data  = mu_data
		self.sg_data  = sg_data
		self.tau_data = tau_data
		#------------------------------------
		#=================================================================================

		print("Data correctly loaded")


	def setup(self,prior,
				parameters,
				hyper_parameters,
				parametrization,
				):
		"""Defines the prior and builds the model.

		Parameters
		----------
		prior : str
		    Prior family of the sources: "Gaussian", "StudentT", "GMM" or "FGMM"
		    (1D, 3D and 6D), or "Uniform" (1D).
		parameters : dict
		    Population parameters, e.g. ``{"location": None, "scale": None}``. None
		    means that the parameter is inferred and a value that it is kept fixed.
		    ``location``, ``scale`` and ``weights`` can also be given as the name of a
		    statistics file from a previous run (see ``input_statistic`` of
		    :class:`Inference`). In 6D, including ``kappa`` selects the constant
		    velocity-field model; adding ``omega`` (rotation) and/or ``gamma``
		    (shear), or the legacy ``T_off``, selects the linear one, and ``age``
		    adds the kinematic age. "FGMM" needs ``field_scale``, the fixed size of
		    the field component.
		hyper_parameters : dict
		    Priors of the inferred parameters, with the same keys as ``parameters``
		    plus ``eta`` (LKJ concentration of the correlations). None uses the
		    default prior of that parameter; a dictionary such as
		    ``{"loc": [...], "scl": [...]}`` sets it. ``omega`` and ``gamma`` also
		    take ``"parametrization": "central"`` (default; fixed scale ``scl``) or
		    ``"non-central"`` (hierarchical: the scale is inferred, with an
		    Exponential prior of scale ``scl``), independently of the
		    ``parametrization`` argument.
		parametrization : {"central", "non-central"}
		    Parametrization of the source positions and velocities. "central" works better for constraining data
		    sets (populous and nearby systems); mixture models accept only "central".

		Notes
		-----
		The priors are printed and recorded in the ``setup`` section of
		``Run_configuration.json`` in three forms: ``requested`` (the arguments as
		given), ``resolved`` (the values used, after the defaults, the data-driven
		location and the contents of input files are filled in) and ``statements``
		(the printed lines, e.g. ``loc [X] ~ Normal(...)``).
		"""
		requested = {"prior":prior,
					"parameters":deepcopy(parameters),
					"hyper_parameters":deepcopy(hyper_parameters),
					"parametrization":parametrization}

		#------ Files given as parameter values ------------
		input_files = {}
		for key,value in (parameters or {}).items():
			if isinstance(value,str):
				input_files[key] = Configuration.describe_file(value)
		#---------------------------------------------------

		tee = Configuration.Tee(sys.stdout)
		with redirect_stdout(tee):
			self._setup(prior,parameters,hyper_parameters,parametrization)

		self.configuration["setup"] = {
			"requested":requested,
			"input_files":input_files,
			"input_statistic":self.input_statistic,
			"resolved":{
				"prior":self.prior,
				"parametrization":self.parametrization,
				"velocity_model":self.velocity_model,
				"parameters":self.parameters,
				"hyper_parameters":self.hyper},
			"input_files_sha256":{k:v["sha256"] for k,v in input_files.items()},
			"statements":tee.lines()}
		self.configuration.pop("run",None)
		self._write_configuration()

	def _write_configuration(self):
		'''Writes Run_configuration.json in dir_out.'''
		self.configuration["updated"] = Configuration.now()
		with Initialization.atomic_path(self.file_config) as tmp:
			with open(tmp,"w") as f:
				json.dump(Configuration.jsonable(self.configuration),f,indent=2)

	def _setup(self,prior,
				parameters,
				hyper_parameters,
				parametrization,
				):
		"""Body of :meth:`setup`: checks the parameters, fills in the defaults and builds the model.
		"""

		self.prior            = prior
		self.parameters       = deepcopy(parameters)
		self.hyper            = deepcopy(hyper_parameters)
		self.parametrization = parametrization
		self.velocity_model   = "joint"
		

		print(15*"+", " Prior setup ", 15*"+")
		print("Type of prior: ",self.prior)
		print("Working in the {} reference system".format(self.reference_system))

		msg_location = "The location hyper_parameter must be specified."
		msg_scale  = "The scale hyper_parameter must be specified."
		msg_gamma = "The gamma_EFF hyper_parameter must be specified."   # "gamma" until version 2.3
		msg_weights = "The weights hyper_parameter must be specified as a dictionary!"
		msg_nu    = "The nu hyper_parameter must be specified."
		msg_central = "Error: Only the central parametrization is valid for the GMM prior."
		msg_non_central = "Only the non-central parametrization is valid for this configuration."
		msg_weights = "weights must be greater than 5%."

		assert self.parametrization in ["central","non-central"], "Error in parametrization"

		#============== Mixtures =====================================================
		if "GMM" in self.prior:
			assert self.parametrization == "central", msg_central
			assert isinstance(self.hyper["weights"],dict), msg_weights

			test_a = "a" in self.hyper["weights"].keys()
			test_n_components = "n_components" in self.hyper["weights"].keys()

			if test_a:
				assert isinstance(self.hyper["weights"]["a"],list) or \
				       isinstance(self.hyper["weights"]["a"],np.ndarray),\
				       "Error: In the weights hyper_parameter, a must be a list or an array!"
			if test_n_components:
				assert isinstance(self.hyper["weights"]["n_components"],int),"Error n_components must be integer!"
			if test_a and test_n_components:
				assert len(self.hyper["weights"]["a"]) == self.hyper["weights"]["n_components"],\
				"Error: Inconsistent a.shape and n_components in weights hyper_parameter!"

			elif test_a and not test_n_components:
				self.hyper["weights"]["n_components"] = int(len(self.hyper["weights"]["a"]))

			elif test_n_components and not test_a:
				self.hyper["weights"]["a"] = np.ones(self.hyper["weights"]["n_components"])
			else:
				sys.exit("Error: Either n_components or a mut be specified in weights hyper_parameter")

			names_components = list(string.ascii_uppercase)[:self.hyper["weights"]["n_components"]]
			if self.prior == "FGMM":
				names_components[-1] = "Field"

			if self.parameters["weights"] is not None:
				#-------------- Read from input file ----------------------
				if isinstance(self.parameters["weights"],str):
					#---- Extract weights parameters ------------
					wgh = pn.read_csv(self.parameters["weights"],
								usecols=["Parameter",self.input_statistic])
					wgh = wgh[wgh["Parameter"].str.contains("weights")]
					#------------------------------------------

					#---- Set weights ----------------------------
					self.parameters["weights"] = wgh[self.input_statistic].values
					#-----------------------------------------------
				#-----------------------------------------------------------

				#--------- Verify weights ---------------------------------
				print("The weights parameter is fixed to:")
				print(self.parameters["weights"])
				#-----------------------------------------------------------
			else:
				print("The weights prior has been set to:")
				print("weights ~ Dirichlet(a={0})".format(self.hyper["weights"]["a"]))
		#============================================================================

		#====================== Location ==========================================================
		if self.parameters["location"] is None:
			assert "location" in self.hyper,msg_location
			print("The location prior  has been set to:")

			xyz_fc = 0.2
			# uvw_sd = 5.0

			if self.D == 1:
				loc_loc = self.backward(self.mean_observed)
				loc_scl = xyz_fc*np.abs(np.array(loc_loc))
			elif self.D == 3:
				loc_loc = self.backward(self.mean_observed[np.newaxis,:]).flatten()
				# loc_scl = xyz_fc*np.abs(np.array(loc_loc))
				loc_scl = np.array([20.,20.,20.])
			else:
				loc_loc = self.backward(self.mean_observed[np.newaxis,:]).flatten()
				# loc_scl = xyz_fc*np.abs(np.array(loc_loc))
				# loc_scl[3:] = uvw_sd
				loc_scl = np.array([20.,20.,20.,5.,5.,5.,])
			
			if self.hyper["location"] is None:
				self.hyper["location"] = {"loc":loc_loc,"scl":loc_scl}
			elif isinstance(self.hyper["location"],dict):
				assert "loc" in self.hyper["location"],"Error: loc not supplied, use 'loc':None"
				assert "scl" in self.hyper["location"],"Error: scl not supplied, use 'scl':None"

				if self.hyper["location"]["loc"] is None:
					self.hyper["location"]["loc"] = loc_loc
				else:
					assert len(self.hyper["location"]["loc"]) == self.D,"Error: loc does not have correct dimension"

				if self.hyper["location"]["scl"] is None:
					self.hyper["location"]["scl"] = loc_scl
				else:
					assert len(self.hyper["location"]["scl"]) == self.D,"Error: scl does not have correct dimension"
			else:
				sys.exit("Error: location hyperparameter must be None or dict with loc and scl")

			for name,loc,scl,unit in zip(
				self.names_coords,
				self.hyper["location"]["loc"],
				self.hyper["location"]["scl"],
				np.array(["pc","pc","pc","km.s-1","km.s-1","km.s-1"])[:self.D]):
				print("loc [{0}] ~ Normal(loc={1:2.1f},scale={2:2.1f}) [{3}]".format(name,loc,scl,unit))	
			#---------------------------------------------------------------------------------

		else:
			#-------------------------- Fixed value -----------------------------------------------------------
			msg_loc = "ERROR: The size of the provided location parameter is incorrect!"
			msg_gmm = "ERROR: The list type for fixing the location parameter is only valid for mixture models"

			#-------------- Read from input file ----------------------------------
			if isinstance(self.parameters["location"],str):
				#---- Extract parameters ------------------------
				pars = pn.read_csv(self.parameters["location"],
							usecols=["Parameter",self.input_statistic])
				#------------------------------------------------
				
				#------------------- Extraction --------------------------
				if "GMM" in self.prior:
					locs = []
					for name in names_components:
						selection = pars["Parameter"].str.contains(
									"loc[{0}".format(name),regex=False)
						loc = pars.loc[selection,self.input_statistic].values
						assert loc.shape[0] == self.D, msg_loc
						locs.append(loc)

					self.parameters["location"] = locs

				else:
					mask_loc = pars["Parameter"].str.contains("loc")
					loc = pars.loc[mask_loc,self.input_statistic]

					self.parameters["location"] = np.array(loc.values)
				#----------------------------------------------------------

			print("The location parameter has been fixed to:")

			if isinstance(self.parameters["location"],float):
				assert self.D == 1,"ERROR: float type in location parameter is only valid in 1D"
				self.parameters["location"] = np.array([self.parameters["location"]])
			
			if isinstance(self.parameters["location"],np.ndarray):
				assert self.parameters["location"].shape[0] == self.D, msg_loc
				for name,loc in zip(self.names_coords,self.parameters["location"]):
					unit = "pc" if name in ["X","Y","Z"] else "km.s-1"
					print("{0}: {1:2.1f} [{2}]".format(name,loc,unit))

			#-------------- Mixture model ----------------------------
			elif isinstance(self.parameters["location"],list):
				assert "GMM" in self.prior, msg_gmm
				for name,loc in zip(names_components,self.parameters["location"]):
					print("Component {0}".format(name))
					assert loc.shape[0] == self.D, msg_loc
					for name,loc in zip(self.names_coords,loc):
						print("{0}: {1:2.1f} pc".format(name,loc))		
			#----------------------------------------------------------

			else:
				sys.exit("ERROR: Unrecognized type of location parameter!"\
					"Must be None, string, float (1D), numpy array or list of numpy arrays (mixture models).")
		#-----------------------------------------------------------------------
		#==============================================================================================
		
		#============================= Scale ===========================================================
		age_scale_dst = "Gamma+Exponential"
		age_scale_loc = np.array([20.0,20.0,20.0,0.5,0.5,0.5])[:self.D]
		scale_loc = np.array([10.0,10.0,10.0,2.0,2.0,2.0])[:self.D] if "age" not in self.parameters.keys() else age_scale_loc 
		scale_scl = np.array([5.0,5.0,5.0,1.0,1.0,1.0])[:self.D]
		scale_dst = "Gamma" if "age" not in self.parameters.keys() else age_scale_dst 
		if self.parameters["scale"] is None:
			assert "scale" in self.hyper,msg_scale
			assert isinstance(self.hyper["scale"],(type(None),dict)),"Error: The scale hyperparameter must be None or a dictionary with loc and scl keys"
			if self.hyper["scale"] is None:
				self.hyper["scale"] = {}
				self.hyper["scale"]["loc"] = scale_loc
				self.hyper["scale"]["scl"] = scale_scl
				self.hyper["scale"]["distribution"] = scale_dst
			else:
				if "distribution" in self.hyper["scale"]:
					assert self.hyper["scale"]["distribution"] in ["Gamma","Exponential","TruncatedNormal","Gamma+Exponential"],\
					"Error: Unrecognized type of hyper['scale']['distribution']"
				else:
					self.hyper["scale"]["distribution"] = scale_dst

				#----------------------- loc scale hyperparameter ------------------------------------------------------
				assert "loc" in self.hyper["scale"],"Error: scale['loc'] hyperparameter must be set!"
				if self.hyper["scale"]["loc"] is None:
					self.hyper["scale"]["loc"] = scale_loc

				elif isinstance(self.hyper["scale"]["loc"],float):
					assert self.D == 1,\
						"ERROR: float type in scale hyper-parameter is only valid in 1D"
					self.hyper["scale"]["loc"] = np.array([self.hyper["scale"]["loc"]])

				elif isinstance(self.hyper["scale"]["loc"],list):
					assert len(self.hyper["scale"]["loc"]) == self.D,\
						"ERROR: incorrect length of the loc scale hyperparameter!"
					self.hyper["scale"]["loc"] = np.array(self.hyper["scale"]["loc"])

				elif isinstance(self.hyper["scale"]["loc"],np.ndarray):
					assert self.hyper["scale"]["loc"].ndim == 1 and self.hyper["scale"]["loc"].shape[0] == self.D,\
						"ERROR: incorrect shape of the scale hyperparameter!"

				elif isinstance(self.hyper["scale"]["loc"],str):
					#---- Extract scale parameters ------------
					scl = pn.read_csv(self.hyper["scale"]["loc"],
								usecols=["Parameter",self.input_statistic])
					scl = scl[scl["Parameter"].str.contains("std")]
					#------------------------------------------------------

					#---- Set scale hyper parameters ------------------------------
					self.hyper["scale"]["loc"] = scl[self.input_statistic].values
					#--------------------------------------------------------------

				else:
					sys.exit("ERROR:Unrecognized type of scale['loc'] hyper_parameter")
				#--------------------------------------------------------------------------------------------------

				#-------------------------- Set scl scale hyper-parameter -------------------------------------------
				if "scl" not in self.hyper["scale"]:
					self.hyper["scale"]["scl"] = None

				if self.hyper["scale"]["scl"] is None:
					self.hyper["scale"]["scl"] = scale_scl

				elif isinstance(self.hyper["scale"]["scl"],float):
					assert self.D == 1,\
						"ERROR: float type in scale['scl'] hyper-parameter is only valid in 1D"
					self.hyper["scale"]["scl"] = np.array([self.hyper["scale"]["scl"]])

				elif isinstance(self.hyper["scale"]["scl"],list):
					assert len(self.hyper["scale"]["scl"]) == self.D,\
						"ERROR: incorrect length of the scale['scl'] hyperparameter!"
					self.hyper["scale"]["scl"] = np.array(self.hyper["scale"]["scl"])

				elif isinstance(self.hyper["scale"]["scl"],np.ndarray):
					assert self.hyper["scale"]["scl"].ndim == 1 and self.hyper["scale"]["scl"].shape[0] == self.D,\
						"ERROR: incorrect shape of the scale['scl'] hyperparameter!"
				else:
					sys.exit("ERROR:Unrecognized type of scale['scl'] hyper_parameter")
				#------------------------------------------------------------------------------------------------------

			if "kappa" not in self.parameters:
				assert self.hyper["scale"]["distribution"] == "Gamma",\
			"Error: For the joint model only the Gamma distribution is available"

			print("The components of the scale prior has been set to:")
			for name,loc,scl,unit in zip(
				self.names_coords,
				self.hyper["scale"]["loc"],
				self.hyper["scale"]["scl"],
				np.array(["pc","pc","pc","km.s-1","km.s-1","km.s-1"])[:self.D]
				):
				if self.hyper["scale"]["distribution"] == "TruncatedNormal":
					print("sd [{0}] ~ TruncatedNormal(loc={1:2.2f},scale={2:2.2f}) [{3}]".format(name,loc,scl,unit))

				elif self.hyper["scale"]["distribution"] == "Exponential":
					print("sd [{0}] ~ Exponential(scale={1:2.2f}) [{2}]".format(name,loc,unit))

				elif self.hyper["scale"]["distribution"] == "Gamma":
					print("sd [{0}] ~ Gamma(alpha=2, beta={1:2.2f}) [{2}] (mode at {3:2.2f} {4})".format(name,1./loc,unit,loc,unit))

				elif self.hyper["scale"]["distribution"] == "Gamma+Exponential":
					if name in self.names_coords[:3]:
						print("sd [{0}] ~ Gamma(alpha=2, beta={1:2.2f}) [{2}] (mode at {3:2.2f} {4})".format(name,1./loc,unit,loc,unit))
					else:
						print("sd [{0}] ~ Exponential(scale={1:2.2f}) [{2}]".format(name,loc,unit))
				else:
					sys.exit("Error in hyper['scale']['distribution']")
		else:

			#-------------------------- Fixed value -----------------------------------------------------------
			msg_scl = "ERROR: The size of the provided scale parameter is incorrect!"
			msg_gmm = "ERROR: The list type for fixing the scale parameter is only valid for mixture models"

			if isinstance(self.parameters["scale"],str):
				#---- Extract parameters ------------
				pars = pn.read_csv(self.parameters["scale"],
							usecols=["Parameter",self.input_statistic])
				pars.fillna(value=1.0,inplace=True)
				#------------------------------------------

				#-------- Extraction is prior dependent ----------------
				if "GMM" in self.prior:
					stds = []
					cors = []
					covs = []
					for name in names_components:
						#------------- Stds ---------------------------
						mask_std = pars["Parameter"].str.contains(
									"std[{0}".format(name),regex=False)
						std = pars.loc[mask_std,self.input_statistic].values
						#------------------------------------------------

						stds.append(std)

						if self.D != 1:
							#----------- Correlations ------------------------
							mask_cor = pars["Parameter"].str.contains(
										"corr[{0}".format(name),regex=False)
							cor = pars.loc[mask_cor,self.input_statistic].values
							#--------------------------------------------------

							#---- Construct covariance --------------
							std = np.diag(std)
							cor = np.reshape(cor,(self.D,self.D))
							cov = np.dot(std,cor.dot(std))
							#-----------------------------------------

							#--- Append -------
							cors.append(cor)
							covs.append(cov)
							#------------------
			
					if self.D == 1:
						self.parameters["scale"] = stds
					else:
						self.parameters["scale"] = covs

				else:
					#--------- Standard deviations --------------------
					mask_stds = pars["Parameter"].str.contains("std")
					stds = pars.loc[mask_stds,self.input_statistic].values
					#--------------------------------------------------

					if self.D == 1:
						self.parameters["scale"] = np.array(stds)
					else:
						#----------- Correlations -----------------------
						mask_corr = pars["Parameter"].str.contains('corr')
						corr = pars.loc[mask_corr,self.input_statistic].values
						#------------------------------------------------

						#---- Construct covariance --------------
						stds = np.diag(stds)
						corr = np.reshape(corr,(self.D,self.D))
						cov = np.dot(stds,corr.dot(stds))
						#-----------------------------------------

						self.parameters["scale"] = np.array(cov)

					
			#---------------------------------------------------------------------

			print("The scale parameter has been fixed to:")

			if isinstance(self.parameters["scale"],float):
				assert self.D == 1,"ERROR: float type in scale parameter is only valid in 1D"
				self.parameters["scale"] = np.array([self.parameters["scale"]])

			if isinstance(self.parameters["scale"],np.ndarray):
				if self.D == 1:
					assert self.parameters["scale"].shape[0] == 1, msg_scl
				else:
					assert self.parameters["scale"].shape == (self.D,self.D), msg_scl

				print(self.parameters["scale"])

			#-------------- Mixture model ----------------------------
			elif isinstance(self.parameters["scale"],list):
				assert "GMM" in self.prior, msg_gmm
				for name,scl in zip(names_components,self.parameters["scale"]):
					if self.D == 1:
						assert scl.shape[0] == 1, msg_scl
					else:
						assert scl.shape == (self.D,self.D), msg_scl
					print("Component {0}".format(name))
					print(scl)
			#----------------------------------------------------------	
			else:
				sys.exit("ERROR: Unrecognized type of scale parameter!"\
					"Must be None, string, float (1D), numpy array or list of numpy arrays (mixture models).")
		#==============================================================================================

		#=========================== Initial values =======================================
		self.starting_points = {"{0}D::source".format(self.D):self.backward(self.observed)}
		#==================================================================================

		#==================== Miscelaneous ============================================================
		if self.parameters["scale"] is None:
			if self.hyper["eta"] is None:
				self.hyper["eta"] = 1.0
			print("The joint scale prior has been set to:")
			print("scale ~ LKJ(eta={0:1.1f})".format(self.hyper["eta"]))

		if self.prior in ["EDSD","GGD","Uniform","EFF","King"]:
			assert self.D == 1, "{0} prior is only valid for 1D version.".format(self.prior)

		if self.prior == "StudentT":
			assert "nu" in self.hyper, msg_nu
			if self.hyper["nu"] is None:
				self.hyper["nu"] = {"alpha":1.0,"beta":0.1}
			else:
				assert "alpha" in self.hyper["nu"],"Error: The alpha hyperparameter of nu must be set!"
				assert "beta" in self.hyper["nu"], "Error: The beta hyperparameter of nu must be set!"
			# Lower truncation of nu: for nu -> 0 the Student-t draws of the prior predictive
			# divide by zero (the chi-square draw underflows).
			self.hyper["nu"]["min"] = float(self.hyper["nu"].get("min",0.1))
			assert self.hyper["nu"]["min"] > 0.0, "Error: The min hyperparameter of nu must be positive!"

			print("The nu prior has been set to:")
			print("nu ~ Gamma(alpha={0:2.1f}, beta={1:2.1f}), truncated at nu >= {2}".format(
					self.hyper["nu"]["alpha"],self.hyper["nu"]["beta"],self.hyper["nu"]["min"]))

		if self.prior == "FGMM":
			assert "field_scale" in self.parameters, "Model FGMM needs the 'field_scale' parameter"
			assert isinstance(self.parameters["field_scale"],list), "Error. The field_scale must be a list of floats!"
			assert len(self.parameters["field_scale"]) == self.D, "Error: the length of field_scale must match model dimension"
			print("The field_scale has been fixed to: ",self.parameters["field_scale"])

		# 2 Jan 2027: the slope of the EFF and King priors is "gamma_EFF" ("gamma" is the shear of the
		# velocity field)
		if self.prior in ["King","EFF"]:
			if self.prior == "KING" and self.parameters["rt"] is None:
				assert self.hyper.get("gamma_EFF") is not None, msg_gamma
			if self.prior == "EFF" and self.parameters.get("gamma_EFF") is None:
				assert self.hyper.get("gamma_EFF") is not None, msg_gamma
			
		velocity_terms = [k for k in ["omega","gamma","T_off"] if k in self.parameters]
		if len(velocity_terms) > 0 and "kappa" not in self.parameters:
			sys.exit("Error: {0} needs the parameter kappa (6D models with a velocity field).".format(
				" and ".join(velocity_terms)) + (" The slope of the EFF and King priors is now called gamma_EFF." 
				if self.prior in ["EFF","King"] else ""))

		if "kappa" in self.parameters.keys():
			self.velocity_model = "constant"
			if self.parameters["kappa"] is None :
				assert "kappa" in self.hyper, "Error: The kappa hyper_parameter must be set!"
				self.hyper["kappa"] = self.hyper["kappa"] if isinstance(self.hyper["kappa"],dict) else {}
				assert isinstance(self.hyper["kappa"],dict),"Error: The kappa hyper_parameter must be a dictionary!"

				#------------------- Default Hyper-parameters ---------------------------------------------------------
				# kappa_scl = 0.001 if "age" in self.parameters.keys() else 0.1   # Previous version (until 2.3)
				kappa_scl = 0.001 if "age" in self.parameters.keys() else 1.0
				self.hyper["kappa"]["loc"]  = self.hyper["kappa"]["loc"]  if "loc"  in self.hyper["kappa"] else 0.0
				self.hyper["kappa"]["scl"]  = self.hyper["kappa"]["scl"]  if "scl"  in self.hyper["kappa"] else kappa_scl
				self.hyper["kappa"]["beta"] = self.hyper["kappa"]["beta"] if "beta" in self.hyper["kappa"] else 1.
				self.hyper["kappa"]["parametrization"] = self.hyper["kappa"]["parametrization"] \
											if "parametrization" in self.hyper["kappa"] else "central"
				self.hyper["kappa"]["distribution"] = self.hyper["kappa"]["distribution"] \
											if "distribution" in self.hyper["kappa"] else "Normal"
				#---------------------------------------------------------------------------------------------------

				assert isinstance(self.hyper["kappa"]["loc"],float), "Error the loc of the kappa hyper_parameter must be a float"
				assert isinstance(self.hyper["kappa"]["scl"],float), "Error the scl of the kappa hyper_parameter must be a float"
				assert isinstance(self.hyper["kappa"]["parametrization"],str), "Error: the parametrization of the kappa hyper_parameter must be a string"
				assert isinstance(self.hyper["kappa"]["distribution"],str), "Error: the distribution of the kappa hyper_parameter must be a string"

				assert self.hyper["kappa"]["parametrization"] in ["central","non-central"],\
						   "Error: The kappa parametrization must be central or non-central!"
				assert self.hyper["kappa"]["distribution"] in ["Normal","StudentT"],\
						   "Error: The kappa distribution must be Normal or StudentT!"
				if "age" in self.parameters.keys() and self.hyper["kappa"]["distribution"] == "StudentT":
					# Lower truncation of the degrees of freedom of the Student-t kappa (age model only,
					# so the configuration of the other models is unchanged)
					self.hyper["kappa"]["nu_min"] = float(self.hyper["kappa"].get("nu_min",0.1))
					assert self.hyper["kappa"]["nu_min"] > 0.0, "Error: The nu_min of the kappa hyper_parameter must be positive!"
					# 18 Dec 2026: optional fixed degrees of freedom (no prior on kappa_nu); None keeps the prior
					# (the key is added only when given, so the configuration of existing runs is unchanged)
					if self.hyper["kappa"].get("nu",None) is not None:
						self.hyper["kappa"]["nu"] = float(self.hyper["kappa"]["nu"])
						assert self.hyper["kappa"]["nu"] >= self.hyper["kappa"]["nu_min"], \
							"Error: The fixed nu of the kappa hyper_parameter must be >= nu_min!"

				#---------------------------------------------------------------------------------------------------------------------------------
				kappa_loc = "{0:1.3f}".format(self.hyper["kappa"]["loc"])
				kappa_scl = "{0:1.3f}".format(self.hyper["kappa"]["scl"])

				print("The kappa prior has been set to:")

				if "age" in self.parameters.keys():
					kappa_loc = "{0}".format("1/1.022*age")
					kappa_scl = "~Exponential(scale={0})".format(self.hyper["kappa"]['scl'])
					if self.hyper["kappa"]["distribution"] == "StudentT":
						kappa_nu  = "~Gamma(alpha=2,beta={0}) truncated at >= {1}".format(
										self.hyper["kappa"]['beta'],self.hyper["kappa"]["nu_min"])
						if self.hyper["kappa"].get("nu",None) is not None:   # 18 Dec 2026: fixed nu
							kappa_nu = "{0} (fixed)".format(self.hyper["kappa"]["nu"])
						if self.hyper["kappa"]["parametrization"] == "central":
							print("kappa ~ StudentT(nu={0},loc={1},scl={2}) [km.s-1.pc-1]".format(kappa_nu,kappa_loc,kappa_scl))
						else:
							print("offset_kappa ~ StudentT(nu={0},loc=0.0,scl=1.0) [km.s-1.pc-1]".format(kappa_nu))
							print("kappa = {0} + offset_kappa * {1} [km.s-1.pc-1]".format(kappa_loc,kappa_scl))
					else:
						if self.hyper["kappa"]["parametrization"] == "central":
							print("kappa ~ Normal(loc={0},scl={1}) [km.s-1.pc-1]".format(kappa_loc,kappa_scl))
						else:
							print("offset_kappa ~ Normal(loc=0.0,scl=1.0) [km.s-1.pc-1]")
							print("kappa = {0} + offset_kappa * {1} [km.s-1.pc-1]".format(kappa_loc,kappa_scl))
				else:
					print("kappa ~ Normal(loc={0},scl={1}) [km.s-1.pc-1]".format(kappa_loc,kappa_scl))

			elif isinstance(self.parameters["kappa"],np.ndarray):
				print("The kappa parameter has been fixed to:")
				print(self.parameters["kappa"])
			else:
				sys.exit("Error: The kappa parameter must be None or ndarray.shape == (3)")

			# 2 Jan 2027 (version 2.4): omega is the rotation and gamma the shear. Previous version:
			# if "omega" in self.parameters.keys():
			# 	self.velocity_model = "linear"
			# 	if self.parameters["omega"] is None :
			# 		print("The omega prior has been set to:")
			# 		if self.hyper["omega"] is None:
			# 			self.hyper["omega"] = 0.1
			# 		print("omega~Normal(loc=0.000,scl={0:2.3f}) [km.s-1.pc-1]".format(self.hyper["omega"]))
			# 	else:
			# 		print("The omega parameter has been fixed to:")
			# 		print(self.parameters["omega"])
			if len(velocity_terms) > 0:
				self.velocity_model = "linear"
				if "T_off" in velocity_terms:
					assert len(velocity_terms) == 1,\
						"Error: give omega (rotation) and/or gamma (shear), or T_off, but not both."
					self._setup_T_off()
				for name in velocity_terms:
					if name != "T_off":
						self._setup_velocity_term(name)

			if "age" in self.parameters.keys():
				if self.parameters["age"] is None:
					self.hyper["age"]["distribution"] = "GeneralizedGamma" if "distribution" not in self.hyper["age"].keys() \
					else self.hyper["age"]["distribution"]
					assert isinstance(self.hyper["age"]["loc"],float), "Error: The loc hyper_parameter of the age must be set as a float!"
					assert isinstance(self.hyper["age"]["scl"],float), "Error: The scl hyper_parameter of the age must be set as a float!"
					assert isinstance(self.hyper["age"]["distribution"],str), "Error: The age distribution must be set as a string!"
					assert self.hyper["age"]["distribution"] in ["GeneralizedGamma","TruncatedNormal","SkewNormal"],\
					"Error: Incorrect type of age distribution!"

					print("The age prior has been set to:")
					if self.hyper["age"]["distribution"] == "GeneralizedGamma":
						if "case" in self.hyper["age"]:
							assert self.hyper["age"]["case"] in ["GGL","GGR"], "Error: The case for Generalized gama is either GGLeft or GGRight"
						else:
							self.hyper["age"]["case"] = "GGL"

						if self.hyper["age"]["case"] == "GGR":
							self.hyper["age"]["p"] = 1.19143711
						else:
							self.hyper["age"]["p"] = 10.0
						
						if "d" in self.hyper["age"]:
							assert isinstance(self.hyper["age"]["d"],float), "Error: The d hyper_parameter of the age must be set as a float!"
							assert self.hyper["age"]["d"]> 0.0, "Error: The d hyper_parameter of the age must be positive!"
						else:
							self.hyper["age"]["d"] = self.hyper["age"]["p"] + 1

						if self.hyper["age"]["case"] == "GGL":
							def std_GG(d,p):
								a = gamma((d+2)/p)/gamma(d/p)
								b = gamma((d+1)/p)/gamma(d/p)
								return np.sqrt(a - b**2)

							self.hyper["age"]["scl"] /= std_GG(self.hyper["age"]["d"],self.hyper["age"]["p"])
						
						print("age ~ GeneralizedGamma(loc={0:2.1f},scale={1:2.1f},d={2:2.2f},p={3:2.2f}) [Myr]".format(
						self.hyper["age"]["loc"]-self.hyper["age"]["scl"],self.hyper["age"]["scl"],self.hyper["age"]["d"],self.hyper["age"]["p"]))
					elif self.hyper["age"]["distribution"] == "SkewNormal":
						print("age ~ SkewNormal(loc={0:2.1f},scale={1:2.1f},alpha={2:2.1f}) [Myr]".format(
						self.hyper["age"]["loc"],self.hyper["age"]["scl"],self.hyper["age"]["alpha"]))
					elif self.hyper["age"]["distribution"] == "TruncatedNormal":
						print("age ~ TruncatedNormal(low=0.0, loc={0:2.1f},scale={1:2.1f}) [Myr]".format(
						self.hyper["age"]["loc"],self.hyper["age"]["scl"]))
					else:
						sys.exit("Incorrect age distribution!")
				elif isinstance(self.parameters["age"],float):
					print("The age parameter has been set to:")
					print(self.parameters["age"])
				else:
					sys.exit("Error: The age parameter must be float or None!")

		#===========================================================================================================

		if self.D == 1:
			self.Model = Model1D(
								n_sources=self.n_sources,
								mu_data=self.mu_data,
								tau_data=self.tau_data,
								indep_measures=self.indep_measures,
								dimension=self.D,
								prior=self.prior,
								parameters=self.parameters,
								hyper=self.hyper,
								transformation=self.forward,
								parametrization=self.parametrization,
								identifiers=self.ID,
								coordinates=self.names_coords,
								observables=self.names_mu)

		elif self.D in [3,6] and self.velocity_model == "joint":
			self.Model = Model3D6D(
								n_sources=self.n_sources,
								mu_data=self.mu_data,
								tau_data=self.tau_data,
								idx_data=self.idx_data,
								indep_measures=self.indep_measures,
								dimension=self.D,
								prior=self.prior,
								parameters=self.parameters,
								hyper=self.hyper,
								transformation=self.forward,
								parametrization=self.parametrization,
								identifiers=self.ID,
								coordinates=self.names_coords,
								observables=self.names_mu)

		elif self.D == 6 and self.velocity_model != "joint":
			if "age" in self.parameters:
				self.Model = Model6D_age(n_sources=self.n_sources,
									mu_data=self.mu_data,
									tau_data=self.tau_data,
									idx_data=self.idx_data,
									indep_measures=self.indep_measures,
									prior=self.prior,
									parameters=self.parameters,
									hyper=self.hyper,
									transformation=self.forward,
									parametrization=self.parametrization,
									velocity_model=self.velocity_model,
									identifiers=self.ID,
									coordinates=self.names_coords,
									observables=self.names_mu)
			else:
				self.Model = Model6D_linear(n_sources=self.n_sources,
									mu_data=self.mu_data,
									tau_data=self.tau_data,
									idx_data=self.idx_data,
									indep_measures=self.indep_measures,
									prior=self.prior,
									parameters=self.parameters,
									hyper=self.hyper,
									transformation=self.forward,
									parametrization=self.parametrization,
									velocity_model=self.velocity_model,
									identifiers=self.ID,
									coordinates=self.names_coords,
									observables=self.names_mu)
		else:
			sys.exit("Non valid dimension or velocity model!")

		print((30+13)*"+")

	def _setup_velocity_term(self,name):
		"""Checks the rotation (omega) or the shear (gamma) and fills in the defaults of its prior.
		"""
		what = {"omega":"rotation","gamma":"shear"}[name]
		msg_old = ("Since version 2.4, omega is the rotation vector and gamma the shear vector (3 values each). "+
			"The six off-diagonal elements of T, called omega until version 2.3, are now T_off.")

		#--------------- Fixed ------------------------------------------------------------
		if self.parameters[name] is not None:
			value = np.asarray(self.parameters[name],dtype=float)
			assert value.shape == (3,), "Error: {0} ({1}) must be None or have 3 values. {2}".format(name,what,msg_old)
			self.parameters[name] = value
			print("The {0} parameter ({1}) has been fixed to:".format(name,what))
			print(value)
			return

		#--------------- Default hyper-parameters -----------------------------------------
		hyper = self.hyper.get(name)
		hyper = {} if hyper is None else hyper
		assert isinstance(hyper,dict), ("Error: the {0} hyper_parameter must be None or a dictionary with "+
			"loc, scl and parametrization. {1}").format(name,msg_old)
		unknown = [k for k in hyper if k not in ["loc","scl","parametrization"]]
		assert len(unknown) == 0, "Error: unknown keys in the {0} hyper_parameter: {1}".format(name,", ".join(unknown))

		parametrization = hyper.get("parametrization","central")
		assert parametrization in ["central","non-central"], \
			"Error: The {0} parametrization must be central or non-central!".format(name)

		loc = VELOCITY_TERMS[name]["loc"] if hyper.get("loc") is None else hyper["loc"]
		loc = np.asarray(loc,dtype=float)
		assert loc.shape in [(),(3,)], "Error: The loc of the {0} hyper_parameter must have 1 or 3 values!".format(name)
		loc = loc*np.ones(3)

		scl = VELOCITY_TERMS[name]["scl"] if hyper.get("scl") is None else hyper["scl"]
		scl = np.asarray(scl,dtype=float)
		assert scl.shape == () or (scl.shape == (3,) and parametrization == "central"), \
			"Error: The scl of the {0} hyper_parameter must be a number (or 3, only if central)!".format(name)
		assert np.all(scl > 0.0), "Error: The scl of the {0} hyper_parameter must be positive!".format(name)
		scl = scl*np.ones(3) if parametrization == "central" else float(scl)

		self.hyper[name] = {"loc":loc,"scl":scl,"parametrization":parametrization}

		#--------------- Print ------------------------------------------------------------
		print("The {0} prior ({1}) has been set to:".format(name,what))
		if parametrization == "central":
			for c,l,d in zip("XYZ",loc,scl):
				print("{0} [{1}] ~ Normal(loc={2:1.4f},scl={3:1.4f}) [km.s-1.pc-1]".format(name,c,l,d))
		else:
			print("{0}_sigma ~ Exponential(scale={1:1.4f}) [km.s-1.pc-1]".format(name,scl))
			print("offset_{0} ~ Normal(loc=0.0,scl=1.0)".format(name))
			for c,l in zip("XYZ",loc):
				print("{0} [{1}] = {2:1.4f} + offset_{0} [{1}] * {0}_sigma [km.s-1.pc-1]".format(name,c,l))

	def _setup_T_off(self):
		"""Checks T_off, the six off-diagonal elements of T (called omega until version 2.3).
		"""
		if self.parameters["T_off"] is not None:
			value = np.asarray(self.parameters["T_off"],dtype=float)
			assert value.shape == (2,3), "Error: T_off must be None or have shape (2,3): "+\
				"[[T_xy,T_xz,T_yz],[T_yx,T_zx,T_zy]]"
			self.parameters["T_off"] = value
			print("The T_off parameter has been fixed to:")
			print(value)
			return

		scl = self.hyper.get("T_off")
		assert isinstance(scl,(int,float)) and scl > 0.0, "Error: the T_off hyper_parameter must be a positive number, "+\
			"the standard deviation of its Normal prior (it has no default; until version 2.3 it was 0.1)."
		self.hyper["T_off"] = float(scl)
		print("The T_off prior has been set to:")
		print("T_off ~ Normal(loc=0.000,scl={0:2.3f}) [km.s-1.pc-1]".format(self.hyper["T_off"]))

	def plot_pgm(self,file=None):

		"""Draws the graph of the model (needs the graphviz package).

		Parameters
		----------
		file : str, optional
		    Output PNG file. Default: ``model_graph.png`` in ``dir_out``.
		"""
		file = file if file is not None else self.dir_out+"model_graph.png"
		graph = pm.model_to_graphviz(self.Model)
		graph.render(outfile=file,format="png")

	def run(self,
		tuning_iters=2000,
		sample_iters=2000,
		target_accept=0.6,
		chains=2,
		cores=2,
		step_size=None,
		init_method="advi",
		init_iters=int(1e5),
		init_absolute_tol=5e-3,
		init_relative_tol=1e-5,
		init_refine=False,
		init_tracker=True,
		prior_predictive=False,
		prior_iters=2000,
		progressbar=True,
		nuts_sampler="numpyro",
		nuts_sampler_kwargs=None,
		random_seed=None,
		on_mismatch="error",
		init_start=None,
		init_start_kwargs=None,
		init_learning_rate=None):
		"""Initialises and samples the posterior.

		The starting points of the chains are drawn from a variational approximation
		of the posterior, which is saved to ``Initialization.npz``. The chains are then
		sampled with NUTS and saved to ``Chains.nc``, and, if requested, the prior
		predictive samples to ``Prior.nc``. Existing files in ``dir_out`` are reused
		after checking that they were made with the same data, corrections and prior.

		Parameters
		----------
		tuning_iters : int, default 2000
		    Tuning iterations of each chain, discarded afterwards.
		sample_iters : int, default 2000
		    Posterior samples of each chain.
		target_accept : float, default 0.6
		    Target acceptance probability of NUTS. Increase it (e.g. to 0.9) to
		    reduce divergences, at the cost of a longer run.
		chains : int, default 2
		    Number of chains (at least two to assess convergence).
		cores : int, default 2
		    Number of processes running the chains.
		step_size : float, optional
		    Initial step size of NUTS. Only used with ``nuts_sampler="pymc"``.
		init_method : {"advi", "fullrank_advi", "svgd"}, default "advi"
		    Variational method of the initialisation. "fullrank_advi" gives better
		    starting points but may use too much memory with many sources.
		init_iters : int, default 100000
		    Maximum number of iterations of the initialisation.
		init_absolute_tol, init_relative_tol : float, default 5e-3 and 1e-5
		    Convergence tolerances of the initialisation.
		init_refine : bool, default False
		    What to do when ``Initialization.npz`` exists: use it as it is (False),
		    or continue its fit for ``init_iters`` more iterations (True). Check
		    ``Initialization.png`` first to see whether refining is needed. Without
		    an existing initialisation, a new one is always fitted.
		init_tracker : bool, default True
		    Record the mean and standard deviation of the approximation during
		    the initialisation, at about 2000 iterations of each fit, in
		    ``Initialization.npz``. They are plotted, with the loss history of all
		    the fits so far, in ``Initialization.png``.
		prior_predictive : bool, default False
		    Also draw samples from the prior and save them to ``Prior.nc``; needed by
		    :meth:`plot_prior_check`.
		prior_iters : int, default 2000
		    Number of prior samples.
		progressbar : bool, default True
		    Show the progress bars.
		nuts_sampler : str, default "numpyro"
		    NUTS implementation: "numpyro", "pymc", or another sampler accepted by
		    :func:`pymc.sample` (e.g. "blackjax", "nutpie"). With "advi",
		    "fullrank_advi" or "svgd" the samples are drawn from the variational
		    approximation instead, refitted for ``tuning_iters`` iterations for each
		    chain. With "pathfinder" they are drawn from the Pathfinder approximation
		    (Zhang et al. 2022; needs ``pymc-extras``): one independent multi-path fit
		    per chain, with ``sample_iters`` draws each after Pareto-smoothed importance
		    sampling. No ADVI initialisation is made (``init_*`` and ``tuning_iters``
		    are not used); the Pareto k of each fit is recorded under
		    ``run.pathfinder`` in ``Run_configuration.json``.
		nuts_sampler_kwargs : dict, optional
		    Extra options for the NumPyro sampler, or, with "pathfinder", for
		    :func:`pymc_extras.inference.fit_pathfinder` (e.g. ``num_paths``,
		    ``jitter``, ``num_draws_per_path``).
		random_seed : int, optional
		    Seed of the random number generator.
		init_start : {None, "pathfinder", "advi"}, default None
		    Warm start of a new initialisation (24 Dec 2026). None starts the
		    variational fit from PyMC's default point. "pathfinder" first runs a
		    multi-path Pathfinder fit (needs ``pymc-extras``) and "advi" a short
		    mean-field ADVI fit; the approximation of ``init_method`` then starts
		    from their mean (and, depending on ``init_start_kwargs["covariance"]``,
		    from their spread). Only used when a new ``Initialization.npz`` is made,
		    with ``init_method`` "fullrank_advi" or "advi". Recorded under
		    ``run.initialization.warm_start`` in ``Run_configuration.json``.
		init_start_kwargs : dict, optional
		    Options of the warm start. ``covariance``: "none" (only the mean; the
		    starting covariance is PyMC's default), "diag" (default; the variances
		    of the warm-start draws) or "full" (their covariance, shrunk towards its
		    diagonal by ``shrinkage``, default 0.5; only for "fullrank_advi").
		    With "pathfinder": ``num_paths`` (4), ``num_draws_per_path`` (1000),
		    ``jitter`` (2.0) and ``lbfgs_config`` (a
		    ``pymc_extras.inference.pathfinder.lbfgs.LBFGSConfig``); the draws of
		    the path with the highest ELBO are used. With "advi": ``iterations``
		    (default 20000).
		init_learning_rate : float, optional
		    Learning rate of the variational fits (24 Dec 2026): the initialisation
		    and, with a variational ``nuts_sampler``, its refits per chain. None keeps
		    PyMC's default optimiser (``adagrad_window`` with learning rate 0.001).
		    A smaller value (e.g. 1e-4) can keep a warm-started fit from jumping
		    out of the region where it started.
		on_mismatch : {"error", "warn", "ignore"}, default "error"
		    What to do when the existing ``Chains.nc``, ``Prior.nc`` or
		    ``Initialization.npz`` were made with a different configuration: stop
		    with an error, reuse them (the differences are recorded under
		    ``mismatch`` in ``Run_configuration.json``), or skip the check.

		Notes
		-----
		All outputs are written to a temporary file first and renamed when
		complete, so a crash (e.g. a full disk) never leaves a truncated file. An
		output that cannot be read is renamed to ``*.unreadable`` and made again.
		An ``Initialization.pkl`` of Kalkayotl 2.3.0 or earlier is converted to
		``Initialization.npz`` and removed. If the sampler settings differ from
		those of the existing chains, a note is printed and the chains are kept.
		"""
		#------------- Record the run settings ----------------------------
		assert "setup" in self.configuration, "Error: call setup() before run()"
		run_args = {k:v for k,v in locals().items() if k not in ["self"]}
		previous_run = None
		self.configuration.pop("mismatch",None)
		# Unreadable or incomplete outputs (e.g. written while the disk was full) are set aside
		model_variables = [v.name for v in self.Model.free_RVs + self.Model.deterministics]
		for file,group in [(self.file_chains,"posterior"),(self.file_prior,"prior")]:
			if os.path.exists(file):
				required = model_variables
				if self._is_old_linear(file,group):
					# 2 Jan 2027: a complete file of version <= 2.3 must not be taken for an incomplete one
					if on_mismatch == "error" or "T_off" not in self.parameters:
						raise RuntimeError(("Error: {0} was made by Kalkayotl <= 2.3, whose omega are the off-diagonal "+
							"elements of T (now T_off). Use a new dir_out for a new run. To analyse it, call setup() with "+
							"T_off and then load_trace(), or run(on_mismatch='warn').").format(os.path.basename(file)))
					required = [n for n in model_variables if n not in ["6D::T","6D::T_off"]]
				# problem = Configuration.unreadable_netcdf(file,required={group:model_variables})   # until 2.3
				problem = Configuration.unreadable_netcdf(file,required={group:required})
				if problem is not None:
					Initialization.set_aside(file,problem)
		if os.path.exists(self.file_chains):
			stored = Configuration.read_netcdf(self.file_chains)
			diff = Configuration.check(stored,self.configuration,"Chains.nc",on_mismatch)
			if len(diff) > 0:
				# Reused anyway (on_mismatch="warn"): keep a record in the JSON
				self.configuration["mismatch"] = {"Chains.nc":diff}
			if stored is not None:
				previous_run = json.loads(stored).get("run")
		self.configuration["run"] = run_args
		self._write_configuration()
		if previous_run is not None:
			diff = Configuration.differences(
					Configuration.jsonable(previous_run),
					Configuration.jsonable(run_args))
			diff = [d for d in diff if d != "on_mismatch"]
			if len(diff) > 0:
				print("NOTE: the existing Chains.nc is reused; it was sampled with different "+
					"run settings ({0}), which are kept in its own copy of the configuration.".format(", ".join(diff)))
				self.configuration["run"] = previous_run
				self.configuration["run"]["on_mismatch"] = on_mismatch
				self._write_configuration()
		config_text = Configuration.dumps(self.configuration)
		#------------------------------------------------------------------

		#------- Step_size ----------
		if step_size is None:
			if self.D == 1:
				step_size = 1.e-1
			elif self.D == 3:
				step_size = 1.e-2
			else:
				step_size = 1.e-3
		#---------------------------

		#============================== Pathfinder (23 Dec 2026) ==================================
		# Draws from the Pathfinder approximation (Zhang et al. 2022, pymc-extras): one independent
		# multi-path fit per chain. It needs no ADVI initialisation, so Initialization.npz is not made.
		if not os.path.exists(self.file_chains) and nuts_sampler.lower() == "pathfinder":
			trace,record = self._sample_pathfinder(chains,sample_iters,
							random_seed=random_seed,
							progressbar=progressbar,
							pathfinder_kwargs=nuts_sampler_kwargs)
			self.configuration["run"]["pathfinder"] = record
			self._write_configuration()
			config_text = Configuration.dumps(self.configuration)
			print("Saving posterior samples ...")
			trace.attrs[Configuration.ATTRIBUTE] = config_text
			with Initialization.atomic_path(self.file_chains) as tmp:
				trace.to_netcdf(tmp)
			del trace
		#==========================================================================================

		#============================== Optimization =============================================
		# if not os.path.exists(self.file_chains): # Previous version (until 23 Dec 2026)
		elif not os.path.exists(self.file_chains):
			#============= Create or read the initialisation ===============================
			# Initialization.npz holds the method, the parameters of the variational
			# approximation, the loss history and a thinned (float32) history of its mean
			# and standard deviation. An Initialization.pkl of Kalkayotl <= 2.3.0 is read
			# once, converted and removed. A file that cannot be read is renamed to
			# *.unreadable and the initialisation starts afresh.
			init_data = None
			init_record = {"file":os.path.basename(self.file_start)}
			if not os.path.exists(self.file_start) and os.path.exists(self.file_start_pkl):
				print("Converting Initialization.pkl (Kalkayotl <= 2.3.0) to Initialization.npz ...")
				try:
					init_data = Initialization.from_pickle(self.file_start_pkl)
				except Exception as e:
					Initialization.set_aside(self.file_start_pkl,"{0}: {1}".format(type(e).__name__,e))
					init_record["unreadable"] = os.path.basename(self.file_start_pkl)
				else:
					Initialization.save(self.file_start,init_data)
					init_data = Initialization.load(self.file_start)
					os.remove(self.file_start_pkl)
					init_record["converted_from"] = os.path.basename(self.file_start_pkl)
					print("Initialization.pkl converted and removed.")
			elif os.path.exists(self.file_start):
				try:
					init_data = Initialization.load(self.file_start)
				except Exception as e:
					Initialization.set_aside(self.file_start,"{0}: {1}".format(type(e).__name__,e))
					init_record["unreadable"] = os.path.basename(self.file_start)

			if init_data is not None:
				Configuration.check(init_data["configuration"] or None,
					self.configuration,"Initialization.npz",on_mismatch)
				if init_data["method"] != init_method.lower():
					print("NOTE: the existing initialisation was made with {0}; it is kept, and init_method={1} is not used.".format(
						init_data["method"],init_method))
				if init_data.get("warm_start") is not None:
					# Warm start of the fit that made this file (kept across refinements)
					init_record["warm_start"] = dict(init_data["warm_start"],from_file=True)
				try:
					vi = Initialization.restore(init_data,self.Model)
				except ValueError as e:
					print("WARNING: {0}. The initialisation starts afresh.".format(e))
					init_data = None

			if init_data is None:
				vi = Initialization.make(init_method,self.Model)
				if init_start is not None:
					# 24 Dec 2026: warm start of the new approximation
					init_record["warm_start"] = self._warm_start(vi,init_method,init_start,
						init_start_kwargs,random_seed=random_seed,progressbar=progressbar)
				print("Finding initial positions with the {0} method".format(init_method))
				fit_iters = init_iters
			elif init_refine:
				print("Refining the existing initialisation ({0} iterations so far) with {1} more iterations".format(
					init_data["iterations"],init_iters))
				fit_iters = init_iters
			else:
				print("Using the existing initialisation ({0} iterations). Set init_refine=True to refine it.".format(
					init_data["iterations"]))
				fit_iters = 0
			#============================================================================

			#============ Fit the approximation ========================
			tracker_old = None if init_data is None else Initialization.tracker_history(init_data)
			tracker_new = None
			fit_starts = [] if init_data is None else list(init_data.get("fit_starts",[0]))
			iterations = 0 if init_data is None else init_data["iterations"]
			# Optimiser of the variational fits (24 Dec 2026); {} keeps PyMC's default
			fit_optimizer = {} if init_learning_rate is None else \
				{"obj_optimizer":pm.adagrad_window(learning_rate=float(init_learning_rate))}
			if fit_iters > 0:
				callbacks = [
					pm_callbacks.CheckParametersConvergence(
						tolerance=init_absolute_tol,diff="absolute",ord=None),
					pm_callbacks.CheckParametersConvergence(
						tolerance=init_relative_tol,diff="relative",ord=None)]
				fit_starts.append(iterations)
				counter = Initialization.Counter()
				callbacks.append(counter)
				if init_tracker:
					tracker = Initialization.ThinTracker(
						every=Initialization.interval(fit_iters),offset=iterations)
					callbacks.append(tracker)
				# vi.fit(n=fit_iters,callbacks=callbacks,progressbar=True) # until 24 Dec 2026
				vi.fit(n=fit_iters,callbacks=callbacks,progressbar=True,**fit_optimizer)
				iterations += counter.n
				if init_tracker:
					tracker_new = tracker.arrays()

				# Save the initialisation so that later runs can reuse or refine it.
				# Initialization.save(self.file_start,Initialization.state(vi,
				# 	init_data["method"] if init_data is not None else init_method,
				# 	config_text,Initialization.join_trackers(tracker_old,tracker_new),fit_starts,iterations))
				warm = init_record.get("warm_start")
				if warm is not None:
					warm = {k:v for k,v in warm.items() if k != "from_file"}
				Initialization.save(self.file_start,Initialization.state(vi,
					init_data["method"] if init_data is not None else init_method,
					config_text,Initialization.join_trackers(tracker_old,tracker_new),fit_starts,iterations,
					warm_start=warm,variables=Initialization.variable_names(self.Model)))
			approx = vi.approx
			approx.hist = vi.hist
			tracker_all = Initialization.join_trackers(tracker_old,tracker_new)
			init_record.update({"iterations":int(iterations),"refined":bool(init_data is not None and fit_iters > 0)})
			self.configuration["run"]["initialization"] = init_record
			self._write_configuration()
			#===========================================================

			#------------- Plot the initialisation history ----------------
			# Mean and std tracks (thinned) and the negative ELBO of all the fits so far;
			# dotted lines mark where each refinement started.
			fig = plt.figure(figsize=(16, 9))
			mu_ax = fig.add_subplot(221)
			std_ax = fig.add_subplot(222)
			hist_ax = fig.add_subplot(212)
			mu_ax.set_title("Mean track")
			std_ax.set_title("Std track")
			hist_ax.set_title("Negative ELBO track")
			hist_ax.set_yscale("log")
			hist_ax.plot(np.arange(1,len(approx.hist)+1),approx.hist)
			if tracker_all is not None:
				mu_ax.plot(tracker_all[0],tracker_all[1])
				std_ax.plot(tracker_all[0],tracker_all[2])
			for start in fit_starts[1:]:
				# Start of each refinement
				for ax in [mu_ax,std_ax,hist_ax]:
					ax.axvline(start,color="grey",linestyle=":",linewidth=1)
			for ax in [mu_ax,std_ax,hist_ax]:
				ax.set_xlabel("Iteration")
			with Initialization.atomic_path(self.file_vi_loss) as tmp:
				plt.savefig(tmp)
			plt.close()
			#--------------------------------------------------

			#----------- Extract values needed for sampler ---------------------
			mu_point = approx.mean.eval()
			sd_point = approx.std.eval()

			random_seed_list = pm.util._get_seeds_per_chain(random_seed, chains)
			approx_sample = approx.sample(
				draws=chains, 
				random_seed=random_seed_list[0],
				return_inferencedata=False
				)
			initial_points = [approx_sample[i] for i in range(chains)]
			#--------------------------------------------------------------------
			#================================================================================
			

			#=================== Sampling ==================================================
			if nuts_sampler.lower() in ["advi","fullrank_advi","svgd"]:
				print("WARNING: Sampling posterior with the variational method of the initialisation!")
				traces = []
				for chain in np.arange(chains):
					print("sampling chain: {0}".format(chain))
					vi.fit(
						n=tuning_iters,
						progressbar=True,
						**fit_optimizer)
					vi.approx.hist = vi.hist
					approx = vi.approx
					tr = approx.sample(
						draws=sample_iters, 
						random_seed=None,
						return_inferencedata=True)
					traces.append(tr)
				trace = xarray.DataTree.from_dict({"posterior":
						xarray.concat([tr["posterior"].to_dataset().assign_coords(chain=[c])
							for c,tr in enumerate(traces)],dim="chain")})

			elif nuts_sampler == "numpyro":
				#---------- Posterior sampling using default sampler backend (e.g., numpyro) -----------
				trace = pm.sample(
					draws=sample_iters,
					initvals=initial_points,
					nuts_sampler=nuts_sampler,
					tune=tuning_iters,
					chains=chains, 
					progressbar=progressbar,
					target_accept=target_accept,
					discard_tuned_samples=True,
					return_inferencedata=True,
					nuts_sampler_kwargs=nuts_sampler_kwargs,
					model=self.Model
					)

			elif nuts_sampler.lower() == "pymc":
				#--------------- Prepare step ---------------------------------------------
				# Only valid for nuts_sampler == "pymc". 
				# The other samplers adapt steps independently.
				potential = pm.step_methods.hmc.quadpotential.QuadPotentialDiagAdapt(
							n=len(mu_point),
							initial_mean=mu_point,
							initial_diag=sd_point**2, 
							initial_weight=10)

				# PyMC sets the initial step size to step_scale/n**(1/4)
				step = pm.NUTS(
						potential=potential,
						model=self.Model,
						target_accept=target_accept,
						step_scale=step_size*len(mu_point)**0.25
						)
				#----------------------------------------------------------------------------

				print("Sampling the model ...")

				#---------- Posterior -----------
				trace = pm.sample(
					draws=sample_iters,
					initvals=initial_points,
					step=step,
					nuts_sampler=nuts_sampler,
					tune=tuning_iters,
					chains=chains, 
					cores=cores,
					progressbar=progressbar,
					discard_tuned_samples=True,
					return_inferencedata=True,
					model=self.Model
					)
				#--------------------------------
			else:
				#---------- Posterior -----------
				trace = pm.sample(
					draws=sample_iters,
					initvals=initial_points,
					nuts_sampler=nuts_sampler,
					tune=tuning_iters,
					chains=chains, 
					cores=cores,
					progressbar=progressbar,
					target_accept=target_accept,
					discard_tuned_samples=True,
					return_inferencedata=True,
					model=self.Model
					)
				#--------------------------------

			#--------- Save with arviz ------------
			print("Saving posterior samples ...")
			trace.attrs[Configuration.ATTRIBUTE] = config_text
			with Initialization.atomic_path(self.file_chains) as tmp:
				trace.to_netcdf(tmp)
			#-------------------------------------
			del trace
			#================================================================================
		
		if prior_predictive and os.path.exists(self.file_prior):
			diff = Configuration.check(Configuration.read_netcdf(self.file_prior),
				self.configuration,"Prior.nc",on_mismatch)
			if len(diff) > 0:
				self.configuration.setdefault("mismatch",{})["Prior.nc"] = diff
				self._write_configuration()

		if prior_predictive and not os.path.exists(self.file_prior):
			#-------- Prior predictive -------------------
			print("Sampling prior predictive ...")
			# Previous version (a single call; a failing draw stopped the run):
			# prior_pred = pm.sample_prior_predictive(
			# 			draws=prior_iters,
			# 			model=self.Model)
			prior_pred,record = self._sample_prior_predictive(prior_iters,random_seed)
			self.configuration["run"]["prior_sampling"] = record
			self._write_configuration()
			print("Saving prior predictive ...")
			prior_pred.attrs[Configuration.ATTRIBUTE] = Configuration.dumps(self.configuration)
			with Initialization.atomic_path(self.file_prior) as tmp:
				prior_pred.to_netcdf(tmp)
			#---------------------------------------------

		print("Sampling done!")

	def _warm_start(self,vi,init_method,init_start,init_start_kwargs=None,random_seed=None,progressbar=True):
		"""Sets the starting mean (and spread) of a new variational approximation.

		The warm start is a multi-path Pathfinder fit (``init_start="pathfinder"``,
		Zhang et al. 2022, pymc-extras) or a short mean-field ADVI fit
		(``init_start="advi"``). Its draws, in the unconstrained space in which the
		approximation is defined, give the starting mean of ``vi`` and, depending on
		``covariance``, its starting standard deviations ("diag") or Cholesky factor
		("full", only for full-rank ADVI). The variables are matched by name.

		Parameters
		----------
		vi : pymc.variational.Inference
		    New approximation made by :func:`kalkayotl.Initialization.make`.
		init_method : {"fullrank_advi", "advi"}
		    Its method.
		init_start : {"pathfinder", "advi"}
		    Warm-start method.
		init_start_kwargs : dict, optional
		    See :meth:`run`.
		random_seed : int, optional
		    Seed.
		progressbar : bool, default True
		    Show the progress bar.

		Returns
		-------
		dict
		    Record of the warm start, for ``Run_configuration.json``.
		"""
		import time
		from pymc.blocking import DictToArrayBijection

		assert init_start in ["pathfinder","advi"], "Error: init_start must be None, 'pathfinder' or 'advi'"
		method = init_method.lower()
		assert method in ["fullrank_advi","advi"], \
			"Error: init_start works with init_method 'fullrank_advi' or 'advi' (got {0})".format(init_method)

		kwargs = dict(init_start_kwargs or {})
		covariance = kwargs.pop("covariance","diag")
		shrinkage  = float(kwargs.pop("shrinkage",0.5))
		assert covariance in ["none","diag","full"], "Error: covariance must be 'none', 'diag' or 'full'"
		if covariance == "full" and method != "fullrank_advi":
			print("NOTE: covariance='full' needs init_method='fullrank_advi'; 'diag' is used.")
			covariance = "diag"

		record = {"method":init_start,"covariance":covariance}
		t0 = time.time()
		print("Warm start of the initialisation with {0} ...".format(init_start))

		#------------ Draws of the warm start (unconstrained, flat) -------------
		if init_start == "pathfinder":
			try:
				from pymc_extras.inference.pathfinder.multipath import multipath_pathfinder
				from pymc_extras.inference.pathfinder.lbfgs import LBFGSConfig
			except ImportError as e:
				raise ImportError("init_start='pathfinder' needs the pymc-extras package.") from e
			model = pm.model.fgraph.clone_model(self.Model)
			for name,value in self.starting_points.items():
				if name in model.named_vars:
					model.set_initval(model.named_vars[name],np.asarray(value))
			point_map = DictToArrayBijection.map(model.initial_point()).point_map_info
			N = int(sum(np.prod(shape,dtype=int) for _,shape,*_ in point_map))
			lbfgs_config = kwargs.pop("lbfgs_config",None) or LBFGSConfig()
			lbfgs_config = lbfgs_config.set_default_maxcor(N)
			options = {"num_paths":4,"num_draws_per_path":1000,"num_elbo_draws":10,"jitter":2.0}
			options.update(kwargs)
			with _tensor_names_as_given():
				result = multipath_pathfinder(model,
						num_draws=options["num_paths"]*options["num_draws_per_path"],
						lbfgs_config=lbfgs_config,
						importance_sampling=None,
						progressbar=progressbar,
						random_seed=random_seed,
						**options)
			samples = np.asarray(result.samples)          # (paths, draws, N)
			samples = samples.reshape((-1,options["num_draws_per_path"],N))
			elbo = np.asarray(result.elbo_argmax,dtype=float).ravel()
			if elbo.shape[0] != samples.shape[0]:
				elbo = np.full(samples.shape[0],np.nan)
			# Highest-ELBO path with finite draws (failed paths may hold non-finite values)
			finite = np.array([np.all(np.isfinite(sp)) for sp in samples])
			if not np.any(finite):
				raise RuntimeError("Warm start: every Pathfinder path returned non-finite draws.")
			score = np.where(finite & np.isfinite(elbo),elbo,-np.inf)
			best = int(np.argmax(score)) if np.any(np.isfinite(score)) else int(np.argmax(finite))
			draws = samples[best]
			record.update({"options":{k:v for k,v in options.items()},
					"elbo_paths":[None if not np.isfinite(e) else float(e) for e in elbo],"path_used":best,
					"lbfgs_niter":np.asarray(result.lbfgs_niter).ravel().tolist()})
			print("Pathfinder: ELBO of the paths {0}; path {1} used.".format(np.round(elbo,1).tolist(),best))
		else:
			iterations = int(kwargs.pop("iterations",20000))
			mf = pm.ADVI(model=self.Model)
			mf.fit(n=iterations,progressbar=progressbar)
			mf_mean = mf.approx.mean.eval()
			mf_std  = mf.approx.std.eval()
			point_map = [(name,shape,None,None) for name,(_,_,shape,_) in
						 [(n,v) for n,v in mf.approx.groups[0].ordering.items()]]
			draws = None
			record.update({"iterations":iterations})
		#--------------------------------------------------------------------------

		#------------ Flat layout of the source -----------------------------------
		src = {}
		start = 0
		for name,shape,*_ in point_map:
			size = int(np.prod(shape,dtype=int))
			src[name] = slice(start,start+size)
			start += size
		#--------------------------------------------------------------------------

		#------------ Mean and spread in the order of the approximation -----------
		group = vi.approx.groups[0]
		order = [(name,sl) for name,(_,sl,_,_) in group.ordering.items()]
		missing = [name for name,_ in order if name not in src]
		if len(missing) > 0:
			raise ValueError("Warm start: variables not found in the warm-start draws: {0}".format(missing))
		idx = np.concatenate([np.arange(src[name].start,src[name].stop) for name,_ in order])
		if draws is not None:
			draws = draws[:,idx]
			mean  = draws.mean(axis=0)
			std   = draws.std(axis=0)
		else:
			mean  = mf_mean[idx]
			std   = mf_std[idx]
		std = np.clip(std,1e-6,None)
		dtype = group.params_dict["mu"].get_value().dtype
		group.params_dict["mu"].set_value(mean.astype(dtype))

		if method == "fullrank_advi":
			n = mean.shape[0]
			if covariance == "diag":
				L = np.diag(std)
			elif covariance == "full":
				cov = np.cov(draws,rowvar=False)
				cov = (1.0-shrinkage)*cov + shrinkage*np.diag(np.diag(cov))
				cov[np.diag_indices(n)] = np.clip(np.diag(cov),1e-12,None)
				L = np.linalg.cholesky(cov + 1e-10*np.mean(np.diag(cov))*np.eye(n))
			if covariance != "none":
				group.params_dict["L_tril"].set_value(L[np.tril_indices(n)].astype(dtype))
		elif covariance != "none":
			# Mean-field: sigma = softplus(rho)
			group.params_dict["rho"].set_value(np.log(np.expm1(std)).astype(dtype))
		#--------------------------------------------------------------------------

		record["time_s"] = float(time.time()-t0)
		print("Warm start done in {0:.0f} s.".format(record["time_s"]))
		return record

	def _sample_pathfinder(self,chains,draws,random_seed=None,progressbar=True,pathfinder_kwargs=None):
		"""Draws the posterior samples from Pathfinder approximations, one per chain.

		Each chain is an independent call of :func:`pymc_extras.inference.fit_pathfinder`
		(multi-path Pathfinder with Pareto-smoothed importance sampling, Zhang et al.
		2022), started from the observed values of the sources and with its own seed,
		so R-hat and the ESS compare independent fits.

		Parameters
		----------
		chains : int
		    Number of independent fits.
		draws : int
		    Draws per fit.
		random_seed : int, optional
		    Base seed.
		progressbar : bool, default True
		    Show the progress bars.
		pathfinder_kwargs : dict, optional
		    Options of ``fit_pathfinder``. Defaults here: ``num_paths=4``,
		    ``num_draws_per_path=1000``, ``jitter=2.0``, ``importance_sampling="psis"``.

		Returns
		-------
		trace : xarray.DataTree
		    With the group ``posterior``.
		record : dict
		    Options, seeds, times, Pareto k and paths of each fit, for ``Run_configuration.json``.

		Notes
		-----
		A Pareto k above 0.7 means that the importance sampling could not correct the
		approximation: the draws are then only approximate and NUTS should be used to
		confirm the result. In mixture models the component labels may differ between
		fits, as between NUTS chains.
		"""
		try:
			from pymc_extras.inference import fit_pathfinder
		except ImportError as e:
			raise ImportError("nuts_sampler='pathfinder' needs the pymc-extras package "+
				"(e.g. pip install 'pymc-extras==0.17.0' for PyMC 6.4).") from e

		kwargs = {"num_paths":4,"num_draws_per_path":1000,"jitter":2.0,"importance_sampling":"psis"}
		kwargs.update(pathfinder_kwargs or {})
		seeds = pm.util._get_seeds_per_chain(random_seed,chains)
		initvals = {k:np.asarray(v) for k,v in self.starting_points.items()
					if k in self.Model.named_vars}

		record = {"options":dict(kwargs),"seeds":[int(sd) for sd in seeds],"fits":[]}
		parts = []
		for c in range(chains):
			print("Pathfinder fit {0} of {1} ...".format(c+1,chains))
			with _tensor_names_as_given():
				dt = fit_pathfinder(model=self.Model,
						num_draws=draws,
						random_seed=int(seeds[c]),
						progressbar=progressbar,
						initvals=initvals,
						**kwargs)
			ds = dt["posterior"].to_dataset().assign_coords(chain=[c])
			parts.append(ds)
			info = dt["pathfinder"].to_dataset()
			fit = {}
			for key in ["pareto_k","num_successful_paths","total_time","compile_time","compute_time"]:
				if key in info.data_vars:
					fit[key] = info[key].values.item()
			record["fits"].append(fit)
			print("Pathfinder fit {0}: Pareto k = {1:.2f}, {2} successful paths, {3:.0f} s".format(
				c+1,fit.get("pareto_k",np.nan),fit.get("num_successful_paths","?"),fit.get("total_time",np.nan)))
			if fit.get("pareto_k",0.0) > 0.7:
				print("WARNING: Pareto k > 0.7: the importance sampling could not correct the "+
					"approximation of fit {0}; confirm the result with NUTS.".format(c+1))
		trace = xarray.DataTree.from_dict({"posterior":xarray.concat(parts,dim="chain")})
		return trace,record

	@staticmethod
	def _is_old_linear(file,group):
		"""True if the file has a linear velocity field of Kalkayotl <= 2.3 (6D::omega of shape (2,3), no 6D::T).
		"""
		try:
			with xarray.open_datatree(file) as dt:
				data = dt[group].data_vars
				return "6D::omega" in data and "6D::T" not in data and data["6D::omega"].ndim == 4
		except Exception:
			return False    # unreadable files are dealt with by Configuration.unreadable_netcdf

	def _sample_prior_predictive(self,draws,random_seed=None,n_chunks=10,max_tries=5):
		"""Draws the prior predictive samples, redrawing those that fail.

		The draws are first made in one call. If that call raises a numerical
		error (e.g. a ``ZeroDivisionError`` of the numba backend) or returns
		non-finite values in the prior group, the draws are made instead in
		``n_chunks`` chunks with independent seeds, and a failing chunk is
		redrawn with a new seed, up to ``max_tries`` times. A chunk that still
		fails is left out with a warning. Only if every chunk fails, which
		points to a bug rather than a rare numerical event, is an error raised
		(the posterior is already saved by then).

		Parameters
		----------
		draws : int
		    Number of prior samples.
		random_seed : int, optional
		    Base seed. Default: a new one, which is recorded.
		n_chunks : int, default 10
		    Number of chunks after a failure.
		max_tries : int, default 5
		    Attempts per chunk.

		Returns
		-------
		prior_pred : xarray.DataTree
		    The samples.
		record : dict
		    Base seed, draws, chunks and the failures, for ``Run_configuration.json``.
		"""
		errors = (ZeroDivisionError,FloatingPointError,OverflowError)
		base_seed = int(random_seed) if random_seed is not None else int(np.random.SeedSequence().entropy % 2**63)
		children = np.random.SeedSequence(base_seed).spawn(1 + n_chunks*max_tries)
		seeds = [int(c.generate_state(1,dtype=np.uint64)[0] % 2**63) for c in children]
		record = {"seed":base_seed,"draws":int(draws),"chunks":1,"failures":[]}

		def draw(n,seed):
			dt = pm.sample_prior_predictive(draws=n,model=self.Model,random_seed=seed)
			bad = [str(k) for k,v in dt["prior"].data_vars.items()
					if np.issubdtype(v.dtype,np.number) and not np.all(np.isfinite(v.values))]
			if len(bad) > 0:
				raise FloatingPointError("non-finite values in " + ", ".join(bad))
			return dt

		#------------ Usual case: one call --------------
		try:
			return draw(draws,seeds[0]),record
		except errors as e:
			reason = "{0}: {1}".format(type(e).__name__,e)
			record["failures"].append({"chunk":"all","error":reason})
			print("WARNING: the prior predictive failed ({0}). It is drawn again in {1} chunks.".format(
				reason,n_chunks))
		#------------------------------------------------

		#------------ Chunks with retries ---------------
		sizes = [len(c) for c in np.array_split(np.arange(draws),n_chunks) if len(c) > 0]
		record["chunks"] = len(sizes)
		parts = []
		k = 1
		for i,n in enumerate(sizes):
			for t in range(max_tries):
				try:
					parts.append(draw(n,seeds[k]))
					k += 1
					break
				except errors as e:
					k += 1
					record["failures"].append({"chunk":i,"try":t,"error":"{0}: {1}".format(type(e).__name__,e)})
			else:
				print("WARNING: prior predictive chunk {0} failed {1} times and is left out.".format(i,max_tries))
		record["draws"] = int(sum(int(p["prior"].sizes["draw"]) for p in parts))
		if len(parts) == 0:
			raise RuntimeError("Every chunk of the prior predictive failed: {0}".format(record["failures"][-1]["error"]))
		#------------------------------------------------

		#------------ Join the chunks along draw --------
		groups = {}
		for name,node in parts[0].children.items():
			ds = node.to_dataset()
			if "draw" in ds.dims:
				ds = xarray.concat([p[name].to_dataset() for p in parts],dim="draw")
				ds = ds.assign_coords(draw=np.arange(ds.sizes["draw"]))
			groups["/"+name] = ds
		prior_pred = xarray.DataTree.from_dict(groups)
		prior_pred.attrs.update(parts[0].attrs)
		print("Prior predictive: {0} draws in {1} chunks; {2} redrawn.".format(
			record["draws"],record["chunks"],len(record["failures"])-1))
		return prior_pred,record
		


	def load_trace(self,file_chains=None):
		"""Loads the posterior (and prior) samples saved by :meth:`run`.

		It must be called before the analysis methods. :meth:`load_data` and
		:meth:`setup` must have been called with the same arguments as in the run.

		Parameters
		----------
		file_chains : str, optional
		    File with the chains. Default: ``Chains.nc`` in ``dir_out``.
		"""

		file_chains = self.file_chains if (file_chains is None) else file_chains

		if not hasattr(self,"ID"):
			#----- Load identifiers ------
			self.ID = pn.read_csv(self.file_ids).to_numpy().flatten()

		print("Loading existing samples ... ")

		#---------Load posterior ---------------------------------------------------
		try:
			posterior = az.from_netcdf(file_chains)
			# print("------------ RENAMING DIMENSION ----------------------------")
			# print(posterior.posterior["6D::corr"].dims)
			# posterior.posterior.variables["6D::corr"].dims = ("chain","draw","component","coordinate","coordinates")
			# print(posterior.posterior["6D::corr"].dims)
			# print("------------------------------------------------------------")
			# print("------------ ADDING DIMENSION -----------------------------------")
			# print(posterior.posterior.dims)
			# posterior.posterior = posterior.posterior.assign_coords({"coordinates": ["X","Y","Z","U","V","W"]})
			# print(posterior.posterior.dims)
			# print("-----------------------------------------------------------------")
		except ValueError:
			sys.exit("ERROR at loading {0}".format(file_chains))
		#------------------------------------------------------------------------

		#----------- Check and restore the run configuration --------------------
		stored = posterior.attrs.get(Configuration.ATTRIBUTE)
		if "setup" in self.configuration:
			diff = Configuration.check(stored,self.configuration,file_chains,on_mismatch="warn")
			if stored is not None and len(diff) == 0 and "run" not in self.configuration:
				# Analysis-only session: recover the sampler settings of these chains
				self.configuration["run"] = json.loads(stored).get("run")
				self._write_configuration()
		#------------------------------------------------------------------------

		#----------- Load prior -------------------------------------------------
		try:
			prior = az.from_netcdf(self.file_prior)
		except:
			prior = None
			self.ds_prior = None
		
		if prior is not None:
			for group in prior.children:
				if group not in posterior.children:
					posterior[group] = prior[group]
			self.ds_prior = posterior["prior"].to_dataset()
		#-------------------------------------------------------------------------

		self.trace = posterior

		#---------Load posterior ---------------------------------------------------
		try:
			self.ds_posterior = self.trace["posterior"].to_dataset()
		except (ValueError,KeyError):
			sys.exit("There is no posterior in trace")
		#------------------------------------------------------------------------

		#------- Variable names -----------------------------------------------------------
		source_variables = list(filter(lambda x: ( ("source" in x)
											 or ("distance" in x)
											),
											self.ds_posterior.data_vars))
		cluster_variables = list(filter(lambda x: ( ("loc" in x) 
											or ("corr" in x)
											or ("std" in x)
											or ("std" in x)
											or ("weights" in x)
											or ("beta" in x)
											or ("gamma" in x)
											or ("rt" in x)
											or ("kappa" in x)
											or ("omega" in x)
											or (x.split("::")[-1] in ["T","T_off"])
											or ("nu" in x)
											or ("age" in x)
											),
											self.ds_posterior.data_vars))
	
		distance_var    = source_variables.copy()
		cluster_sts_var = cluster_variables.copy()
		trace_variables = cluster_variables.copy()
		cluster_loc_var = cluster_variables.copy()
		cluster_std_var = cluster_variables.copy()
		cluster_cor_var = cluster_variables.copy()
		cluster_ppc_var = cluster_variables.copy()

		#----------- Case specific variables -------------
		tmp_dst   = source_variables.copy()
		tmp_sts   = cluster_variables.copy()
		tmp_srcs  = source_variables.copy()
		tmp_plts  = cluster_variables.copy()
		tmp_loc   = cluster_variables.copy()
		tmp_stds  = cluster_variables.copy()
		tmp_corr  = cluster_variables.copy()
		tmp_ppc   = cluster_variables.copy()

		for var in tmp_srcs:
			if (("_pos" in var) or 
			("_vel" in var) or 
			("distance" in var)):
				source_variables.remove(var)

		for var in tmp_dst:
			if not "distance" in var:
				distance_var.remove(var)

		for var in tmp_plts:
			if self.D in [3,6]:
				if "corr" in var:
					trace_variables.remove(var)
				if "lnv" in var and "std" not in var:
					trace_variables.remove(var)
				if var.split("::")[-1] == "T":   # its elements are combinations of kappa, omega and gamma
					trace_variables.remove(var)

		for var in tmp_sts:
			if self.D in [3,6]:
				if not ("loc" in var 
					or "std" in var
					or "weights" in var
					or "nu" in var
					or "corr" in var 
					or "omega" in var
					or "gamma" in var
					or var.split("::")[-1] in ["T","T_off"]
					or "kappa" in var
					or "tau" in var
					or "age" in var
					):
					cluster_sts_var.remove(var)

		for var in tmp_loc:
			if "loc" not in var:
				cluster_loc_var.remove(var)

		for var in tmp_stds:
			if "std" not in var:
				cluster_std_var.remove(var)

		for var in tmp_corr:
			if "corr" not in var:
				cluster_cor_var.remove(var)

		for var in tmp_ppc:
			if "corr" in var:
				cluster_ppc_var.remove(var)

		#----------------------------------------------------

		self.source_variables  = source_variables
		self.cluster_variables = cluster_variables
		self.trace_variables   = trace_variables
		self.cluster_sts_var   = cluster_sts_var
		self.distance_var      = distance_var
		self.loc_variables     = cluster_loc_var
		self.std_variables     = cluster_std_var
		self.cor_variables     = cluster_cor_var
		self.chk_variables     = cluster_ppc_var

		# print(self.source_variables)
		# print(self.cluster_variables)
		# print(self.trace_variables)
		# print(self.distance_var)
		# print(self.cluster_sts_var)
		# print(self.loc_variables)
		# print(self.std_variables)
		# print(self.cor_variables)
		# print(self.chk_variables)
		# sys.exit()

	def convergence(self):
		"""Prints the convergence diagnostics of the chains.

		For each variable it prints the mean Gelman-Rubin statistic (R-hat; values
		close to 1 indicate convergence) and the mean effective sample size.
		"""
		print("Computing convergence statistics ...")
		rhat  = az.rhat(self.ds_posterior)
		ess   = az.ess(self.ds_posterior)

		print("Gelman-Rubin statistics:")
		for var in self.ds_posterior.data_vars:
			print("{0} : {1:2.4f}".format(var,np.mean(rhat[var].values)))

		print("Effective sample size:")
		for var in self.ds_posterior.data_vars:
			print("{0} : {1:2.4f}".format(var,np.mean(ess[var].values)))

		# print("Step size:")
		# for i,val in enumerate(self.trace.sample_stats["step_size"].mean(dim="draw")):
		# 	print("Chain {0}: {1:3.8f}".format(i,val))

	def _trace_units(self,var_name,label):
		"""Units of a trace panel, from its variable name and coordinate label.
		"""
		if var_name.split("::")[-1].startswith("offset_"):
			return None
		# if var_name.split("::")[-1] in ["kappa","omega","T"]:   # Previous version (until 2.3)
		if var_name.split("::")[-1] in ["kappa","kappa_mu","kappa_sigma","omega","omega_sigma",
			"gamma","gamma_sigma","T","T_off"]:
			return "$km\\,s^{-1}\\, pc^{-1}$"
		if self.sampling_space != "physical":
			return "mas"
		if label in ["X","Y","Z"]:
			return "$pc$"
		if label in ["U","V","W"]:
			return "$km\\,s^{-1}$"
		return None

	def _plot_trace_page(self,pdf,var_names,title,coords=None,figsize=None,
		divergences=True,combined=False,compact=False,labeller=None,units=None,
		fontsize_title=16,legend=False):
		"""Draw one page of trace plots with ArviZ >= 1.3 and add it to pdf."""
		pc_kwargs = {} if figsize is None else {"figure_kwargs":{"figsize":figsize}}
		visuals = None if divergences else {"divergence":False}
		pc = az.plot_trace_dist(self.ds_posterior,
				var_names=var_names,
				coords=coords,
				compact=compact,
				combined=combined,
				labeller=labeller,
				visuals=visuals,
				backend="matplotlib",
				**pc_kwargs)

		for var_name in var_names:
			if var_name not in pc.viz["plot"]:
				continue
			axes = pc.viz["plot"][var_name]
			dist  = np.atleast_1d(axes.sel(column="dist").values).ravel()
			trace = np.atleast_1d(axes.sel(column="trace").values).ravel()
			for ax_d,ax_t in zip(dist,trace):
				#--- The parameter label and its units go on the trace's y axis ---
				label = ax_t.get_ylabel()
				unit  = units if units is not None else self._trace_units(var_name,label.split("\n")[-1].split(", ")[-1])
				if unit is not None:
					ax_t.set_ylabel("{0} [{1}]".format(label,unit) if label else unit)
				ax_d.set_xlabel("")
			trace[-1].set_xlabel("Iteration")

		fig = pc.viz["figure"].item()
		if legend and not combined:
			# Colours taken from the plot itself, one per chain, so that they always agree
			colors  = pc.get_aes_as_dataset("color")
			colors  = colors["mapping"] if "mapping" in colors else colors[var_names[0]]
			handles = [mlines.Line2D([],[],color=colors.sel(chain=c).item(),label=str(c))
						for c in self.ds_posterior.coords["chain"].values]
			fig.legend(handles=handles,title="Chain",loc="center left",bbox_to_anchor=(1.0,0.5))
		fig.suptitle(title,fontsize=fontsize_title)
		pdf.savefig(fig,bbox_inches='tight')
		plt.close(fig)

	def plot_chains(self,
		file_plots=None,
		IDs=None,
		divergences='bottom', 
		figsize=None, 
		lines=None, 
		combined=False,
		compact=False,
		legend=False,
		plot_kwargs=None, 
		hist_kwargs=None, 
		trace_kwargs=None,
		fontsize_title=16):
		"""Plots the traces and distributions of the chains to ``Traces.pdf``.

		Parameters
		----------
		file_plots : str, optional
		    Output PDF file. Default: ``Traces.pdf`` in ``dir_out``.
		IDs : list of str, optional
		    Identifiers of sources whose traces are plotted. None plots only the
		    population parameters.
		divergences : str or bool, default "bottom"
		    Mark the divergent transitions (any value except False or None).
		figsize : tuple, optional
		    Figure size.
		combined, compact : bool, default False
		    As in :func:`arviz.plot_trace_dist`.
		fontsize_title : int, default 16
		    Font size of the titles.
		legend : bool, default False
		    Add a legend with the number of each chain (ignored if ``combined``), as
		    used by the parameter ``chains`` of :meth:`save_statistics`.
		lines, plot_kwargs, hist_kwargs, trace_kwargs
		    Kept for compatibility with scripts written for ArviZ 0.x. ArviZ 1 has no
		    equivalent, so they are ignored with a warning.
		"""
		if IDs is None and len(self.cluster_variables) == 0:
			return

		# ignored = {"lines":lines,"legend":legend,"plot_kwargs" # Previous version (until 31 Dec 2026)
		ignored = {"lines":lines,"plot_kwargs":plot_kwargs,
					"hist_kwargs":hist_kwargs,"trace_kwargs":trace_kwargs}
		ignored = [k for k,v in ignored.items() if v not in [None,False]]
		if len(ignored) > 0:
			warnings.warn("plot_chains ignores {0} with ArviZ >= 1".format(ignored))

		print("Plotting traces ...")

		file_plots = self.dir_out+"/Traces.pdf" if (file_plots is None) else file_plots
		show_div = divergences not in [False,None]

		pdf = PdfPages(filename=file_plots)

		if IDs is not None:
			#--------- Loop over ID in list ---------------
			for i,ID in enumerate(IDs):
				id_in_IDs = np.isin(self.ID,ID)
				if not np.any(id_in_IDs) :
					sys.exit("{0} {1} is not valid. Use strings".format(self.id_name,ID))
				self._plot_trace_page(pdf,
					var_names=self.source_variables,
					title=self.id_name +" "+ID,
					coords={"source_id":[ID]},
					figsize=figsize,
					divergences=show_div,
					combined=combined,
					compact=compact,
					labeller=az.labels.NoVarLabeller(),
					units=None if self.D > 1 else ("$pc$" if self.sampling_space == "physical" else "mas"),
					fontsize_title=fontsize_title,
					legend=legend)

		for var_name in self.trace_variables:
			self._plot_trace_page(pdf,
				var_names=[var_name],
				title="Population parameter: {}".format(var_name),
				figsize=figsize,
				divergences=show_div,
				combined=combined,
				compact=compact,
				labeller=az.labels.NoVarLabeller(),
				fontsize_title=fontsize_title,
				legend=legend)

		pdf.close()

	def plot_prior_check(self,
		file_plots=None,
		figsize=None,
		chains=None
		):
		"""Plots the prior and posterior distributions of the population parameters to ``Prior_check.pdf``.

		Needs the prior samples, i.e. :meth:`run` with ``prior_predictive=True``;
		otherwise the plot is skipped with a warning.

		Parameters
		----------
		file_plots : str, optional
		    Output PDF file. Default: ``Prior_check.pdf`` in ``dir_out``.
		figsize : tuple, optional
		    Figure size.
		chains : list of int, optional
		    Chains of the posterior to use. Default: all.
		"""

		print("Plotting checks ...")
		file_plots = self.dir_out+"/Prior_check.pdf" if (file_plots is None) else file_plots

		if self.ds_prior is None:
			warnings.warn("There are no prior samples, the prior check is skipped.")
			return

		prior     = self.ds_prior
		posterior = self.ds_posterior
		if chains is not None:
			posterior = posterior.sel(chain=chains)
		data = xarray.DataTree.from_dict({"prior":prior,"posterior":posterior})

		pdf = PdfPages(filename=file_plots)
		for var in self.chk_variables:
			if var not in prior.data_vars or var not in posterior.data_vars:
				continue
			n_panels = int(np.prod([n for d,n in posterior[var].sizes.items()
							if d not in ["chain","draw"]]))
			n_rows = int(np.ceil(n_panels/3))
			pc_kwargs = {"col_wrap":3,"figure_kwargs":{"figsize":
				(12,3*n_rows) if figsize is None else figsize}}
			pc = az.plot_prior_posterior(data,
				var_names=[var],
				labeller=az.labels.NoVarLabeller(),
				backend="matplotlib",
				**pc_kwargs)
			fig = pc.viz["figure"].item()
			fig.suptitle(var)
			pdf.savefig(fig,bbox_inches='tight')
			plt.close(fig)
		pdf.close()

	def _extract(self,group="posterior",n_samples=None,chains=None):
		if group == "posterior":
			data = self.ds_posterior.data_vars
		elif group == "prior":
			data = self.ds_prior.data_vars
		else:
			sys.exit("Group not recognized")

		#================ Sources ============================================
		#------------ Extract sources ---------------------------------------
		srcs = np.array([data[var].values for var in self.source_variables])
		#--------------------------------------------------------------------

		#------ Organize sources -----
		srcs = srcs.squeeze(axis=0)
		srcs = np.moveaxis(srcs,2,0)
		#-----------------------------

		#------ Dimensions -----
		n,nc,ns,nd = srcs.shape
		#-----------------------

		#--- Extract selected chains -----------
		if chains is not None:
			nc = len(chains)
			#--- Extract chains --------------------
			srcs = srcs[:,chains]
			#--------------------------------------

		#-------- Merge chains ----------
		srcs = srcs.reshape((n,nc*ns,nd))
		#--------------------------------
		
		#--------------------------------------

		#------------------ Sample --------------------------------
		# Evenly thinned subset across all the (merged) chains.
		# Previously the last n_samples draws of the merged array:
		# if n_samples is not None:
		# 	idx = np.arange(srcs.shape[1]-n_samples,srcs.shape[1])
		# 	srcs = srcs[:,idx]
		if n_samples is not None:
			idx = self._thin_indices(srcs.shape[1],n_samples)
			srcs = srcs[:,idx]
		#-----------------------------------------------------------
		#=====================================================================


		#============== Parameters ===========================================
		#----------- Extract location ---------------------------------------
		if len(self.loc_variables) == 0:
			locs = np.array(self.parameters["location"])
			locs = np.swapaxes(locs,0,1)[:,np.newaxis,np.newaxis,:]
			locs = np.tile(locs,(1,nc,ns,1))

		else:
			locs = np.array([data[var].values for var in self.loc_variables])
		#--------------------------------------------------------------------

		#----------- Extract stds -------------------------------------------
		if len(self.std_variables) == 0:
			stds = np.array(self.parameters["std"])
			stds = stds[:,np.newaxis,np.newaxis,:]
			stds = np.tile(stds,(1,nc,ns,1))
		else:
			if any(["pos" in var or "vel" in var for var in self.std_variables]):
				for var in self.std_variables:
					if "pos" in var:
						stds_pos = np.array([data[var].values])
					if "vel" in var:
						stds_vel = np.array([data[var].values])
				stds = np.zeros((
							stds_pos.shape[0],
							stds_pos.shape[1],
							stds_pos.shape[2],6))
				stds[:,:,:,:3] = stds_pos
				stds[:,:,:,3:] = stds_vel
			else:
				stds = np.array([data[var].values for var in self.std_variables])
		#------------------------------------------------------------------------

		#----------- Extract correlations -------------------------------
		if len(self.std_variables) == 0:
			cors = np.array(self.parameters["corr"])
			cors = cors[:,np.newaxis,np.newaxis,:]
			cors = np.tile(cors,(1,nc,ns,1,1))
		else:
			if any(["pos" in var or "vel" in var for var in self.cor_variables]):
				for var in self.cor_variables:
					if "pos" in var:
						cors_pos = np.array([data[var].values])
					elif "vel" in var:
						cors_vel = np.array([data[var].values])
					else:
						sys.exit("Neither pos nor vel in variables")
				cors = np.zeros((
							cors_pos.shape[0],
							cors_pos.shape[1],
							cors_pos.shape[2],6,6))
				cors[:,:,:,:3,:3] = cors_pos
				cors[:,:,:,3:,3:] = cors_vel
			elif self.D == 1:
				cors = np.ones_like(stds)
			else:
				cors = np.array([data[var].values for var in self.cor_variables])
		#------------------------------------------------------------------------

		#--------- Reorder indices ----------------------
		if "GMM" in self.prior:
			locs = np.squeeze(locs, axis=0)
			stds = np.squeeze(stds, axis=0)
			cors = np.squeeze(cors, axis=0)

			locs = np.moveaxis(locs,2,0)
			stds = np.moveaxis(stds,2,0)
			cors = np.moveaxis(cors,2,0)

			if str(self.D)+"D::weights" in self.cluster_variables:
				amps = np.array(data[str(self.D)+"D::weights"].values)
				amps = np.moveaxis(amps,2,0)
			else:
				amps = np.array(self.parameters["weights"])
				amps = amps[:,np.newaxis,np.newaxis]
				amps = np.tile(amps,(1,nc,ns))
		else:
			amps = np.ones_like(locs)[:,:,:,0]
		#-------------------------------------------------
		
		#---------- One or multiple chains -------
		ng,nc,ns,nd = locs.shape
		if chains is not None:
			nc = len(chains)

			#--- Extract chain ----
			amps = amps[:,chains]
			locs = locs[:,chains]
			stds = stds[:,chains]
			cors = cors[:,chains]
			#----------------------
		#-------------------------------------------

		#-------- Merge chains --------------
		amps = amps.reshape((ng,nc*ns))
		locs = locs.reshape((ng,nc*ns,nd))
		stds = stds.reshape((ng,nc*ns,nd))
		cors = cors.reshape((ng,nc*ns,nd,nd))
		#------------------------------------

		#--------------- Evenly thinned subset (see sources) ---------
		# Previously the last n_samples draws:
		# if n_samples is not None:
		# 	idx = np.arange(locs.shape[1]-n_samples,locs.shape[1])
		if n_samples is not None:
			idx = self._thin_indices(locs.shape[1],n_samples)

			amps = amps[:,idx]
			locs = locs[:,idx]
			stds = stds[:,idx]
			cors = cors[:,idx]
		#------------------------------------------------------------

		#------- Construct covariances ---------------
		covs = np.zeros_like(cors)
		for i,(std,cor) in enumerate(zip(stds,cors)):
			for j,(st,co) in enumerate(zip(std,cor)):
				covs[i,j] = np.diag(st).dot(
							co.dot(np.diag(st)))
		#----------------------------------------------
		#===========================================================================

		return srcs,amps,locs,covs

	@staticmethod
	def _thin_indices(n_total,n_samples):
		"""Indices of ``n_samples`` draws evenly spread over ``n_total`` merged draws.

		Parameters
		----------
		n_total : int
		    Number of draws (all chains merged).
		n_samples : int
		    Number of draws wanted; all of them if it is not smaller than ``n_total``.

		Returns
		-------
		ndarray of int
		"""
		if n_samples >= n_total:
			return np.arange(n_total)
		return np.unique(np.round(np.linspace(0,n_total-1,n_samples)).astype(int))

	@staticmethod
	def _mixture_log_likelihood(srcs,amps,locs,covs,use_prior=True,chunk_size=500):
		"""Log-likelihood of each source under each mixture component, draw by draw.

		Vectorised over sources and components; the draws are processed in chunks
		to limit memory.

		Parameters
		----------
		srcs : ndarray, shape (n_sources, n_draws, n_dims)
		    Latent source values.
		amps : ndarray, shape (n_components, n_draws)
		    Component weights.
		locs : ndarray, shape (n_components, n_draws, n_dims)
		    Component locations.
		covs : ndarray, shape (n_components, n_draws, n_dims, n_dims)
		    Component covariances (in 1D, shape (n_components, n_draws, 1)).
		use_prior : bool, default True
		    Add the logarithm of the (normalised) weights.
		chunk_size : int, default 500
		    Number of draws processed at once.

		Returns
		-------
		ndarray, shape (n_sources, n_draws, n_components)
		"""
		n,ns,nd = srcs.shape
		ng = locs.shape[0]
		if covs.ndim == 3:
			# 1D: _extract gives the variances, shape (n_components, n_draws, 1)
			covs = covs[...,None]
		log_lk = np.empty((n,ns,ng))
		eye = np.eye(nd)
		log_2pi = nd*np.log(2.*np.pi)
		for a in range(0,ns,chunk_size):
			b = min(a+chunk_size,ns)
			#-------- Cholesky factors (ng, s, nd, nd) -------------
			cov = covs[:,a:b]
			try:
				chol = np.linalg.cholesky(cov)
			except np.linalg.LinAlgError:
				# Nearly singular covariances: add a small relative jitter
				scale = np.trace(cov,axis1=-2,axis2=-1)[...,None,None]/nd
				chol = np.linalg.cholesky(cov + 1e-10*scale*eye)
			log_det = 2.*np.log(np.diagonal(chol,axis1=-2,axis2=-1)).sum(axis=-1) # (ng, s)
			#------------------------------------------------------

			#-------- Mahalanobis distances (n, ng, s) -------------
			diff = srcs[:,None,a:b,:] - locs[None,:,a:b,:]           # (n, ng, s, nd)
			z = np.linalg.solve(chol[None],diff[...,None])[...,0]    # (n, ng, s, nd)
			maha = np.sum(z**2,axis=-1)
			#------------------------------------------------------

			lk = -0.5*(maha + log_det[None] + log_2pi)                # (n, ng, s)
			if use_prior:
				w = amps[:,a:b]/np.sum(amps[:,a:b],axis=0,keepdims=True)
				with np.errstate(divide="ignore"):
					lk = lk + np.log(w)[None]
			log_lk[:,a:b,:] = np.moveaxis(lk,1,2)
		return log_lk

	def _classify(self,srcs,amps,locs,covs,names_groups,
		save_probabilities=False,
		use_prior=True,
		min_prob=None):
		"""Assigns each source to a mixture component and computes its membership probabilities.

		For every posterior draw the responsibility of each component,
		p(component | source) = w_k N(x | mu_k, Sigma_k) / sum_j w_j N(x | mu_j, Sigma_j),
		is computed from the latent source values; the membership probability is
		its mean over the draws. The label is the component of highest membership
		probability, and ``label_frac`` is the fraction of draws in which that
		component has the highest responsibility.

		Parameters
		----------
		srcs, amps, locs, covs : ndarray
		    Output of :meth:`_extract`.
		names_groups : list of str
		    Names of the components.
		save_probabilities : bool, default False
		    Also write the responsibilities of every draw to ``Sources_probabilities.csv``.
		use_prior : bool, default True
		    Include the component weights (standard mixture responsibilities). With
		    False the weights are replaced by equal ones.
		min_prob : float, optional
		    Sources whose highest membership probability is below this value get the
		    label "uncertain" (group -1). Default: no threshold.

		Notes
		-----
		With NUTS, chains may exchange the component labels (label switching);
		use a single chain if they do. With the variational samplers
		("advi", "fullrank_advi", "svgd") every chain continues the same
		approximation, so the labels do not switch between chains. With
		"pathfinder" each chain is an independent fit, so they may switch, as
		with NUTS.

		Sets ``self.df_groups`` with columns ``group``, ``label``, ``prob_<name>``
		(one per component) and ``label_frac`` (mixture models only), and keeps the
		responsibilities, shape (n_sources, n_draws, n_components), in
		``self._responsibilities`` for :meth:`_responsibility_statistics`.
		"""
		print("Classifying sources ...")

		names_groups = list(names_groups)
		if "GMM" in self.prior:
			#----------- Responsibilities (n, ns, ng) --------------------
			log_lk = self._mixture_log_likelihood(srcs,amps,locs,covs,use_prior=use_prior)
			log_norm = logsumexp(log_lk,axis=2,keepdims=True)
			resp = np.exp(log_lk - log_norm)
			#--------------------------------------------------------------

			#----------- Membership probabilities and labels ---------------
			prob = resp.mean(axis=1)                                   # (n, ng)
			idx = np.argmax(prob,axis=1)
			best_draw = np.argmax(resp,axis=2)                         # (n, ns)
			label_frac = np.mean(best_draw == idx[:,None],axis=1)
			grps = np.array([names_groups[i] for i in idx],dtype=object)
			idx = idx.astype(int)
			if min_prob is not None:
				uncertain = prob.max(axis=1) < min_prob
				idx[uncertain] = -1
				grps[uncertain] = "uncertain"
				print("{0} sources with membership probability below {1} labelled uncertain.".format(
					np.sum(uncertain),min_prob))
			#--------------------------------------------------------------

			data = {"group":idx,"label":grps}
			for k,name in enumerate(names_groups):
				data["prob_"+str(name)] = prob[:,k]
			data["label_frac"] = label_frac

			#------- Kept for the statistics of the probabilities ----------
			self._responsibilities = resp
			self._names_responsibilities = names_groups
			#--------------------------------------------------------------

			#------------- Per-draw responsibilities (optional) ------------
			if save_probabilities:
				n,ns,ng = resp.shape
				df_probs = pn.DataFrame(
					data=log_lk.reshape((-1,ng)),
					index=pn.MultiIndex.from_product([self.ID,np.arange(ns,dtype=int)],
							names=["source_id","sample"]),
					columns=names_groups)
				df_probs["logsumexp"] = log_norm.reshape(-1)
				for k,name in enumerate(names_groups):
					df_probs["prob_"+str(name)] = resp[:,:,k].reshape(-1)
				df_probs["group"] = best_draw.reshape(-1)
				df_probs["label"] = df_probs["group"].map({i:val for i,val in enumerate(names_groups)})
				df_probs.to_csv(self.dir_out +"/Sources_probabilities.csv")
			#--------------------------------------------------------------
		else:
			idx = np.zeros(len(self.ID),dtype=np.int32)
			data = {"group":idx,"label":[names_groups[i] for i in idx]}

		self.df_groups = pn.DataFrame(data=data,index=self.ID)
		self.df_groups.index.set_names(self.id_name,inplace=True)

	@staticmethod
	def _velocity_gradient(data,chains=None):
		"""Samples of the velocity gradient tensor T, in m s-1 pc-1.

		Parameters
		----------
		data : mapping
		    Data variables of the posterior or prior. T is taken from ``6D::T``. In
		    the constant model (only ``6D::kappa``) it is diagonal. In chains of
		    Kalkayotl <= 2.3 the off-diagonal elements are ``6D::omega``, of shape (2, 3).
		chains : list of int, optional
		    Chains to use. Default: all.

		Returns
		-------
		ndarray, shape (n_samples, 3, 3)
		"""
		def values(name):
			x = np.array(data[name].values)
			x = x if chains is None else x[chains]
			return 1000.*x.reshape((-1,)+x.shape[2:])

		if "6D::T" in data:
			return values("6D::T")

		kappa = values("6D::kappa")
		T = np.zeros((kappa.shape[0],3,3))
		for i in range(3):
			T[:,i,i] = kappa[:,i]

		if "6D::omega" in data:
			off = values("6D::omega")
			assert off.shape[1:] == (2,3), "Error: the chains have omega but not the tensor T"
			iu,il = np.triu_indices(3,1),np.tril_indices(3,-1)
			T[:,iu[0],iu[1]] = off[:,0]
			T[:,il[0],il[1]] = off[:,1]
		return T

	def _kinematic_indices(self,group="posterior",chains=None,n_samples=None):
		'''
		Compute the kinematic indicators of expansion and rotation
		'''
		#---- Get parameters -------
		srcs,_,locs,_ = self._extract(group=group,
										n_samples=n_samples,
										chains=chains)

		if "GMM" in self.prior:
			sys.exit("Kinematic indices are not available for mixture models!")

		#=============== Sources =====================================
		#-- Extract positions and velocities-----
		srcs_pos = srcs[:,:,:3]
		srcs_vel = srcs[:,:,3:]

		locs_pos = locs[:,:,:3]
		locs_vel = locs[:,:,3:]
		#---------------------------------------

		#-- Relative positions and velocities ----
		rs = np.subtract(srcs_pos,locs_pos)
		vs = np.subtract(srcs_vel,locs_vel)
		#-----------------------------------------

		#---- Normalized position ----------------------
		nrs = np.linalg.norm(rs,axis=2,keepdims=True)
		ers = rs/nrs
		#-----------------------------------------------

		#------- Products --------------------------------
		srcs_exp = np.empty((ers.shape[0],ers.shape[1]))
		srcs_rot = np.empty((ers.shape[0],ers.shape[1]))
		for i,(er, v) in enumerate(zip(ers,vs)):
			srcs_exp[i] = np.diag(np.inner(er,v))
			srcs_rot[i] = np.linalg.norm(np.cross(er,v),axis=1)
		#------------------------------------------------------

		mean_speed = np.mean(srcs_exp,axis=1)
		norm_radii = np.mean(nrs.squeeze(),axis=1)
		#===========================================================

		#============== Clusters ===================================
		if self.velocity_model in ["constant","linear"]:
			if group == "posterior":
				data = self.ds_posterior.data_vars
			elif group == "prior":
				data = self.ds_prior.data_vars
			else:
				sys.exit("Group not recognized")

			#----------- Tensor [m.s-1.pc-1] ----------------
			# 2 Jan 2027: read by _velocity_gradient (before, it was built here from kappa and omega)
			T = self._velocity_gradient(data,chains=chains)
			#------------------------------------------------

			#--------- Indicators ------------
			exp = np.trace(T,axis1=1,axis2=2)/3.
			if self.velocity_model == "linear":
				omega = np.column_stack([
						0.5*(T[:,2,1]-T[:,1,2]),
						0.5*(T[:,0,2]-T[:,2,0]),
						0.5*(T[:,1,0]-T[:,0,1])])
				rot = np.linalg.norm(omega,axis=1)
			else:
				rot = np.zeros_like(exp)
			#----------------------------------

		else:
			print(
		"WARNING: the expansion and rotation indicators are computed from the dot and cross-product \
		of the positions and velocities. Instead use the linear velocity model")
			exp = srcs_exp*1000.
			rot = srcs_rot*1000.
			T = None

		return norm_radii,mean_speed,exp,rot,T

	def plot_model(self,
		file_plots=None,
		figsize=None,
		n_samples=100,
		chains=None,
		fontsize_title=16,
		labels=["X [pc]","Y [pc]","Z [pc]",
				"U [km/s]","V [km/s]","W [km/s]"],
		posterior_kwargs={"label":"Model",
						"color":"orange",
						"linewidth":1,
						"alpha":0.1},

		prior_kwargs={"label":"Prior",
						"color":"green",
						"linewidth":0.5,
						"alpha":0.1},

		source_kwargs={"label":"Source",
						"marker":"o",
						"color":"black",
						"size":2,
						"error_color":"grey",
						"error_lw":0.5,
						"cmap_mix":"tab10_r",
						"cmap_pos":"coolwarm",
						"cmap_vel":"summer"},
		groups_kwargs={"color":{"A":"tab:blue",
								"B":"tab:orange",
								"C":"tab:green",
								"D":"tab:red",
								"E":"tab:purple",
								"F":'tab:brown',
								"G":'tab:pink',
								"H":'tab:gray',
								"I":'tab:olive',
								"J":'tab:cyan',
								"Field":"black"},
						"mapper":{"A":"A",
								"B":"B",
								"C":"C",
								"D":"D",
								"E":"E",
								"F":"F",
								"G":"G",
								"H":"H",
								"I":"I",
								"J":"J",
								"Field":"Field"}
						},
		ticks={"minor":16,"major":8},
		legend_bbox_to_anchor=(0.25, 0., 0.5, 0.5)
		):
		"""Plots the sources and the model to ``Model.pdf`` (3D and 6D only).

		The projections of the positions (and velocities) of the sources are shown
		together with ``n_samples`` draws of the posterior model and, if the prior
		samples exist, of the prior. In 6D models with a velocity field, the
		velocities relative to the centre are also shown.

		Parameters
		----------
		file_plots : str, optional
		    Output PDF file. Default: ``Model.pdf`` in ``dir_out``.
		figsize : tuple, optional
		    Figure size.
		n_samples : int, default 100
		    Number of posterior draws plotted. It must not exceed the number of draws
		    per chain.
		chains : list of int, optional
		    Chains to use. In mixture models, use a single chain (e.g. ``[0]``) to
		    avoid label exchange between chains.
		fontsize_title : int, default 16
		    Font size of the titles.
		labels : list of str
		    Axis labels of the coordinates.
		posterior_kwargs, prior_kwargs : dict
		    Matplotlib options of the posterior and prior draws.
		source_kwargs : dict
		    Options of the sources: marker, colour, size, error bars and colour maps.
		groups_kwargs : dict
		    Colours (``"color"``) and names (``"mapper"``) of the mixture components.
		ticks : dict
		    Number of minor and major ticks.
		legend_bbox_to_anchor : tuple
		    Position of the legend.
		"""
		if self.D == 1:
			print("Plot model valid only for 3D and 6D")
			return

		msg_n = "The required n_samples {0} is larger than those in the posterior.".format(n_samples)

		assert n_samples <= self.ds_posterior.sizes["draw"], msg_n

		def label_mapper(label):
			return groups_kwargs["mapper"].get(label,label)

		print("Plotting model ...")

		file_plots = self.dir_out+"/Model.pdf" if (file_plots is None) else file_plots

		#------------ Chain ----------------------
		if "GMM" in self.prior:
			print("WARNING: In mixture models there could be label exchange between chains.\n"\
				+"If that is the case, use specific chains with parameter, e.g. chains=[0].")
			names_groups = self.ds_posterior.coords["component"].values
			print("Computing statistics with chains =",chains)
		else:
			names_groups = ["A"]
		#-----------------------------------------

		pdf = PdfPages(filename=file_plots)

		#---------- Extract prior and posterior --------------------------------------------
		pos_srcs,pos_amps,pos_locs,pos_covs = self._extract(group="posterior",
													n_samples=n_samples,
													chains=chains)
		if self.ds_prior is not None:
			_,_,pri_locs,pri_covs = self._extract(group="prior",n_samples=n_samples)
		#-----------------------------------------------------------------------------------

		#---------- Classify sources -------------------
		# With all the posterior draws, as save_statistics, not only the plotted ones.
		# Previously:
		# if not hasattr(self,"df_groups"):
		# 	self._classify(pos_srcs,pos_amps,pos_locs,pos_covs,names_groups)
		if not hasattr(self,"df_groups"):
			cls_srcs,cls_amps,cls_locs,cls_covs = self._extract(group="posterior",chains=chains)
			self._classify(cls_srcs,cls_amps,cls_locs,cls_covs,names_groups)
			del cls_srcs,cls_amps,cls_locs,cls_covs
		#------------------------------------------------

		#-- Sources mean and standard deviation ---------
		srcs_loc = np.mean(pos_srcs,axis=1)
		srcs_std = np.std(pos_srcs,axis=1)
		#------------------------------------------------

		#======================== Colors ================================
		if "GMM" in self.prior or self.D == 3:
			#-------- Groups ---------------------------
			groups = self.df_groups["group"].to_numpy()
			#-------------------------------------------

			#------------ Colormaps ------------------------
			cmap_pos = matplotlib.colormaps.get_cmap(source_kwargs["cmap_mix"])
			cmap_vel = matplotlib.colormaps.get_cmap(source_kwargs["cmap_mix"])
			#------------------------------------------------

			#-------- Normalizations --------------------------------
			norm_pos = lambda x:x
			norm_vel = lambda x:x
			#--------------------------------------------------------

			#------- Colors of sources (uncertain ones in grey) --------
			srcs_clr_pos = cmap_pos(norm_pos(groups))
			srcs_clr_vel = cmap_vel(norm_vel(groups))
			srcs_clr_pos[groups < 0] = matplotlib.colors.to_rgba("grey")
			srcs_clr_vel[groups < 0] = matplotlib.colors.to_rgba("grey")
			#----------------------------------------------------------

		else:
			#--------- Kinematic indices ------------------------------
			nrs,nvr,exp,rot,tensor = self._kinematic_indices(
					group="posterior",chains=chains)
			print("Expansion: {0:2.2f} +/- {1:2.2f} m.s-1.pc-1".format(
											np.mean(exp),np.std(exp)))
			print("Rotation:  {0:2.2f} +/- {1:2.2f} m.s-1.pc-1".format(
											np.mean(rot),np.std(rot)))
			#----------------------------------------------------------

			#------------ Colormaps --------------------------
			cmap_pos = matplotlib.colormaps.get_cmap(source_kwargs["cmap_pos"])
			cmap_vel = matplotlib.colormaps.get_cmap(source_kwargs["cmap_vel"])
			#-------------------------------------------------

			#------------ Normalizations ------------------------
			if nvr.min() < 0 and nvr.max() > 0:
				vcenter = 0.0
			else:
				vcenter = nvr.min() + 0.5*np.abs(nvr.max()-nvr.min())

			norm_pos = TwoSlopeNorm(vcenter=vcenter,
								vmin=nvr.min(),vmax=nvr.max())
			norm_vel = Normalize(vmin=nrs.min(),vmax=nrs.max())
			#----------------------------------------------------

			#--------- Sources colors ------------
			srcs_clr_pos = cmap_pos(norm_pos(nvr))
			srcs_clr_vel = cmap_vel(norm_vel(nrs))
			#-------------------------------------
		#================================================================

		#=================== Positions ================================================
		fig, axs = plt.subplots(nrows=2,ncols=2,figsize=figsize)
		for ax,idx in zip([axs[0,0],axs[0,1],axs[1,0]],[[0,1],[2,1],[0,2]]):
			#--------- Sources --------------------------
			ax.errorbar(x=srcs_loc[:,idx[0]],
						y=srcs_loc[:,idx[1]],
						xerr=srcs_std[:,idx[0]],
						yerr=srcs_std[:,idx[1]],
						fmt='none',
						ecolor=source_kwargs["error_color"],
						elinewidth=source_kwargs["error_lw"],
						zorder=2)
			ax.scatter(x=srcs_loc[:,idx[0]],
						y=srcs_loc[:,idx[1]],
						c=srcs_clr_pos,
						marker=source_kwargs["marker"],
						s=source_kwargs["size"],
						zorder=2)

			#-------- Posterior ----------------------------------------------------------
			for mus,covs in zip(pos_locs,pos_covs):
				for mu,cov in zip(mus,covs):
						width, height, angle = get_principal(cov,idx)
						ell  = Ellipse(mu[idx],width=width,height=height,angle=angle,
										clip_box=ax.bbox,
										edgecolor=posterior_kwargs["color"],
										facecolor=None,
										fill=False,
										linewidth=posterior_kwargs["linewidth"],
										alpha=posterior_kwargs["alpha"],
										zorder=1)
						ax.add_artist(ell)
			#-----------------------------------------------------------------------------

			#-------- Prior ----------------------------------------------------------
			if self.ds_prior is not None:
				for mus,covs in zip(pri_locs,pri_covs):
					for mu,cov in zip(mus,covs):
							width, height, angle = get_principal(cov,idx)
							ell  = Ellipse(mu[idx],width=width,height=height,angle=angle,
											clip_box=ax.bbox,
											edgecolor=prior_kwargs["color"],
											facecolor=None,
											fill=False,
											linewidth=prior_kwargs["linewidth"],
											alpha=prior_kwargs["alpha"],
											zorder=0)
							ax.add_artist(ell)
			#-----------------------------------------------------------------------------

			#------------- Titles -------------
			ax.set_xlabel(labels[idx[0]])
			ax.set_ylabel(labels[idx[1]])
			#-----------------------------------

			#----------------- Ticks ----------------------------------------
			ax.xaxis.set_major_locator(ticker.MaxNLocator(ticks["major"]))
			# ax.xaxis.set_minor_locator(ticker.MaxNLocator(ticks["minor"]))
			ax.yaxis.set_major_locator(ticker.MaxNLocator(ticks["major"]))
			# ax.yaxis.set_minor_locator(ticker.MaxNLocator(ticks["minor"]))
			#----------------------------------------------------------------

		axs[0,0].axes.xaxis.set_visible(False)
		axs[0,1].axes.yaxis.set_visible(False)

		#------------- Legend lines  ---------------------------------------
		prior_line = mlines.Line2D([], [], color=prior_kwargs["color"], 
								marker=None, label=prior_kwargs["label"])
		group_line = mlines.Line2D([], [], color=posterior_kwargs["color"], 
								marker=None, label=posterior_kwargs["label"])
		#-------------------------------------------------------------------

		#----------- Legend symbols ----------------------------------
		if "GMM" in self.prior:
			source_mrkr =  [mlines.Line2D([], [], 
								marker=source_kwargs["marker"], color="w", 
								markerfacecolor=(cmap_pos(norm_pos(row["group"])) if row["group"] >= 0 else "grey"), 
								markersize=5,
								label=label_mapper(row["label"])) 
								for i,row in self.df_groups[["group","label"]].drop_duplicates().iterrows()] 
		else:
			source_mrkr =  [mlines.Line2D([], [], marker=source_kwargs["marker"], color="w", 
						  markerfacecolor=source_kwargs["color"], 
						  markersize=5,
						  label=source_kwargs["label"])]
		#---------------------------------------------------------------

		if self.ds_prior is not None:
			handles = sum([[prior_line],[group_line],source_mrkr],[])
		else:
			handles = sum([[group_line],source_mrkr],[])
		axs[1,1].legend(handles=handles,loc='center',
							bbox_to_anchor=legend_bbox_to_anchor)
		axs[1,1].axis("off")
		#-------------------------------------------------------------------------------

		#--------- Colour bar---------------------------------------------------------------------
		if "GMM" not in self.prior and self.D == 6:
			fig.colorbar(cm.ScalarMappable(norm=norm_pos, cmap=cmap_pos),
								ax=axs[1,1],fraction=0.3,
								anchor=(0.0,0.0),
								shrink=0.75,extend="both",label='$||V_r||$ [km/s]')
		#-----------------------------------------------------------------------------------------

		plt.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=0.0, hspace=0.0)
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#==============================================================================================

		#========================= Velocities =========================================================
		if self.D == 6:
			fig, axs = plt.subplots(nrows=2,ncols=2,figsize=figsize)
			for ax,idx in zip([axs[0,0],axs[0,1],axs[1,0]],[[3,4],[5,4],[3,5]]):
				#--------- Sources --------------------------
				ax.errorbar(x=srcs_loc[:,idx[0]],
							y=srcs_loc[:,idx[1]],
							xerr=srcs_std[:,idx[0]],
							yerr=srcs_std[:,idx[1]],
							fmt='none',
							ecolor=source_kwargs["error_color"],
							elinewidth=source_kwargs["error_lw"],
							zorder=2)
				clr_vel = ax.scatter(x=srcs_loc[:,idx[0]],
							y=srcs_loc[:,idx[1]],
							c=srcs_clr_vel,
							marker=source_kwargs["marker"],
							s=source_kwargs["size"],
							zorder=2)

				#-------- Posterior ----------------------------------------------------------
				for mus,covs in zip(pos_locs,pos_covs):
					for mu,cov in zip(mus,covs):
							width, height, angle = get_principal(cov,idx)
							ell  = Ellipse(mu[idx],width=width,height=height,angle=angle,
											clip_box=ax.bbox,
											edgecolor=posterior_kwargs["color"],
											facecolor=None,
											fill=False,
											linewidth=posterior_kwargs["linewidth"],
											alpha=posterior_kwargs["alpha"],
											zorder=1)
							ax.add_artist(ell)
				#-----------------------------------------------------------------------------

				#-------- Prior ----------------------------------------------------------
				if self.ds_prior is not None:
					for mus,covs in zip(pri_locs,pri_covs):
						for mu,cov in zip(mus,covs):
								width, height, angle = get_principal(cov,idx)
								ell  = Ellipse(mu[idx],width=width,height=height,angle=angle,
												clip_box=ax.bbox,
												edgecolor=prior_kwargs["color"],
												facecolor=None,
												fill=False,
												linewidth=prior_kwargs["linewidth"],
												alpha=prior_kwargs["alpha"],
												zorder=0)
								ax.add_artist(ell)
				#-----------------------------------------------------------------------------

				#--------- Titles ------------
				ax.set_xlabel(labels[idx[0]])
				ax.set_ylabel(labels[idx[1]])
				#----------------------------

				#----------------- Ticks ----------------------------------------
				ax.xaxis.set_major_locator(ticker.MaxNLocator(ticks["major"]))
				# ax.xaxis.set_minor_locator(ticker.MaxNLocator(ticks["minor"]))
				ax.yaxis.set_major_locator(ticker.MaxNLocator(ticks["major"]))
				# ax.yaxis.set_minor_locator(ticker.MaxNLocator(ticks["minor"]))
				#----------------------------------------------------------------

			axs[0,0].axes.xaxis.set_visible(False)
			axs[0,1].axes.yaxis.set_visible(False)

			#------------- Legend lines --------------------------------------
			prior_line = mlines.Line2D([], [], color=prior_kwargs["color"], 
									marker=None, label=prior_kwargs["label"])
			group_line = mlines.Line2D([], [], color=posterior_kwargs["color"], 
									marker=None, label=posterior_kwargs["label"])
			#-----------------------------------------------------------------

			#----------- Legend symbols ----------------------------------
			if "GMM" in self.prior:
				source_mrkr =  [mlines.Line2D([], [], 
								marker=source_kwargs["marker"],
								color="w", 
								markerfacecolor=(cmap_vel(norm_vel(row["group"])) if row["group"] >= 0 else "grey"), 
								markersize=5,
								label=label_mapper(row["label"])) 
								for i,row in self.df_groups[["group","label"]].drop_duplicates().iterrows()]
			else:
				source_mrkr = [mlines.Line2D([], [], marker=source_kwargs["marker"], 
								color="w", 
								markerfacecolor=source_kwargs["color"], 
								markersize=5,
								label=source_kwargs["label"])]
			#---------------------------------------------------------------

			#----------- Handles -------------------------------------------
			if self.ds_prior is not None:
				handles = sum([[prior_line],[group_line],source_mrkr],[])
			else:
				handles = sum([[group_line],source_mrkr],[])
			axs[1,1].legend(handles=handles,loc='center',
							bbox_to_anchor=legend_bbox_to_anchor)
			axs[1,1].axis("off")
			#--------------------------------------------------------------

			#--------- Colour bar-------------------------------------------
			if "GMM" not in self.prior:
				fig.colorbar(cm.ScalarMappable(norm=norm_vel, cmap=cmap_vel),
						ax=axs[1,1],fraction=0.3,
						anchor=(0.0,0.0),
						shrink=0.75,extend="max",label='$||r||$ [pc]')
			#--------------------------------------------------------------

			plt.subplots_adjust(left=None, bottom=None, right=None, top=None, 
									wspace=0.0, hspace=0.0)
			pdf.savefig(bbox_inches='tight')
			plt.close()
		#=============================================================================================

		pdf.close()

	@staticmethod
	def linear_velocity_field(T):
		r"""Decomposes samples of the velocity gradient tensor into expansion, rotation and shear.

		With :math:`\mathbf{v} = \mathbf{v}_0 + T\,\mathbf{r}` and
		:math:`T_{ij} = \partial v_i/\partial r_j`:

		- expansion/contraction: :math:`\boldsymbol{\kappa} = (T_{xx}, T_{yy}, T_{zz})`;
		- rotation, half the curl of the field:
		  :math:`\omega_x = \tfrac{1}{2}(T_{zy} - T_{yz})`,
		  :math:`\omega_y = \tfrac{1}{2}(T_{xz} - T_{zx})`,
		  :math:`\omega_z = \tfrac{1}{2}(T_{yx} - T_{xy})`;
		- shear, the symmetric off-diagonal terms:
		  :math:`\gamma_x = \tfrac{1}{2}(T_{zy} + T_{yz})`,
		  :math:`\gamma_y = \tfrac{1}{2}(T_{xz} + T_{zx})`,
		  :math:`\gamma_z = \tfrac{1}{2}(T_{yx} + T_{xy})`.

		Parameters
		----------
		T : array_like, shape (n_samples, 3, 3)
		    Samples of the tensor, in m s-1 pc-1.

		Returns
		-------
		dict of ndarray
		    One array of length ``n_samples`` per quantity: the x, y and z components
		    of kappa, omega and gamma, the mean expansion rate (trace of T divided by
		    3), and the norms of omega and gamma. The keys carry the units, e.g.
		    ``"omega_x [m.s-1.pc-1]"``.
		"""
		T = np.asarray(T)
		assert T.ndim == 3 and T.shape[1:] == (3,3), "Error: T must have shape (n_samples,3,3)"

		kappa = np.column_stack([T[:,0,0],T[:,1,1],T[:,2,2]])
		omega = np.column_stack([
				0.5*(T[:,2,1]-T[:,1,2]),
				0.5*(T[:,0,2]-T[:,2,0]),
				0.5*(T[:,1,0]-T[:,0,1])])
		gamma = np.column_stack([
				0.5*(T[:,2,1]+T[:,1,2]),
				0.5*(T[:,0,2]+T[:,2,0]),
				0.5*(T[:,1,0]+T[:,0,1])])

		unit = " [m.s-1.pc-1]"
		scalars = {
			"kappa": ("kappa",kappa.mean(axis=1)),
			"omega": ("|omega|",np.linalg.norm(omega,axis=1)),
			"gamma": ("|gamma|",np.linalg.norm(gamma,axis=1))}
		field = {}
		for name,vec in zip(["kappa","omega","gamma"],[kappa,omega,gamma]):
			for i,c in enumerate(["x","y","z"]):
				field["{0}_{1}{2}".format(name,c,unit)] = vec[:,i]
			label,value = scalars[name]
			field[label+unit] = value

		return field

	#------------- Column order of the ArviZ 0.x summaries (kept for OBs/OCs scripts) ---
	SUMMARY_COLUMNS = ["mean","median","sd","mad","hdi_lo","hdi_hi",
						"mcse_mean","mcse_median","mcse_sd","ess_bulk","ess_tail","r_hat"]

	@staticmethod
	def _summary(data,var_names=None,coords=None,stat_focus="mean",hdi_prob=0.95,
		extend=True,kind=None,round_to=None,mode_prob=0.05,hdi_prob_inner=0.68):
		"""Summary statistics in the column layout of ArviZ 0.x.

		Wraps :func:`arviz.summary` (ArviZ >= 1.3) and returns the columns ``mean, sd,
		hdi_<lo>%, hdi_<hi>%, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat``, which
		the statistics files have always had, without rounding unless ``round_to``
		is given.

		Parameters
		----------
		data : xarray.Dataset or dict of array_like
		    Samples, as a Dataset or as a dictionary of 1D arrays.
		var_names : list of str, optional
		    Variables to summarise.
		coords : dict, optional
		    Coordinates to select.
		stat_focus : {"mean", "median"}, default "mean"
		    Central statistic.
		hdi_prob : float, default 0.95
		    Probability of the highest density interval.
		extend : bool, default True
		    Include the diagnostics (MCSE, ESS, R-hat), unless ``kind="stats"``.
		kind : str, optional
		    Kind of ArviZ summary.
		round_to : int, optional
		    Number of decimals.
		mode_prob : float or None, default 0.05
		    (19 Dec 2026) Adds the column ``mode``: the midpoint of the highest density
		    interval of probability ``mode_prob``. It needs no smoothing or transformation,
		    so it applies to every parameter (signed, positive or bounded). With 12000
		    draws its scatter is about 0.15 sd for Gaussian posteriors and it is unbiased
		    for skewed ones, where the mean and median are not. None: no column.
		hdi_prob_inner : float or None, default 0.68
		    (19 Dec 2026) Adds the columns ``hdi_<lo>%`` and ``hdi_<hi>%`` of a second, inner
		    HDI (default 68%: ``hdi_16%`` and ``hdi_84%``). None: no columns.
		    The new columns follow the existing ones, so readers by column name are unaffected.

		Returns
		-------
		pandas.DataFrame
		"""
		if isinstance(data,dict):
			data = xarray.Dataset({k:(("chain","draw"),np.asarray(v).reshape(1,-1))
								for k,v in data.items()})
		if coords is not None:
			data = data.sel(coords)

		kind = ("all" if extend else "stats") if kind is None else kind
		if stat_focus == "median":
			kind = kind + "_median"

		df = az.summary(data,var_names=var_names,kind=kind,
				ci_prob=hdi_prob,ci_kind="hdi",round_to="none")

		#------- HDI: ArviZ "median" kinds return ETI, so compute the HDI ----------
		lo = "hdi_{0:g}%".format(100*(1-hdi_prob)/2)
		hi = "hdi_{0:g}%".format(100*(1+hdi_prob)/2)
		ci_cols = [c for c in df.columns if c.endswith("_lb") or c.endswith("_ub")]
		if any(c.startswith("eti") for c in ci_cols):
			hdi = az.summary(data,var_names=var_names,kind="stats",
				ci_prob=hdi_prob,ci_kind="hdi",round_to="none")
			hdi = hdi[[c for c in hdi.columns if c.startswith("hdi")]]
			df = df.drop(columns=ci_cols).join(hdi)
			ci_cols = list(hdi.columns)
		df = df.rename(columns={c:(lo if c.endswith("_lb") else hi) for c in ci_cols})
		#----------------------------------------------------------------------------

		order = [c.replace("hdi_lo",lo).replace("hdi_hi",hi) for c in Inference.SUMMARY_COLUMNS]
		df = df[[c for c in order if c in df.columns] + [c for c in df.columns if c not in order]]

		#------- 19 Dec 2026: mode (midpoint of a narrow HDI) and an inner HDI -------
		for prob,kind_extra in [(mode_prob,"mode"),(hdi_prob_inner,"inner")]:
			if prob is None:
				continue
			tmp = az.summary(data,var_names=var_names,kind="stats",
					ci_prob=prob,ci_kind="hdi",round_to="none")
			lb = [c for c in tmp.columns if c.endswith("_lb")][0]
			ub = [c for c in tmp.columns if c.endswith("_ub")][0]
			if kind_extra == "mode":
				df["mode"] = (0.5*(tmp[lb] + tmp[ub])).reindex(df.index)
			else:
				df["hdi_{0:g}%".format(100*(1-prob)/2)] = tmp[lb].reindex(df.index)
				df["hdi_{0:g}%".format(100*(1+prob)/2)] = tmp[ub].reindex(df.index)
		#---------------------------------------------------------------------------------

		if round_to is not None:
			df = df.round(round_to)
		return df

	def _get_map(self,var_names):
		#------------------------------------
		labeller = az.labels.BaseLabeller()
		metric_names = ["MAP"]
		#------------------------------------

		idx_map = np.unravel_index(np.argmax(
			self.trace["sample_stats"]["lp"].values),
			shape=self.trace["sample_stats"]["lp"].values.shape)
		
		data = az.extract(self.ds_posterior,var_names=var_names)
		data_map = self.ds_posterior[var_names].isel(chain=idx_map[0],draw=idx_map[1])
		
		joined = data_map.assign_coords(metric=metric_names).reset_coords(drop=True)
		n_metrics = len(metric_names)
		n_vars = np.sum([joined[var].size // n_metrics for var in joined.data_vars])

		summary_df = pn.DataFrame(
			(np.full((cast(int, n_vars), n_metrics), np.nan)), columns=metric_names
		)
		indices = []
		for i, (var_name, sel, isel, values) in enumerate(
			az.xarray_var_iter(joined, skip_dims={"metric"})
		):
			summary_df.iloc[i] = values
			indices.append(labeller.make_label_flat(var_name, sel, isel))
		summary_df.index = indices

		return summary_df

	def _responsibility_statistics(self,n_chains,stat_focus="mean",hdi_prob=0.95):
		"""Statistics of the membership probabilities, in the layout of the source statistics.

		The responsibilities of the last :meth:`_classify` are summarised with
		:meth:`_summary`, as the source coordinates, so that each column
		``prob_<component>`` has the rows ``mean`` (the membership probability),
		``sd``, the HDIs, ``mcse``, ``ess``, ``r_hat`` and ``mode``.

		Parameters
		----------
		n_chains : int
		    Number of chains in the merged draws (1 if they were thinned).
		stat_focus : {"mean", "median"}, default "mean"
		    Central statistic.
		hdi_prob : float, default 0.95
		    Probability of the highest density interval.

		Returns
		-------
		pandas.DataFrame
		    Indexed by (source identifier, statistic).
		"""
		resp = self._responsibilities
		n,ns,ng = resp.shape
		if ns % n_chains != 0:
			n_chains = 1
		names = [str(name) for name in self._names_responsibilities]
		arr = resp.reshape((n,n_chains,ns//n_chains,ng)).transpose(1,2,0,3)
		ds = xarray.Dataset({"prob":(("chain","draw","source_id","component"),arr)},
				coords={"chain":np.arange(n_chains),"draw":np.arange(ns//n_chains),
						"source_id":np.asarray(self.ID),"component":names})
		tmps = []
		for name in names:
			with warnings.catch_warnings():
				# Responsibilities identical in all draws (0 or 1) have no ESS or R-hat
				warnings.simplefilter("ignore",category=RuntimeWarning)
				df_tmp = self._summary(ds,var_names=["prob"],
							coords={"component":name},
							stat_focus=stat_focus,
							hdi_prob=hdi_prob,
							extend=True)
			df_tmp.set_index(ds.coords["source_id"].values,inplace=True)
			df_tmp.columns = pn.MultiIndex.from_product([["prob_"+name],df_tmp.columns])
			df_tmp = df_tmp.stack(future_stack=True).dropna()
			tmps.append(df_tmp)
		df = pn.concat(tmps,axis=1,ignore_index=False)
		df.index.set_names([self.id_name,"statistic"],inplace=True)
		return df

	def save_statistics(self,hdi_prob=0.95,
		chains=None,
		n_samples=None,
		stat_focus="mean",
		save_probabilities=False,
		use_prior=True,
		min_prob=None):
		"""Computes the posterior statistics and saves them to CSV files.

		Writes ``Sources_statistics.csv`` (sources), ``Cluster_statistics.csv``
		(population parameters) and, for 6D models with a velocity field,
		``Lindegren_velocity_statistics.csv`` and
		``Linear_velocity_field_statistics.csv`` (see :meth:`linear_velocity_field`).
		Each source is also assigned to a group (component) of the model.

		Parameters
		----------
		hdi_prob : float, default 0.95
		    Probability of the highest density intervals.
		chains : list of int, optional
		    Chains to use. Default: all. In mixture models, use a single chain (e.g.
		    ``[0]``) to avoid label exchange between chains.
		n_samples : int, optional
		    Number of posterior draws used to classify the sources, evenly spread over
		    all the chains. Default: all.
		stat_focus : {"mean", "median"}, default "mean"
		    Central statistic of the summaries.
		save_probabilities : bool, default False
		    In mixture models, also save the responsibilities of every draw to
		    ``Sources_probabilities.csv``.
		use_prior : bool, default True
		    In mixture models, include the component weights in the membership
		    probabilities (see :meth:`_classify`).
		min_prob : float, optional
		    In mixture models, sources whose highest membership probability is below
		    this value are labelled "uncertain". Default: no threshold.

		Notes
		-----
		In mixture models ``Sources_statistics.csv`` has, besides ``group`` and
		``label`` (the component of highest membership probability), one column
		``prob_<component>`` per component with the statistics of the responsibility
		over the draws, in the same rows as the coordinates (the ``mean`` row is the
		membership probability), and ``label_frac``, the fraction of draws in which
		the labelled component has the highest responsibility. ``group``, ``label``
		and ``label_frac`` are one value per source, repeated in every row.
		"""
		print("Computing statistics ...")
		
		#--------- Coordinates ------------------------------------------
		names_groups = ["A"]
		# In GMM use only one chain
		if "GMM" in self.prior:
			print("WARNING: In mixture models there could be label exchange between chains.\n"\
				+"If that is the case, use specific chains with parameter, e.g. chains=[0].")
			names_groups = self.ds_posterior.coords["component"].values
			print("Computing statistics with chains =",chains)
		#----------------------------------------------------------------
		
		#------------ Extract data ----------------------------------------
		if chains is None:
			data = self.ds_posterior
		else:
			data = self.ds_posterior.sel(chain=chains)
		#-------------------------------------------------------------------
		

		#-------------- Source statistics ----------------------------
		source_csv = self.dir_out +"/Sources_statistics.csv"

		tmps = []
		for coord in data.coords["coordinate"]:
			df_tmp  = self._summary(data,var_names=self.source_variables,
							coords={"coordinate":coord},
							stat_focus = stat_focus,
							hdi_prob=hdi_prob,
							extend=True)
			df_tmp.set_index(data.coords["source_id"].values,inplace=True)
			df_tmp.columns = pn.MultiIndex.from_product(
				[[coord.values.tolist()], df_tmp.columns])
			df_tmp = df_tmp.stack(future_stack=True).dropna()
			tmps.append(df_tmp)


		df_tmp = self._summary(data,var_names=self.distance_var,
						stat_focus = stat_focus,
						hdi_prob=hdi_prob,
						extend=True)
		df_tmp.set_index(data.coords["source_id"].values,inplace=True)
		df_tmp.columns = pn.MultiIndex.from_product(
			[["distance"], df_tmp.columns])
		df_tmp = df_tmp.stack(future_stack=True).dropna()
		tmps.append(df_tmp)

		df_source = pn.concat(tmps,axis=1,ignore_index=False)
		df_source.index.set_names([self.id_name,"statistic"],inplace=True)
		
		#---------------------------------------------------------------

		if self.D in [1,3,6] :
			# This is done again with more samples than those from the plot_model
			#------- Extract GMM parameters ----------------------------------
			pos_srcs,pos_amps,pos_locs,pos_covs = self._extract(group="posterior",
										n_samples=n_samples,
										chains=chains)
			#-----------------------------------------------------------------

			#---------- Classify sources ------------------------------------
			self._classify(pos_srcs,pos_amps,pos_locs,pos_covs,names_groups,
				save_probabilities=save_probabilities,
				use_prior=use_prior,
				min_prob=min_prob)
			#----------------------------------------------------------------

			#---------- Add group -----------------------------------
			# Previously the whole df_groups, repeated in every statistic row:
			# df_source = df_source.join(self.df_groups)
			if "GMM" in self.prior:
				#--- Membership probabilities with the full statistics -----
				if n_samples is None:
					n_chains = len(chains) if chains is not None else self.ds_posterior.sizes["chain"]
				else:
					n_chains = 1
				df_prob = self._responsibility_statistics(n_chains,
							stat_focus=stat_focus,hdi_prob=hdi_prob)
				df_source = df_source.join(df_prob)
				#----------------------------------------------------------
				df_source = df_source.join(self.df_groups[["group","label","label_frac"]])
			else:
				df_source = df_source.join(self.df_groups)
			#----------------------------------------------

		#---------- Save source data frame ----------------------
		df_source.to_csv(path_or_buf=source_csv)

		#-------------- Global statistics ----------------------------------
		if len(self.cluster_variables) > 0:
			grp_csv = self.dir_out +"/Cluster_statistics.csv"
			df_grp = self._summary(data,var_names=self.cluster_sts_var,
							stat_focus=stat_focus,
							hdi_prob=hdi_prob,
							round_to=5,
							extend=True)
			df_grp.to_csv(path_or_buf=grp_csv,index_label="Parameter")
		#-------------------------------------------------------------------

		#--------------- Velocity field ----------------------------------
		if "6D::kappa" in self.cluster_variables:
			
			_,_,exp,rot,T = self._kinematic_indices(
					group="posterior",chains=chains)

			# df_field = self._summary(data={
			# 	"Exp [m.s-1.pc-1]":exp,
			# 	"Rot [m.s-1.pc-1]":rot,
			# 	"Txx [m.s-1.pc-1]":T[:,0,0],
			# 	"Txy [m.s-1.pc-1]":T[:,0,1],
			# 	"Txz [m.s-1.pc-1]":T[:,0,2],
			# 	"Tyx [m.s-1.pc-1]":T[:,1,0],
			# 	"Tyy [m.s-1.pc-1]":T[:,1,1],
			# 	"Tyz [m.s-1.pc-1]":T[:,1,2],
			# 	"Tzx [m.s-1.pc-1]":T[:,2,0],
			# 	"Tzy [m.s-1.pc-1]":T[:,2,1],
			# 	"Tzz [m.s-1.pc-1]":T[:,2,2]
			# 	},
			# 				stat_focus=stat_focus,
			# 				hdi_prob=hdi_prob,
			# 				kind="stats",
			# 				extend=True)
			# field_csv = self.dir_out +"/Linear_velocity_statistics.csv"
			# df_field.to_csv(path_or_buf=field_csv,index_label="Parameter")

			#----------- Notation as in Lindegren et al. 2000 --------------
			
			df_Lenn = self._summary(data={
				"kappa [m.s-1.pc-1]": exp,
				"kappa_x [m.s-1.pc-1]": T[:,0,0],
				"kappa_y [m.s-1.pc-1]": T[:,1,1],
				"kappa_z [m.s-1.pc-1]": T[:,2,2],
				"omega [m.s-1.pc-1]": rot,
				"omega_x [m.s-1.pc-1]": 0.5*(T[:,2,1]-T[:,1,2]),
				"omega_y [m.s-1.pc-1]": 0.5*(T[:,0,2]-T[:,2,0]),
				"omega_z [m.s-1.pc-1]": 0.5*(T[:,1,0]-T[:,0,1]),
				"w_1 [m.s-1.pc-1]": 0.5*(T[:,2,1]+T[:,1,2]),
				"w_2 [m.s-1.pc-1]": 0.5*(T[:,0,2]+T[:,2,0]),
				"w_3 [m.s-1.pc-1]": 0.5*(T[:,1,0]+T[:,0,1]),
				"w_4 [m.s-1.pc-1]": T[:,0,0],
				"w_5 [m.s-1.pc-1]": T[:,1,1]
				},
				stat_focus=stat_focus,
				hdi_prob=hdi_prob,
				kind="stats",
				extend=True)

			lenn_csv = self.dir_out +"/Lindegren_velocity_statistics.csv"
			df_Lenn.to_csv(path_or_buf=lenn_csv,index_label="Parameter")

			#----------- Linear velocity field vectors ---------------------
			field = self.linear_velocity_field(T)
			df_field = self._summary(data=field,
				stat_focus=stat_focus,
				hdi_prob=hdi_prob,
				kind="stats",
				extend=True)
			field_csv = self.dir_out +"/Linear_velocity_field_statistics.csv"
			df_field.to_csv(path_or_buf=field_csv,index_label="Parameter")
			#---------------------------------------------------------------

		#-------------------------------------------------------------------

	def save_samples(self,merge=True):
		"""Saves the posterior samples to ``Samples.h5``.

		The HDF5 file has two groups: ``Cluster``, with one data set per population
		parameter, and ``Sources``, with one data set per source identifier.

		Parameters
		----------
		merge : bool, default True
		    Merge the chains into a single dimension of samples.
		"""
		print("Saving samples ...")

		#------- Get IDs -----------------------
		IDs = pn.read_csv(self.file_ids)[self.id_name].values.astype('str')
		#---------------------------------------

		#------ Open h5 file -------------------
		file_h5 = self.dir_out + "/Samples.h5"

		sources_trace = self.ds_posterior[self.source_variables].to_dataarray()

		with h5py.File(file_h5,'w') as hf:
			grp_glb = hf.create_group("Cluster")
			grp_src = hf.create_group("Sources")

			#------ Loop over global parameters ---
			for name in self.cluster_variables:
				data = np.array(self.ds_posterior[name])
				if merge:
					data = data.reshape((data.shape[0]*data.shape[1],-1))
				grp_glb.create_dataset(name, data=data)

			#------ Loop over source parameters ---
			for i,name in enumerate(IDs):
				data = sources_trace.sel(source_id=name).to_numpy()
				if merge:
					data = data.reshape((-1,self.D))
				grp_src.create_dataset(name, data=data)

	def save_posterior_predictive(self,
		file_chains=None):
		"""Saves the posterior predictive samples of the observables.

		Writes ``posterior_predictive.h5`` with the samples and
		``posterior_predictive.csv`` with their mean and standard deviation (columns
		with the suffix ``_error``) per source.

		Parameters
		----------
		file_chains : str, optional
		    File with the chains. Default: ``Chains.nc`` in ``dir_out``.
		"""
		var_name = str(self.D)+"D::true"

		file_chains = self.file_chains if (file_chains is None) else file_chains
		file_base = self.dir_out+"/posterior_predictive"

		#--------------- Extract observables -----------------------------------------------
		dfg = self.trace.posterior[var_name].to_dataframe().groupby("observable")
		dfs = []
		for obs,df in dfg.__iter__():
			df.reset_index("observable",drop=True,inplace=True)
			df.rename(columns={var_name:obs},inplace=True)
			dfs.append(df)
		df = pn.concat(dfs,axis=1,ignore_index=False)
		#-----------------------------------------------------------------------------------

		#--------- Save H5 samples ---------------------------
		df.to_hdf(file_base + ".h5",key="posterior_predictive")
		#-----------------------------------------------------

		#---------- Groupby source id ------------------------
		dfg = df.groupby("source_id")

		dfs = []
		for name, df in dfg.__iter__():
			tmp = pn.merge(
						left=df.mean(axis=0).to_frame().T,
						right=df.std(axis=0).to_frame().T,
						left_index=True,right_index=True,
						suffixes=("","_error")).set_index(
						np.array(name).reshape(1)).rename_axis(
						index="source_id")
			dfs.append(tmp)
		df = pn.concat(dfs,axis=0,ignore_index=False)
		#-------------------------------------------------------
		
		#------------ Save to CSV ---------------
		df.to_csv(file_base + ".csv",index=True)
		#-----------------------------------------
		

	def evidence(self,N_samples=None,M_samples=1000,dlogz=1.0,nlive=None,
		quantiles=[0.05,0.95],
		print_progress=False,
		plot=False):

		"""Estimates the Bayesian evidence of the prior with nested sampling (1D only).

		Writes ``Evidence.csv`` (and ``Evidence.pdf`` with ``plot=True``).

		Parameters
		----------
		N_samples : int, optional
		    Number of sources used. Default: all.
		M_samples : int, default 1000
		    Number of samples of the likelihood integral of each source.
		dlogz : float, default 1.0
		    Stopping criterion of the nested sampling.
		nlive : int, optional
		    Number of live points.
		quantiles : list of float, default [0.05, 0.95]
		    Quantiles of the summary of the parameters.
		print_progress : bool, default False
		    Print the progress of the sampler.
		plot : bool, default False
		    Plot the results.

		Warnings
		--------
		This method belongs to the 1D version and is not maintained: its import of
		the ``Evidence1D`` class is disabled in the current version.
		"""
		assert self.D == 1, "Evidence is only implemented for dimension 1."

		#------ Add media to quantiles ---------------
		quantiles = [quantiles[0],0.5,quantiles[1]]
		print(50*"=")
		print("Estimating evidence of prior: ",self.prior)

		#------- Initialize evidence module ----------------
		dyn = Evidence1D(self.mu_data,self.sg_data,
				prior=self.prior,
				parameters=self.parameters,
				hyper=None,
				N_samples=N_samples,
				M_samples=M_samples,
				transformation=self.transformation,
				quantiles=quantiles)
		#  Compute evidence 
		results = dyn.run(dlogz=dlogz,nlive=nlive,print_progress=print_progress)

		logZ    = results["logz"][-1]
		logZerr = results["logzerr"][-1]

		print("Log Z: {0:.3f} +/- {1:.3f}".format(logZ,logZerr))
		print(50*"=")

		evidence   = pn.DataFrame(data={"lower":logZ-logZerr,"median":logZ,"upper":logZ+logZerr}, index=["logZ"])
		parameters = dyn.parameters_statistics(results)
		summary    = parameters.append(evidence)

		file = self.dir_out +"/Evidence.csv"

		summary.to_csv(file,index_label="Parameter")

		if plot:
			dyn.plots(results,file=file.replace(".csv",".pdf"))
		
		return

#=========== Previous _classify (replaced on 22 Dec 2026 by a vectorised version) ===========
# 	def _classify(self,srcs,amps,locs,covs,names_groups,
# 		save_probabilities=False,
# 		use_prior=False):
# 		'''
# 		Obtain the class of each source at each chain step
# 		'''
# 		print("Classifying sources ...")
#
# 		if "GMM" in self.prior:
# 			#------- Swap axes -----------------
# 			pos_amps = np.swapaxes(amps,0,1)
# 			pos_locs = np.swapaxes(locs,0,1)
# 			pos_covs = np.swapaxes(covs,0,1)
# 			#-----------------------------------
#
# 			pos_amps = pos_amps if use_prior else np.ones_like(pos_amps)
#
# 			#------ Loop over sources ----------------------------------
# 			log_lk = np.zeros((srcs.shape[0],pos_amps.shape[0],pos_amps.shape[1]))
# 			if self.D == 1:
# 				for i,src in enumerate(srcs):
# 					for j,(dt,amps,locs,covs) in enumerate(zip(src,pos_amps,pos_locs,pos_covs)):
# 						for k,(amp,loc,scl) in enumerate(zip(amps,locs,np.sqrt(covs))):
# 							log_lk[i,j,k] = st.norm.logpdf(dt,loc=loc,scale=scl) + np.log(amp)
# 			else:
# 				for i,src in enumerate(srcs):
# 					for j,(dt,amps,locs,covs) in enumerate(zip(src,pos_amps,pos_locs,pos_covs)):
# 						for k,(amp,loc,cov) in enumerate(zip(amps,locs,covs)):
# 							log_lk[i,j,k] = st.multivariate_normal(mean=loc,cov=cov,
# 												allow_singular=True).logpdf(dt) + np.log(amp)
#
# 			#------------- Compute membership probabilities and save them ---------------------------------------
# 			if save_probabilities:
# 				df_probs = pn.DataFrame(
# 					data=log_lk.reshape((-1,pos_amps.shape[1])),
# 					index=pn.MultiIndex.from_product([self.ID,np.arange(pos_amps.shape[0],dtype=int)],
# 							names=["source_id","sample"]),
# 					columns=names_groups)
# 				df_probs["logsumexp"] = logsumexp(df_probs.to_numpy(),axis=1)
# 				for name in names_groups:
# 					df_probs["prob_"+name] = df_probs.apply(lambda x: np.exp(x[name]-x["logsumexp"]),axis=1)
#
# 				df_probs["group"] = df_probs[["prob_"+name for name in names_groups]].apply(np.argmax,axis=1)
# 				df_probs["label"] = df_probs["group"].map({i:val for i,val in enumerate(names_groups)})
# 				df_probs.to_csv(self.dir_out +"/Sources_probabilities.csv")
# 			#-----------------------------------------------------------------------------------------------------
#
# 			idx = st.mode(log_lk.argmax(axis=2),axis=1,keepdims=True)[0].flatten()
#
# 		else:
# 			idx = np.zeros(len(self.ID),dtype=np.int32)
#
# 		grps = [names_groups[i] for i in idx]
#
# 		self.df_groups = pn.DataFrame(data={"group":idx,"label":grps},index=self.ID)
# 		self.df_groups.index.set_names(self.id_name,inplace=True)
