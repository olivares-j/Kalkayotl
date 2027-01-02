'''
Copyright 2020 Javier Olivares Romero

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
import sys
import numpy as np
import pymc as pm
import string
from pymc import Model
import pytensor
from pytensor import tensor as tt, function

from kalkayotl.GGD import GeneralizedGamma

#================= Workaround for a PyMC bug ===================================
# CholeskyCovPacked.backward (and .forward) index its input with a symbolic tensor. When the
# initial values (e.g. from ADVI) are numpy arrays keyed by the transformed name
# (e.g. "chol_cholesky-cov-packed__"), this raises
# "IndexError: only integers, slices ...". Reproduced in PyMC 5.28.5 and 6.4.0.
# Converting the input to a tensor first is harmless when the bug is fixed.
def _patch_cholesky_cov_packed():
	"""Works around a PyMC bug in ``CholeskyCovPacked`` (applied once, at import).

	``CholeskyCovPacked.backward`` and ``.forward`` index their input with a
	symbolic tensor, which raises an IndexError when the initial values (e.g. from
	ADVI) are NumPy arrays. The patch converts the input to a tensor first, which
	is harmless once the bug is fixed in PyMC. Reproduced in PyMC 5.28.5 and 6.4.0.
	"""
	from pymc.distributions import transforms as _transforms
	cls = getattr(_transforms,"CholeskyCovPacked",None)
	if cls is None or getattr(cls,"_kalkayotl_patched",False):
		return
	_backward = cls.backward
	_forward  = cls.forward

	def backward(self,value,*inputs):
		if not isinstance(value,pytensor.graph.basic.Variable):
			value = tt.as_tensor_variable(value)
		return _backward(self,value,*inputs)

	def forward(self,value,*inputs):
		if not isinstance(value,pytensor.graph.basic.Variable):
			value = tt.as_tensor_variable(value)
		return _forward(self,value,*inputs)

	cls.backward = backward
	cls.forward  = forward
	cls._kalkayotl_patched = True

_patch_cholesky_cov_packed()
#===============================================================================


################################## Model 1D ####################################
class Model1D(Model):
	"""PyMC model of the distances of the sources (1D).

	Built by :meth:`kalkayotl.inference.Inference.setup`; users do not normally
	create it directly. Its variables are named with the prefix ``1D::``.

	Parameters
	----------
	n_sources : int
	    Number of sources.
	mu_data : ndarray
	    Observed values of all sources, flattened (source by source), without the
	    missing values.
	tau_data : ndarray
	    Uncertainties of ``mu_data``: their standard deviations if
	    ``indep_measures`` is True, otherwise the Cholesky factor of their
	    covariance matrix (which includes the angular covariances of the Gaia
	    systematics).
	indep_measures : bool, default False
	    If True the observables are independent (``tau_data`` are standard
	    deviations); otherwise they follow a multivariate normal.
	prior : str, default "Gaussian"
	    Prior family of the sources.
	parameters : dict
	    Population parameters: None to infer them, a value to keep them fixed.
	hyper : dict
	    Hyper-parameters of the priors, as resolved by
	    :meth:`kalkayotl.inference.Inference.setup`.
	transformation : callable
	    Forward model: from the physical coordinates of the sources to the
	    observables (see :mod:`kalkayotl.Transformations`).
	parametrization : {"central", "non-central"}
	    Parametrization of the source coordinates.
	identifiers : sequence
	    Source identifiers (coordinate ``source_id``).
	dimension : int, default 1
	    Dimension of the model.
	coordinates : list of str
	    Name of the coordinate (``["distance"]``).
	observables : list of str
	    Name of the observable (``["parallax"]``).

	Notes
	-----
	Available priors: "Uniform", "Gaussian", "StudentT", "GMM" and "FGMM".
	"""
	def __init__(self,n_sources,mu_data,tau_data,
		indep_measures=False,
		dimension=1,
		prior="Gaussian",
		parameters={"location":None,"scale": None},
		hyper=None,
		transformation=None,
		parametrization="central",
		identifiers=None,
		coordinates=["distance"],
		observables=["parallax"]
		):
		super().__init__(name="1D", model=None)
		self.add_coord("source_id",values=identifiers)
		self.add_coord("coordinate",values=coordinates)
		self.add_coord("observable",values=observables)

		print("Using {0} parametrization".format(parametrization))
		assert dimension == 1, "This class is only for 1D models!"

		#================ Hyper-parameters =====================================
		#----------------- Mixture prior families ----------------------------
		if "GMM" in prior:
			#------------- Names ---------------------------------------------------
			n_components = hyper["weights"]["n_components"]
			if prior == "FGMM":
				names_components = list(string.ascii_uppercase)[:(n_components-1)]
				names_components.append("Field")
			else:
				names_components = list(string.ascii_uppercase)[:n_components]
			self.add_coord("component",values=names_components)
			#-----------------------------------------------------------------------

			#------------- Weights ---------------------------
			if parameters["weights"] is None:
				weights = pm.Dirichlet("weights",
							a=hyper["weights"]["a"],dims="component")
			else:
				weights = pm.Deterministic("weights",pytensor.shared(parameters["weights"]),
							dims="component")
			#------------------------------------------------

			#----------- Locations ------------------------------------------
			if parameters["location"] is None:
				if prior == "GMM":
					loc = pm.Normal("loc",
								mu=hyper["location"]["loc"],
								sigma=hyper["location"]["scl"],
								shape=(n_components,dimension),
								dims=("component","coordinate"))
				elif prior == "GGD":
					alpha = pm.Uniform("alpha",lower=0.0,upper=100.,initval=hyper["alpha"])
					beta = pm.Uniform("beta",lower=-1.0,upper=99.,initval=hyper["gamma"])
				else:
					#-------------- Repeat same location --------------
					loc_i = pm.Normal("centre",
								mu=hyper["location"]["loc"],
								sigma=hyper["location"]["scl"],
								shape=dimension)

					loc  = pytensor.shared(np.zeros((n_components,dimension)))
					for i in range(n_components):
						loc  = tt.set_subtensor(loc[i],loc_i)

					loc = pm.Deterministic("loc",loc,
						dims=("component","coordinate"))
					#--------------------------------------------------
					
			else:
				#----------------- Fixed location -----------------
				loc  = pytensor.shared(np.zeros((n_components,dimension)))
				for i in range(n_components):
					loc  = tt.set_subtensor(loc[i],
							np.array(parameters["location"][i]))
				loc = pm.Deterministic("loc",loc,
					dims=("component","coordinate"))
				#--------------------------------------------------
			#----------------------------------------------------------------------------

			#---------- Standard deviations ----------------------------------
			if parameters["scale"] is None and prior in ["GMM","CGMM"]:
				std = pm.Gamma("std",
							alpha=2.0,
							beta=1./hyper["scale"]["loc"],
							shape=(n_components,dimension),
							dims=("component","coordinate"))

			elif parameters["scale"] is None and prior == "FGMM":
				stds = pytensor.shared(np.zeros((n_components,dimension)))

				stds_i = pm.Gamma("sds_cls",
							alpha=2.0,
							beta=1./hyper["scale"]["loc"],
							shape=(n_components-1,dimension))

				stds = tt.set_subtensor(stds[:(n_components-1)],stds_i)

				#------------ Field -----------------------------------
				stds = tt.set_subtensor(stds[-1],
						np.array(parameters["field_scale"]))
				#---------------------------------------------------

				std = pm.Deterministic("std", stds,dims=("component","coordinate"))

			else:
				std = pytensor.shared(np.zeros((n_components,dimension)))
				for i in range(n_components):
					std = tt.set_subtensor(std[i],np.array(parameters["scale"][i]))

				std = pm.Deterministic("std", std, dims=("component","coordinate"))
			#--------------------------------------------------------------------
		#---------------------------------------------------------------------------------

		#-------------- Non-mixture prior families ----------------------------------
		else:
			#--------- Location ----------------------------------
			if parameters["location"] is None:
				loc = pm.Normal("loc",
						mu=hyper["location"]["loc"],
						sigma=hyper["location"]["scl"],
						shape=dimension,
						dims="coordinate")
			else:
				loc = pm.Deterministic("loc",
						pytensor.shared(parameters["location"]),
						dims="coordinate")
			#------------------------------------------------------

			#---------- Covariance matrix ------------------------------------
			if parameters["scale"] is None:
				std = pm.Gamma("std",
							alpha=2.0,
							beta=1./hyper["scale"]["loc"],
							shape=dimension,
							dims="coordinate",
							initval=[200.])
			else:
				std = pm.Deterministic("std",
						pytensor.shared(parameters["scale"]),
						dims="coordinate")
			#--------------------------------------------------------------
		#----------------------------------------------------------------------------
		#==============================================================================

		#================= True values ========================================================
		#--------- Cluster oriented prior-----------------------------------------------
		if prior == "Uniform":
			if parametrization == "central":
				source = pm.Uniform("source",lower=loc-std,upper=loc+std,
									shape=(n_sources,dimension),
									dims=("source_id","coordinate"))
			else:
				offset = pm.Uniform("offset",lower=-1.,upper=1.,shape=(n_sources,dimension))
				source = pm.Deterministic("source",loc + std*offset,
									dims=("source_id","coordinate"))

		elif prior == "Gaussian":
			if parametrization == "central":
				source = pm.Normal("source",mu=loc,sigma=std,shape=(n_sources,dimension),
									dims=("source_id","coordinate"))
			else:
				offset = pm.Normal("offset",mu=0.0,sigma=1.0,shape=(n_sources,dimension))
				source = pm.Deterministic("source",loc + std*offset,
									dims=("source_id","coordinate"))

		elif prior == "StudentT":
			# nu is truncated at hyper["nu"]["min"] (default 0.1): for nu -> 0 the chi-square draw
			# behind a Student-t underflows to 0 and the prior predictive divides by zero.
			# Previous version: nu = pm.Gamma("nu",alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"])
			nu = pm.Truncated("nu",pm.Gamma.dist(alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"]),
							lower=hyper["nu"]["min"])

			if parametrization == "central":
				source = pm.StudentT("source",nu=nu,mu=loc,sigma=std,shape=(n_sources,dimension),
									dims=("source_id","coordinate"))
			else:
				offset = pm.StudentT("offset",nu=nu,mu=0.0,sigma=1.0,shape=(n_sources,dimension))
				source = pm.Deterministic("source",loc + std*offset,
									dims=("source_id","coordinate"))

		# elif prior == "EFF":
		# 	if parameters["gamma"] is None:
		# 		x = pm.Gamma("x",alpha=2.0,beta=1./hyper["gamma"])
		# 		gamma = pm.Deterministic("gamma",1.0+x)
		# 	else:
		# 		gamma = pytensor.shared(np.array(parameters["gamma"]))

		# 	if parametrization == "central":
		# 		source = EFF("source",location=loc,scale=std,gamma=gamma,
		# 							shape=(n_sources,dimension),
		# 							dims=("source_id","coordinate"))
		# 	else:
		# 		offset = EFF("offset",location=0.0,scale=1.0,gamma=gamma,
		# 							shape=(n_sources,dimension))
		# 		source = pm.Deterministic("source",loc + std*offset,
		# 							dims=("source_id","coordinate"))

		# elif prior == "King":
		# 	if parameters["rt"] is None:
		# 		x  = pm.Gamma("x",alpha=2.0,beta=1./hyper["gamma"])
		# 		rt = pm.Deterministic("rt",1.0+x)
		# 	else:
		# 		rt = pytensor.shared(np.array(parameters["rt"]))

		# 	if parametrization == "central":
		# 		source = King("source",location=loc,scale=scl,rt=rt,
		# 							shape=(n_sources,dimension),
		# 							dims=("source_id","coordinate"))
		# 	else:
		# 		offset = King("offset",location=0.0,scale=1.0,rt=rt,
		# 							shape=(n_sources,dimension))
		# 		source = pm.Deterministic("source",loc + std*offset,
		# 							dims=("source_id","coordinate"))
			
		# elif prior == "EDSD":
		# 	source = EDSD("source",scale=std,
		# 							shape=(n_sources,dimension),
		# 							dims=("source_id","coordinate"))
		# elif prior == "GGD": #NOTE: hyper["beta"] goes to the scale parameter, so alpha=hyper["alpha"], beta=hyper["gamma"]
		# 	source = GGD("source",scale=std,alpha=alpha,beta=beta,
		# 							shape=(n_sources,dimension),
		# 							dims=("source_id","coordinate"))

		elif "GMM" in prior:				
			comps = [ pm.Normal.dist(mu=loc[i],sigma=std[i]) for i in range(n_components)]

			source = pm.Mixture("source",w=weights,comp_dists=comps,
									shape=(n_sources,dimension),
									dims=("source_id","coordinate"))

		else:
			sys.exit("ERROR: prior not recognized!")
		#-----------------------------------------------------------------------------
		#=======================================================================================

		#----------------- Transformations -------------------------
		true = pm.Deterministic("true",transformation(source),
									dims=("source_id","observable"))

		#----------------------- Likelihood --------------------------------------
		if indep_measures:
			pm.Normal('obs', mu=pm.math.flatten(true), 
						sigma=tau_data,observed=mu_data)
		else:
			pm.MvNormal('obs', mu=pm.math.flatten(true), 
						chol=tau_data,observed=mu_data)
		#-------------------------------------------------------------------------

		#------------ Generated quantities ------------------------------------
		distance = pm.Deterministic("distance",dims="source_id",
					var=source[:,0])
		#----------------------------------------------------------------------
####################################################################################################

############################ ND Model ###########################################################
class Model3D6D(Model):
	"""PyMC model of the positions (3D) or positions and velocities (6D) of the sources, with a joint distribution in phase space.

	Built by :meth:`kalkayotl.inference.Inference.setup` when no velocity field
	(``kappa``) is requested. Its variables are named with the prefix ``3D::``
	or ``6D::``.

	Parameters
	----------
	n_sources : int
	    Number of sources.
	mu_data : ndarray
	    Observed values of all sources, flattened (source by source), without the
	    missing values.
	tau_data : ndarray
	    Uncertainties of ``mu_data``: their standard deviations if
	    ``indep_measures`` is True, otherwise the Cholesky factor of their
	    covariance matrix (which includes the angular covariances of the Gaia
	    systematics).
	idx_data : ndarray of int
	    Positions, in the flattened array of all observables, of the values in
	    ``mu_data`` (missing radial velocities are left out).
	indep_measures : bool, default False
	    If True the observables are independent (``tau_data`` are standard
	    deviations); otherwise they follow a multivariate normal.
	prior : str, default "Gaussian"
	    Prior family of the sources.
	parameters : dict
	    Population parameters: None to infer them, a value to keep them fixed.
	hyper : dict
	    Hyper-parameters of the priors, as resolved by
	    :meth:`kalkayotl.inference.Inference.setup`.
	transformation : callable
	    Forward model: from the physical coordinates of the sources to the
	    observables (see :mod:`kalkayotl.Transformations`).
	parametrization : {"central", "non-central"}
	    Parametrization of the source coordinates.
	identifiers : sequence
	    Source identifiers (coordinate ``source_id``).
	dimension : {3, 6}, default 3
	    Dimension of the model.
	coordinates : list of str
	    Names of the coordinates (X, Y, Z and, in 6D, U, V, W).
	observables : list of str
	    Names of the observables.

	Notes
	-----
	Available priors: "Gaussian", "StudentT", "GMM" and "FGMM". The correlations
	between coordinates have an LKJ prior.
	"""
	def __init__(self,n_sources,mu_data,tau_data,idx_data,
		indep_measures=False,
		dimension=3,
		prior="Gaussian",
		parameters={"location":None,"scale":None},
		hyper=None,
		transformation=None,
		parametrization="non-central",
		identifiers=None,
		coordinates=["X","Y","Z"],
		observables=["ra","dec","parallax"]):
		super().__init__(name="{0}D".format(dimension),model=None)
		self.add_coord("source_id",values=identifiers)
		self.add_coord("observable",values=observables)
		self.add_coord("coordinate",values=coordinates)
		self.add_coord("coordinates",values=coordinates) #To avoid duplicated dimension names

		#------------------- Data ------------------------------------------------------
		if n_sources == 0:
			sys.exit("Data has length zero! You must provide at least one data point.")
		#-------------------------------------------------------------------------------

		print("Using {0} parametrization".format(parametrization))

		#================ Hyper-parameters =====================================
		#----------------- Mixture prior families ----------------------------
		if "GMM" in prior:
			#------------- Names ---------------------------------------------------
			n_components = hyper["weights"]["n_components"]
			if prior == "FGMM":
				names_components = list(string.ascii_uppercase)[:(n_components-1)]
				names_components.append("Field")
			else:
				names_components = list(string.ascii_uppercase)[:n_components]
			self.add_coord("component",values=names_components)
			#-----------------------------------------------------------------------

			#------------- Weights ---------------------------
			if parameters["weights"] is None:
				weights = pm.Dirichlet("weights",
							a=hyper["weights"]["a"],dims="component")
			else:
				weights = pm.Deterministic("weights",
							pytensor.shared(parameters["weights"]),
							dims="component")
			#------------------------------------------------

			#----------- Locations ------------------------------------------
			if parameters["location"] is None:
				if prior == "GMM":
					loc = pm.Normal("loc",
								mu=hyper["location"]["loc"],
								sigma=hyper["location"]["scl"],
								shape=(n_components,dimension),
								dims=("component","coordinate"))
				else:
					#-------------- Repeat same location --------------
					loc_i = pm.Normal("centre",
								mu=hyper["location"]["loc"],
								sigma=hyper["location"]["scl"],
								shape=dimension)

					loc  = pytensor.shared(np.zeros((n_components,dimension)))
					for i in range(n_components):
						loc  = tt.set_subtensor(loc[i],loc_i)

					loc = pm.Deterministic("loc",loc,
						dims=("component","coordinate"))
					#--------------------------------------------------
					
			else:
				#----------------- Fixed location -----------------
				loc  = pytensor.shared(np.zeros((n_components,dimension)))
				for i in range(n_components):
					loc  = tt.set_subtensor(loc[i],
							np.array(parameters["location"][i]))
				loc = pm.Deterministic("loc",loc,
						dims=("component","coordinate"))
				#--------------------------------------------------
			#----------------------------------------------------------------------------

			#---------- Covariance matrices -----------------------------------
			stds = pytensor.shared(np.zeros((n_components,dimension)))
			corr = pytensor.shared(np.zeros((n_components,dimension,dimension)))
			chol = pytensor.shared(np.zeros((n_components,dimension,dimension)))

			if parameters["scale"] is None and prior in ["GMM","CGMM"]:
				for i,name in enumerate(names_components):
					chol_i,corr_i,stds_i = pm.LKJCholeskyCov(
											"chol_{0}".format(name), 
											n=dimension, 
											eta=hyper["eta"], 
											sd_dist=pm.Gamma.dist(
												alpha=2.0,
												beta=1./hyper["scale"]["loc"]),
											compute_corr=True,
											store_in_trace=False)
					chol = tt.set_subtensor(chol[i],chol_i)
					corr = tt.set_subtensor(corr[i],corr_i)
					stds = tt.set_subtensor(stds[i],stds_i)

			elif parameters["scale"] is None and prior == "FGMM":
				for i in range(n_components-1):
					chol_i,corr_i,stds_i = pm.LKJCholeskyCov(
											"chol_{0}".format(names_components[i]), 
											n=dimension, 
											eta=hyper["eta"], 
											sd_dist=pm.Gamma.dist(
												alpha=2.0,
												beta=1./hyper["scale"]["loc"]),
											compute_corr=True,
											store_in_trace=False)
					chol = tt.set_subtensor(chol[i],chol_i)
					corr = tt.set_subtensor(corr[i],corr_i)
					stds = tt.set_subtensor(stds[i],stds_i)

				#------------ Field -----------------------------------
				stds_i = np.array(parameters["field_scale"])
				chol_i = np.diag(stds_i)
				cov = np.dot(chol_i, chol_i.T)
				inv_stds = np.diag(1. / stds_i)
				corr_i = inv_stds @ cov @ inv_stds

				chol = tt.set_subtensor(chol[-1],chol_i)
				corr = tt.set_subtensor(corr[-1],corr_i)
				stds = tt.set_subtensor(stds[-1],stds_i)
				#---------------------------------------------------

			else:
				for i,name in enumerate(names_components):
					#--------- Extract ---------------------------------
					chol_i = np.linalg.cholesky(parameters["scale"][i])
					cov = np.dot(chol_i, chol_i.T)
					stds_i = np.sqrt(np.diag(cov))
					inv_stds = np.diag(1. / stds_i)
					corr_i = inv_stds @ cov @ inv_stds
					#---------------------------------------------------

					chol = tt.set_subtensor(chol[i],chol_i)
					corr = tt.set_subtensor(corr[i],corr_i)
					stds = tt.set_subtensor(stds[i],stds_i)

			corr = pm.Deterministic("corr", corr,
							dims=("component","coordinate","coordinates"))
			stds = pm.Deterministic("std", stds,
							dims=("component","coordinate"))
			#--------------------------------------------------------------------
		#---------------------------------------------------------------------------------

		#-------------- Non-mixture prior families ----------------------------------
		else:
			#--------- Location ----------------------------------
			if parameters["location"] is None:
				loc = pm.Normal("loc",
						mu=hyper["location"]["loc"],
						sigma=hyper["location"]["scl"],
						shape=dimension,
						dims="coordinate")
			else:
				loc = pm.Deterministic("loc",pytensor.shared(parameters["location"]),
						dims="coordinate")
			#------------------------------------------------------

			#---------- Covariance matrix ------------------------------------
			if parameters["scale"] is None:
				chol,corr,stds = pm.LKJCholeskyCov("chol", 
								n=dimension, 
								eta=hyper["eta"], 
								sd_dist=pm.Gamma.dist(
									alpha=2.0,
									beta=1./hyper["scale"]["loc"]),
								compute_corr=True,
								store_in_trace=False)

			else:
				#--------- Extract ---------------------------------
				chol_i = np.linalg.cholesky(parameters["scale"])
				cov = np.dot(chol_i, chol_i.T)
				stds_i = np.sqrt(np.diag(cov))
				inv_stds = np.diag(1. / stds_i)
				corr_i = inv_stds @ cov @ inv_stds
				
				chol = pytensor.shared(chol_i)
				corr = pytensor.shared(corr_i)
				stds = pytensor.shared(stds_i)
				#---------------------------------------------------


			corr = pm.Deterministic("corr", corr,
							dims=("coordinate","coordinates"))
			stds = pm.Deterministic("std", stds,
							dims="coordinate")
		#----------------------------------------------------------------------------
		#==============================================================================

		#===================== True values ============================================		
		if prior == "Gaussian":
			if parametrization == "central":
				source = pm.MvNormal("source",mu=loc,chol=chol,
					shape=(n_sources,dimension),
					dims=("source_id","coordinate"))
			else:
				offset = pm.Normal("offset",mu=0,sigma=1,
					shape=(n_sources,dimension))
				source = pm.Deterministic("source",loc + chol.dot(offset.T).T,
					dims=("source_id","coordinate"))

		elif prior == "StudentT":
			# nu is truncated at hyper["nu"]["min"] (default 0.1): for nu -> 0 the chi-square draw
			# behind a Student-t underflows to 0 and the prior predictive divides by zero.
			# Previous version: nu = pm.Gamma("nu",alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"])
			nu = pm.Truncated("nu",pm.Gamma.dist(alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"]),
							lower=hyper["nu"]["min"])
			if parametrization == "central":
				source = pm.MvStudentT("source",nu=nu,mu=loc,chol=chol,
					shape=(n_sources,dimension),
					dims=("source_id","coordinate"))
			else:
				offset = pm.StudentT("offset",nu=nu,mu=0,sigma=1,
					shape=(n_sources,dimension))
				source = pm.Deterministic("source",loc + chol.dot(offset.T).T,
					dims=("source_id","coordinate"))

		# elif prior == "King":
		# 	if parameters["rt"] is None:
		# 		pm.Gamma("x",alpha=2.0,beta=1.0/hyper["gamma"])
		# 		pm.Deterministic("rt",1.001+self.x)
		# 	else:
		# 		self.rt = parameters["rt"]

		# 	if parametrization == "central":
		# 		MvKing("source",location=loc,chol=chol,rt=self.rt,
		# 			shape=(n_sources,dimension),
		# 			dims=("source_id","coordinate"))
		# 	else:
		# 		MvKing("offset",location=np.zeros(dimension),chol=np.eye(dimension),rt=self.rt,
		# 			shape=(n_sources,dimension))
		# 		pm.Deterministic("source",
		# 			loc + tt.nlinalg.matrix_dot(self.offset,chol),
		# 			dims=("source_id","coordinate"))

		# elif prior == "EFF":
		# 	if parameters["gamma"] is None:
		# 		pm.Gamma("x",alpha=2.0,beta=1.0/hyper["gamma"])
		# 		pm.Deterministic("gamma",dimension.001+self.x )
		# 	else:
		# 		self.gamma = parameters["gamma"]

		# 	if parametrization == "central":
		# 		MvEFF("source",location=loc,chol=chol,gamma=self.gamma,
		# 			shape=(n_sources,dimension),
		# 			dims=("source_id","coordinate"))
		# 	else:
		# 		MvEFF("offset",location=np.zeros(dimension),chol=np.eye(dimension),gamma=self.gamma,
		# 			shape=(n_sources,dimension))
		# 		pm.Deterministic("source",
		# 			loc + tt.nlinalg.matrix_dot(self.offset,chol),
		# 			dims=("source_id","coordinate"))

		elif "GMM" in prior:
			comps = [ pm.MvNormal.dist(mu=loc[i],chol=chol[i]) for i in range(n_components)]

			#---- Sample from the mixture ----------------------------------
			source = pm.Mixture("source",w=weights,comp_dists=comps,shape=(n_sources,dimension),
					dims=("source_id","coordinate"))
		
		else:
			sys.exit("The specified prior is not supported")
		#=================================================================================

		#----------------------- Transformation-----------------------
		true = pm.Deterministic("true",transformation(source),
					dims=("source_id","observable"))
		#-------------------------------------------------------------

		#----------------------- Likelihood --------------------------------------
		if indep_measures:
			pm.Normal('obs', mu=pm.math.flatten(true)[idx_data], 
						sigma=tau_data,observed=mu_data)
		else:
			pm.MvNormal('obs', mu=pm.math.flatten(true)[idx_data], 
						chol=tau_data,observed=mu_data)
		#-------------------------------------------------------------------------

		#------------ Generated quantities ------------------------------------
		distance = pm.Deterministic("distance",
					var=tt.sqrt(tt.math.sum(tt.sqr(source[:,:3]),axis=1)),
					dims="source_id")
		#----------------------------------------------------------------------

#=================== Velocity field of the 6D models (2 Jan 2027, version 2.4) ====================
def _velocity_term(name,parameters,hyper):
	"""Rotation (``omega``) or shear (``gamma``) vector of the velocity field, in the current model.

	Parameters
	----------
	name : {"omega", "gamma"}
	    Name of the term.
	parameters : dict
	    Population parameters. The term is zero if it is not among them, inferred
	    if None, and fixed otherwise.
	hyper : dict
	    Hyper-parameters, as resolved by :meth:`kalkayotl.inference.Inference.setup`.

	Returns
	-------
	TensorVariable
	    Its X, Y and Z components, in km s-1 pc-1.
	"""
	if name not in parameters:
		return pytensor.shared(np.zeros(3))

	if parameters[name] is not None:
		return pm.Deterministic(name,pytensor.shared(parameters[name]),dims="position")

	if hyper[name]["parametrization"] == "central":
		return pm.Normal(name,mu=hyper[name]["loc"],sigma=hyper[name]["scl"],dims="position")

	#--- Non-central: the scale is inferred (hierarchical prior) -----
	sigma  = pm.Exponential(name+"_sigma",scale=hyper[name]["scl"])
	offset = pm.Normal("offset_"+name,mu=0.0,sigma=1.0,dims="position")
	return pm.Deterministic(name,hyper[name]["loc"] + offset*sigma,dims="position")

def _velocity_gradient(kappa,parameters,hyper,velocity_model):
	"""Velocity gradient tensor T of the 6D models, v = v0 + T r, in the current model.

	In the linear model the off-diagonal elements are the sum of the shear
	(symmetric part, ``gamma``) and the rotation (antisymmetric part, ``omega``),
	with the definitions of
	:meth:`kalkayotl.inference.Inference.linear_velocity_field`, or the six free
	elements of ``T_off`` (called ``omega`` until version 2.3). The tensor is
	stored as the variable ``T``, in km s-1 pc-1. In the constant model they are zero.

	Parameters
	----------
	kappa : TensorVariable
	    Diagonal of T.
	parameters, hyper : dict
	    Population parameters and hyper-parameters.
	velocity_model : {"linear", "constant"}

	Returns
	-------
	TensorVariable
	    T, of shape (3, 3).
	"""
	lnv = pytensor.shared(np.zeros((3,3)))

	if velocity_model != "linear":
		print("Working with the constant velocity model")
		return tt.set_subtensor(lnv[np.diag_indices(3)],kappa)

	print("Working with the linear velocity model")

	if "T_off" in parameters:
		#------- Free off-diagonal elements (the "omega" of versions <= 2.3) -----
		if parameters["T_off"] is None:
			T_off = pm.Normal("T_off",mu=0.0,sigma=hyper["T_off"],shape=(2,3))
		else:
			T_off = pm.Deterministic("T_off",pytensor.shared(parameters["T_off"]))
		upper = T_off[0]    # T_xy, T_xz, T_yz
		lower = T_off[1]    # T_yx, T_zx, T_zy
	else:
		#------- Rotation and shear ----------------------------------------------
		omega = _velocity_term("omega",parameters,hyper)
		gamma = _velocity_term("gamma",parameters,hyper)
		upper = tt.stack([gamma[2]-omega[2],gamma[1]+omega[1],gamma[0]-omega[0]])    # T_xy, T_xz, T_yz
		lower = tt.stack([gamma[2]+omega[2],gamma[1]-omega[1],gamma[0]+omega[0]])    # T_yx, T_zx, T_zy

	lnv = tt.set_subtensor(lnv[np.triu_indices(3,1)],upper)
	lnv = tt.set_subtensor(lnv[np.tril_indices(3,-1)],lower)
	lnv = tt.set_subtensor(lnv[np.diag_indices(3)],kappa)
	return pm.Deterministic("T",lnv,dims=("position","positions"))
#==================================================================================================

class Model6D_linear(Model):
	"""PyMC model of the positions and velocities of the sources with a linear velocity field (6D).

	The velocity of each source is v = v0 + T r + e, where r is its position
	relative to the centre, v0 the mean velocity and e the velocity dispersion.
	The diagonal of the velocity gradient tensor T holds the expansion or
	contraction rates ``kappa`` (one per axis). In the linear model the
	off-diagonal elements are given by the rotation ``omega`` and the shear
	``gamma`` (vectors; one that is not among the parameters is zero), or by the
	six free elements ``T_off`` (an array of shape (2, 3): upper and lower
	triangles; called ``omega`` until version 2.3). In the constant model they are zero. See
	:meth:`kalkayotl.inference.Inference.linear_velocity_field` for the
	decomposition of T into expansion, rotation and shear.

	Built by :meth:`kalkayotl.inference.Inference.setup` when ``kappa`` is among
	the parameters. Its variables are named with the prefix ``6D::``.

	Parameters
	----------
	n_sources : int
	    Number of sources.
	mu_data : ndarray
	    Observed values of all sources, flattened (source by source), without the
	    missing values.
	tau_data : ndarray
	    Uncertainties of ``mu_data``: their standard deviations if
	    ``indep_measures`` is True, otherwise the Cholesky factor of their
	    covariance matrix (which includes the angular covariances of the Gaia
	    systematics).
	idx_data : ndarray of int
	    Positions, in the flattened array of all observables, of the values in
	    ``mu_data`` (missing radial velocities are left out).
	indep_measures : bool, default False
	    If True the observables are independent (``tau_data`` are standard
	    deviations); otherwise they follow a multivariate normal.
	prior : str, default "Gaussian"
	    Prior family of the sources.
	parameters : dict
	    Population parameters: None to infer them, a value to keep them fixed.
	hyper : dict
	    Hyper-parameters of the priors, as resolved by
	    :meth:`kalkayotl.inference.Inference.setup`.
	transformation : callable
	    Forward model: from the physical coordinates of the sources to the
	    observables (see :mod:`kalkayotl.Transformations`).
	parametrization : {"central", "non-central"}
	    Parametrization of the source coordinates.
	identifiers : sequence
	    Source identifiers (coordinate ``source_id``).
	velocity_model : {"linear", "constant"}, default "linear"
	    Linear field (``kappa`` with ``omega`` and/or ``gamma``, or with ``T_off``)
	    or constant expansion (``kappa``).
	coordinates : list of str
	    Names of the coordinates (X, Y, Z, U, V, W).
	observables : list of str
	    Names of the observables.

	Notes
	-----
	Available priors: "Gaussian" and "StudentT". kappa, omega, gamma, T_off and T
	are in km s-1 pc-1.
	"""
	def __init__(self,n_sources,mu_data,tau_data,idx_data,
		indep_measures=False,
		prior="Gaussian",
		parameters={"location":None,"scale":None,"kappa":None,"omega":None,"gamma":None},
		hyper=None,
		transformation=None,
		parametrization="central",
		velocity_model="linear",
		identifiers=None,
		coordinates=["X","Y","Z","U","V","W"],
		observables=["ra","dec","parallax","pmra","pmdec","radial_velocity"]):
		super().__init__(name="6D", model=None)
		self.add_coord("source_id",values=identifiers)
		self.add_coord("observable",values=observables)
		self.add_coord("coordinate",values=coordinates)
		self.add_coord("coordinates",values=coordinates) #To avoid duplicated dimension names
		self.add_coord("position",values=["X","Y","Z"])
		self.add_coord("positions",values=["X","Y","Z"]) #To avoid duplicated dimension names
		self.add_coord("velocity",values=["U","V","W"])
		self.add_coord("velocities",values=["U","V","W"]) #To avoid duplicated dimension names

		#------------------- Data ------------------------------------------------------
		if n_sources == 0:
			sys.exit("Data has length zero! You must provide at least one data point.")
		#-------------------------------------------------------------------------------

		print("Using {0} parametrization".format(parametrization))

		#================ Hyper-parameters =====================================
		#----------------- Mixture prior families ----------------------------
		if "GMM" in prior:
			sys.exit("Not yet implemented")
			#------------- Names ---------------------------------------------------
			n_components = hyper["weights"]["n_components"]
			if prior == "FGMM":
				names_components = list(string.ascii_uppercase)[:(n_components-1)]
				names_components.append("Field")
			else:
				names_components = list(string.ascii_uppercase)[:n_components]
			self.add_coord("component",values=names_components)
			#-----------------------------------------------------------------------

			#------------- Weights ---------------------------
			if parameters["weights"] is None:
				weights = pm.Dirichlet("weights",
							a=hyper["weights"]["a"],dims="component")
			else:
				weights = pm.Deterministic("weights",pytensor.shared(parameters["weights"]),
							dims="component")
			#------------------------------------------------

			#----------- Locations ------------------------------------------
			if parameters["location"] is None:
				if prior == "GMM":
					loc = pm.Normal("loc",
								mu=hyper["location"]["loc"],
								sigma=hyper["location"]["scl"],
								shape=(n_components,6),
								dims=("component","coordinate"))
				else:
					#-------------- Repeat same location --------------
					loc_i = pm.Normal("centre",
								mu=hyper["location"]["loc"],
								sigma=hyper["location"]["scl"],
								shape=6)

					loc  = pytensor.shared(np.zeros((n_components,6)))
					for i in range(n_components):
						loc  = tt.set_subtensor(loc[i],loc_i)

					loc = pm.Deterministic("loc",loc,
						dims=("component","coordinate"))
					#--------------------------------------------------
					
			else:
				#----------------- Fixed location -----------------
				loc  = pytensor.shared(np.zeros((n_components,6)))
				for i in range(n_components):
					loc  = tt.set_subtensor(loc[i],
							np.array(parameters["location"][i]))
				loc = pm.Deterministic("loc",loc,
					dims=("component","coordinate"))
				#--------------------------------------------------
			#----------------------------------------------------------------------------

			#---------- Covariance matrices -----------------------------------
			stds = pytensor.shared(np.zeros((n_components,6)))
			corr = pytensor.shared(np.zeros((n_components,6,6)))
			chol = pytensor.shared(np.zeros((n_components,6,6)))

			if parameters["scale"] is None and prior in ["GMM","CGMM"]:
				for i,name in enumerate(names_components):
					chol_i,corr_i,stds_i = pm.LKJCholeskyCov(
											"chol_{0}".format(name), 
											n=dimension, 
											eta=hyper["eta"], 
											sd_dist=pm.Gamma.dist(
												alpha=2.0,
												beta=1./hyper["scale"]["loc"]),
											compute_corr=True,
											store_in_trace=False)
					chol = tt.set_subtensor(chol[i],chol_i)
					corr = tt.set_subtensor(corr[i],corr_i)
					stds = tt.set_subtensor(stds[i],stds_i)

			elif parameters["scale"] is None and prior == "FGMM":
				for i in range(n_components-1):
					chol_i,corr_i,stds_i = pm.LKJCholeskyCov(
											"chol_{0}".format(names_components[i]), 
											n=dimension, 
											eta=hyper["eta"], 
											sd_dist=pm.Gamma.dist(
												alpha=2.0,
												beta=1./hyper["scale"]["loc"]),
											compute_corr=True,
											store_in_trace=False)
					chol = tt.set_subtensor(chol[i],chol_i)
					corr = tt.set_subtensor(corr[i],corr_i)
					stds = tt.set_subtensor(stds[i],stds_i)

				#------------ Field -----------------------------------
				stds_i = np.array(parameters["field_scale"])
				chol_i = np.diag(stds_i)
				cov = np.dot(chol_i, chol_i.T)
				inv_stds = np.diag(1. / stds_i)
				corr_i = inv_stds @ cov @ inv_stds

				chol = tt.set_subtensor(chol[-1],chol_i)
				corr = tt.set_subtensor(corr[-1],corr_i)
				stds = tt.set_subtensor(stds[-1],stds_i)
				#---------------------------------------------------

			else:
				for i,name in enumerate(names_components):
					#--------- Extract ---------------------------------
					chol_i = np.linalg.cholesky(parameters["scale"][i])
					cov = np.dot(chol_i, chol_i.T)
					stds_i = np.sqrt(np.diag(cov))
					inv_stds = np.diag(1. / stds_i)
					corr_i = inv_stds @ cov @ inv_stds
					#---------------------------------------------------

					chol = tt.set_subtensor(chol[i],chol_i)
					corr = tt.set_subtensor(corr[i],corr_i)
					stds = tt.set_subtensor(stds[i],stds_i)

			corr = pm.Deterministic("corr", corr,
						dims=("component","coordinate","coordinates"))
			stds = pm.Deterministic("std", stds,
						dims=("component","coordinate"))
			#--------------------------------------------------------------------
		#---------------------------------------------------------------------------------

		#-------------- Non-mixture prior families ----------------------------------
		else:
			#--------- Location ----------------------------------
			if parameters["location"] is None:
				loc = pm.Normal("loc",
						mu=hyper["location"]["loc"],
						sigma=hyper["location"]["scl"],
						shape=6,
						dims="coordinate")
			else:
				loc = pm.Deterministic("loc",pytensor.shared(parameters["location"]),
						dims="coordinate")
			#------------------------------------------------------

			#---------- Covariance matrix ------------------------------------
			if parameters["scale"] is None:
				chol_pos,corr_pos,stds_pos = pm.LKJCholeskyCov("chol_pos", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Gamma.dist(
									alpha=2.0,
									beta=1./hyper["scale"]["loc"][:3]),
								compute_corr=True,
								store_in_trace=False)
				chol_vel,corr_vel,stds_vel = pm.LKJCholeskyCov("chol_vel", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Gamma.dist(
									alpha=2.0,
									beta=1./hyper["scale"]["loc"][3:]),
								compute_corr=True,
								store_in_trace=False)

			else:
				#------------- Extract scale of positions -------------------
				chol_pos_i = np.linalg.cholesky(parameters["scale"][:3,:3])
				cov = np.dot(chol_pos_i, chol_pos_i.T)
				stds_pos_i = np.sqrt(np.diag(cov))
				inv_stds = np.diag(1. / stds_pos_i)
				corr_pos_i = inv_stds @ cov @ inv_stds
				#----------------------------------------------------------

				#------------- Extract scale of velocities -------------------
				chol_vel_i = np.linalg.cholesky(parameters["scale"][3:,3:])
				cov = np.dot(chol_vel_i, chol_vel_i.T)
				stds_vel_i = np.sqrt(np.diag(cov))
				inv_stds = np.diag(1. / stds_vel_i)
				corr_vel_i = inv_stds @ cov @ inv_stds
				#----------------------------------------------------------
				
				chol_pos = pytensor.shared(chol_pos_i)
				chol_vel = pytensor.shared(chol_vel_i)

				stds_pos = pytensor.shared(stds_pos_i)
				stds_vel = pytensor.shared(stds_vel_i)

				corr_pos = pytensor.shared(corr_pos_i)
				corr_vel = pytensor.shared(corr_vel_i)
				
			#--------------------------------------------------------------

			corr_pos = pm.Deterministic("corr_pos", corr_pos,
						dims=("position","positions"))
			corr_vel = pm.Deterministic("corr_vel", corr_vel,
						dims=("velocity","velocities"))

			stds = pm.Deterministic("std",
						tt.concatenate([stds_pos,stds_vel],axis=0),
						dims="coordinate")
		#----------------------------------------------------------------------------
		#==============================================================================

		#=================== Velocity field ==============================
		#-------------------------- Kappa ----------------------------------------
		if parameters["kappa"] is None:
			kappa_mu    = pm.Deterministic("kappa_mu",pytensor.shared(hyper["kappa"]["loc"]))
			kappa_sigma = pm.Deterministic("kappa_sigma",pytensor.shared(hyper["kappa"]["scl"]))

			if hyper["kappa"]["parametrization"] == "central":
				kappa = pm.Normal("kappa",mu=kappa_mu,sigma=kappa_sigma,
								dims="position")
			else:
				offset_kappa = pm.Normal("offset_kappa",mu=0.0,sigma=1.0,dims="position")
				kappa = pm.Deterministic("kappa",kappa_mu + offset_kappa*kappa_sigma,dims="position")
		else:
			kappa = pm.Deterministic("kappa",pytensor.shared(parameters["kappa"]),
							dims="position")
		#-------------------------------------------------------------------------
		
		# 2 Jan 2027: rotation and shear; the previous code is at the end of this file
		lnv = _velocity_gradient(kappa,parameters,hyper,velocity_model)
		#=================================================================

		#===================== True values =========================================================================	
		if prior == "Gaussian":
			if parametrization == "central":
				source_pos = pm.MvNormal("source_pos",mu=loc[:3],chol=chol_pos,shape=(n_sources,3))
				jitter_vel = pm.MvNormal("jitter_vel",mu=loc[3:],chol=chol_vel,shape=(n_sources,3))

				offset_pos = source_pos - loc[:3]
			else:
				epsilon = pm.Normal("epsilon",mu=0,sigma=1,shape=(n_sources,6))

				jitter_vel = loc[3:] + chol_vel.dot(epsilon[:,3:].T).T
				offset_pos = chol_pos.dot(epsilon[:,:3].T).T
				source_pos = loc[:3] + offset_pos
				
			source_vel = jitter_vel + lnv.dot(offset_pos.T).T

		elif prior == "StudentT":
			# nu is truncated at hyper["nu"]["min"] (default 0.1): for nu -> 0 the chi-square draw
			# behind a Student-t underflows to 0 and the prior predictive divides by zero.
			# Previous version: nu = pm.Gamma("nu",alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"],shape=2)
			nu = pm.Truncated("nu",pm.Gamma.dist(alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"]),
							lower=hyper["nu"]["min"],shape=2)
			if parametrization == "central":
				source_pos = pm.MvStudentT("source_pos",nu=nu[0],mu=loc[:3],chol=chol_pos,shape=(n_sources,3))
				jitter_vel = pm.MvStudentT("jitter_vel",nu=nu[1],mu=loc[3:],chol=chol_vel,shape=(n_sources,3))

				offset_pos = source_pos - loc[:3]
			else:
				epsilon = pm.StudentT("epsilon",nu=nu[0],mu=0,sigma=1,shape=(n_sources,6))

				jitter_vel = loc[3:] + chol_vel.dot(epsilon[:,3:].T).T
				offset_pos = chol_pos.dot(epsilon[:,:3].T).T
				source_pos = loc[:3] + offset_pos
				
			source_vel = jitter_vel + lnv.dot(offset_pos.T).T
		
		else:
			sys.exit("The specified prior is not yet supported")

		source = pm.Deterministic("source",
						tt.concatenate([source_pos,source_vel],axis=1),
						dims=("source_id","coordinate"))
		#=========================================================================================================

		#----------------------- Transformation-----------------------
		true = pm.Deterministic("true",transformation(source),
					dims=("source_id","observable"))
		#-------------------------------------------------------------

		#----------------------- Likelihood --------------------------------------
		if indep_measures:
			pm.Normal('obs', mu=pm.math.flatten(true)[idx_data], 
						sigma=tau_data,observed=mu_data)
		else:
			pm.MvNormal('obs', mu=pm.math.flatten(true)[idx_data], 
						chol=tau_data,observed=mu_data)
		#-------------------------------------------------------------------------

		#------------ Generated quantities ------------------------------------
		distance = pm.Deterministic("distance",
					var=tt.sqrt(tt.math.sum(tt.sqr(source[:,:3]),axis=1)),
					dims="source_id")
		#----------------------------------------------------------------------

class Model6D_age(Model):
	"""PyMC model of the positions and velocities of the sources with a linear velocity field and a kinematic age (6D).

	As :class:`Model6D_linear`, but the mean expansion rate is tied to the
	kinematic age: kappa has mean 1/(1.0227 age), with the age in Myr and kappa in
	km s-1 pc-1 (1 km s-1 pc-1 = 1.0227 Myr-1). The age prior is a generalized
	gamma (default), truncated normal or skew normal distribution (see
	:class:`kalkayotl.GGD.GeneralizedGamma`).

	Parameters
	----------
	n_sources : int
	    Number of sources.
	mu_data : ndarray
	    Observed values of all sources, flattened (source by source), without the
	    missing values.
	tau_data : ndarray
	    Uncertainties of ``mu_data``: their standard deviations if
	    ``indep_measures`` is True, otherwise the Cholesky factor of their
	    covariance matrix (which includes the angular covariances of the Gaia
	    systematics).
	idx_data : ndarray of int
	    Positions, in the flattened array of all observables, of the values in
	    ``mu_data`` (missing radial velocities are left out).
	indep_measures : bool, default False
	    If True the observables are independent (``tau_data`` are standard
	    deviations); otherwise they follow a multivariate normal.
	prior : str, default "Gaussian"
	    Prior family of the sources.
	parameters : dict
	    Population parameters: None to infer them, a value to keep them fixed.
	hyper : dict
	    Hyper-parameters of the priors, as resolved by
	    :meth:`kalkayotl.inference.Inference.setup`.
	transformation : callable
	    Forward model: from the physical coordinates of the sources to the
	    observables (see :mod:`kalkayotl.Transformations`).
	parametrization : {"central", "non-central"}
	    Parametrization of the source coordinates.
	identifiers : sequence
	    Source identifiers (coordinate ``source_id``).
	velocity_model : {"linear", "constant"}, default "linear"
	    Linear field (``kappa`` with ``omega`` and/or ``gamma``, or with ``T_off``)
	    or constant expansion (``kappa``).
	coordinates : list of str
	    Names of the coordinates (X, Y, Z, U, V, W).
	observables : list of str
	    Names of the observables.

	Notes
	-----
	Available priors: "Gaussian" and "StudentT".
	"""
	def __init__(self,n_sources,mu_data,tau_data,idx_data,
		indep_measures=False,
		prior="Gaussian",
		parameters={"location":None,"scale":None,"kappa":None,"omega":None,"gamma":None,"age":None},
		hyper=None,
		transformation=None,
		parametrization="central",
		velocity_model="linear",
		identifiers=None,
		coordinates=["X","Y","Z","U","V","W"],
		observables=["ra","dec","parallax","pmra","pmdec","radial_velocity"]):
		super().__init__(name="6D", model=None)
		self.add_coord("source_id",values=identifiers)
		self.add_coord("observable",values=observables)
		self.add_coord("coordinate",values=coordinates)
		self.add_coord("position",values=["X","Y","Z"])
		self.add_coord("positions",values=["X","Y","Z"]) #To avoid duplicated dimension names
		self.add_coord("velocity",values=["U","V","W"])
		self.add_coord("velocities",values=["U","V","W"]) #To avoid duplicated dimension names

		#------------------- Data ------------------------------------------------------
		if n_sources == 0:
			sys.exit("Data has length zero! You must provide at least one data point.")
		#-------------------------------------------------------------------------------

		assert prior in ["Gaussian","StudentT"], "Error: age model is only valid for Gaussian and StudentT"

		print("Using {0} parametrization".format(parametrization))

		
		#--------- Location ----------------------------------
		if parameters["location"] is None:
			loc = pm.Normal("loc",
					mu=hyper["location"]["loc"],
					sigma=hyper["location"]["scl"],
					shape=6,
					dims="coordinate")
		else:
			loc = pm.Deterministic("loc",pytensor.shared(parameters["location"]),
					dims="coordinate")
		#------------------------------------------------------

		#---------- Covariance matrix ------------------------------------
		if parameters["scale"] is None:
			if hyper["scale"]["distribution"] == "TruncatedNormal":
				chol_pos,corr_pos,stds_pos = pm.LKJCholeskyCov("chol_pos", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.TruncatedNormal.dist(
									lower=0.0,
									mu=hyper["scale"]["loc"][:3],
									sigma=hyper["scale"]["scl"][:3]),
								compute_corr=True,
								store_in_trace=False)
				chol_vel,corr_vel,stds_vel = pm.LKJCholeskyCov("chol_vel", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.TruncatedNormal.dist(
									lower=0.0,
									mu=hyper["scale"]["loc"][3:],
									sigma=hyper["scale"]["scl"][3:]),
								compute_corr=True,
								store_in_trace=False)

			elif hyper["scale"]["distribution"] == "Exponential":
				chol_pos,corr_pos,stds_pos = pm.LKJCholeskyCov("chol_pos", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Exponential.dist(
									scale=hyper["scale"]["loc"][:3]),
								compute_corr=True,
								store_in_trace=False)
				chol_vel,corr_vel,stds_vel = pm.LKJCholeskyCov("chol_vel", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Exponential.dist(
									scale=hyper["scale"]["loc"][3:]),
								compute_corr=True,
								store_in_trace=False)

			elif hyper["scale"]["distribution"] == "Gamma":
				chol_pos,corr_pos,stds_pos = pm.LKJCholeskyCov("chol_pos", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Gamma.dist(
									alpha=2.0,
									beta=1./hyper["scale"]["loc"][:3]),
								compute_corr=True,
								store_in_trace=False)
				chol_vel,corr_vel,stds_vel = pm.LKJCholeskyCov("chol_vel", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Gamma.dist(
									alpha=2.0,
									beta=1./hyper["scale"]["loc"][3:]),
								compute_corr=True,
								store_in_trace=False)
			else: #"Gamma+Exponential"
				chol_pos,corr_pos,stds_pos = pm.LKJCholeskyCov("chol_pos", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Gamma.dist(
									alpha=2.0,
									beta=1./hyper["scale"]["loc"][:3]),
								compute_corr=True,
								store_in_trace=False)
				chol_vel,corr_vel,stds_vel = pm.LKJCholeskyCov("chol_vel", 
								n=3, 
								eta=hyper["eta"], 
								sd_dist=pm.Exponential.dist(
									scale=hyper["scale"]["loc"][3:]),
								compute_corr=True,
								store_in_trace=False)

		else:
			#------------- Extract scale of positions -------------------
			chol_pos_i = np.linalg.cholesky(parameters["scale"][:3,:3])
			cov = np.dot(chol_pos_i, chol_pos_i.T)
			stds_pos_i = np.sqrt(np.diag(cov))
			inv_stds = np.diag(1. / stds_pos_i)
			corr_pos_i = inv_stds @ cov @ inv_stds
			#----------------------------------------------------------

			#------------- Extract scale of velocities -------------------
			chol_vel_i = np.linalg.cholesky(parameters["scale"][3:,3:])
			cov = np.dot(chol_vel_i, chol_vel_i.T)
			stds_vel_i = np.sqrt(np.diag(cov))
			inv_stds = np.diag(1. / stds_vel_i)
			corr_vel_i = inv_stds @ cov @ inv_stds
			#----------------------------------------------------------
			
			chol_pos = pytensor.shared(chol_pos_i)
			chol_vel = pytensor.shared(chol_vel_i)

			stds_pos = pytensor.shared(stds_pos_i)
			stds_vel = pytensor.shared(stds_vel_i)

			corr_pos = pytensor.shared(corr_pos_i)
			corr_vel = pytensor.shared(corr_vel_i)
			
		#--------------------------------------------------------------

		corr_pos = pm.Deterministic("corr_pos", corr_pos,
					dims=("position","positions"))

		corr_vel = pm.Deterministic("corr_vel", corr_vel,
					dims=("velocity","velocities"))

		stds = pm.Deterministic("std",
					tt.concatenate([stds_pos,stds_vel],axis=0),
					dims="coordinate")
		#----------------------------------------------------------------------------
		#==============================================================================

		#=================== Velocity field ==============================
		#-------------------------- Age ----------------------------------------
		if parameters["age"] is None:
			if hyper["age"]["distribution"] == "GeneralizedGamma":
				age = pm.Truncated("age",GeneralizedGamma.dist(
										loc=hyper["age"]["loc"]-hyper["age"]["scl"],
										scale=hyper["age"]["scl"],
										d=hyper["age"]["d"],
										p=hyper["age"]["p"]),
									lower=0.01,
									initval=hyper["age"]["loc"])
			else:
				age = pm.TruncatedNormal("age",
									lower=0.01,
									mu=hyper["age"]["loc"],
									sigma=hyper["age"]["scl"])

		else:
			age = pm.Deterministic("age",pytensor.shared(parameters["age"]))

		kappa_mu    = pm.Deterministic("kappa_mu",1./(1.0227121683768*age))
		kappa_sigma = pm.Exponential("kappa_sigma",scale=hyper["kappa"]["scl"])

		if hyper["kappa"]["distribution"] == "StudentT":
			# kappa_nu is truncated at hyper["kappa"]["nu_min"] (default 0.1): for nu -> 0 the
			# chi-square draw behind the Student-t underflows to 0 and the prior predictive divides by zero.
			# Previous version: kappa_nu = pm.Gamma("kappa_nu",alpha=2,beta=hyper["kappa"]["beta"])
			# kappa_nu = pm.Truncated("kappa_nu",pm.Gamma.dist(alpha=2,beta=hyper["kappa"]["beta"]),
			# 				lower=hyper["kappa"]["nu_min"])   # Previous version (until 18 Dec 2026)
			# 18 Dec 2026: optional fixed degrees of freedom, hyper["kappa"]["nu"] (e.g. 1.0: Cauchy).
			# Without "nu" the prior is the truncated Gamma, as before.
			if hyper["kappa"].get("nu",None) is not None:
				kappa_nu = pm.Deterministic("kappa_nu",pytensor.shared(float(hyper["kappa"]["nu"])))
			else:
				kappa_nu = pm.Truncated("kappa_nu",pm.Gamma.dist(alpha=2,beta=hyper["kappa"]["beta"]),
								lower=hyper["kappa"]["nu_min"])
			# Check https://github.com/stan-dev/stan/wiki/prior-choice-recommendations
			if hyper["kappa"]["parametrization"] == "central":
				kappa = pm.StudentT("kappa",nu=kappa_nu,mu=kappa_mu,sigma=kappa_sigma,
								dims="position")
			else:
				offset_kappa = pm.StudentT("offset_kappa",nu=kappa_nu,mu=0.0,sigma=1.0,dims="position")
				kappa = pm.Deterministic("kappa",kappa_mu + offset_kappa*kappa_sigma,dims="position")
		else:
			if hyper["kappa"]["parametrization"] == "central":
				kappa = pm.Normal("kappa",mu=kappa_mu,sigma=kappa_sigma,
								dims="position")
			else:
				offset_kappa = pm.Normal("offset_kappa",mu=0.0,sigma=1.0,dims="position")
				kappa = pm.Deterministic("kappa",kappa_mu + offset_kappa*kappa_sigma,dims="position")
		#-------------------------------------------------------------------------
		
		# 2 Jan 2027: rotation and shear; the previous code is at the end of this file
		lnv = _velocity_gradient(kappa,parameters,hyper,velocity_model)
		#=================================================================

		#===================== True values =========================================================================	
		if prior == "Gaussian":
			if parametrization == "central":
				source_pos = pm.MvNormal("source_pos",mu=loc[:3],chol=chol_pos,shape=(n_sources,3))
				jitter_vel = pm.MvNormal("jitter_vel",mu=loc[3:],chol=chol_vel,shape=(n_sources,3))

				offset_pos = source_pos - loc[:3]
			else:
				epsilon = pm.Normal("epsilon",mu=0,sigma=1,shape=(n_sources,6))

				jitter_vel = loc[3:] + chol_vel.dot(epsilon[:,3:].T).T
				offset_pos = chol_pos.dot(epsilon[:,:3].T).T
				source_pos = loc[:3] + offset_pos
				
			source_vel = jitter_vel + lnv.dot(offset_pos.T).T

		elif prior == "StudentT":
			# nu is truncated at hyper["nu"]["min"] (default 0.1): for nu -> 0 the chi-square draw
			# behind a Student-t underflows to 0 and the prior predictive divides by zero.
			# Previous version: nu = pm.Gamma("nu",alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"],shape=2)
			nu = pm.Truncated("nu",pm.Gamma.dist(alpha=hyper["nu"]["alpha"],beta=hyper["nu"]["beta"]),
							lower=hyper["nu"]["min"],shape=2)
			if parametrization == "central":
				source_pos = pm.MvStudentT("source_pos",nu=nu[0],mu=loc[:3],chol=chol_pos,shape=(n_sources,3))
				jitter_vel = pm.MvStudentT("jitter_vel",nu=nu[1],mu=loc[3:],chol=chol_vel,shape=(n_sources,3))

				offset_pos = source_pos - loc[:3]
			else:
				epsilon = pm.StudentT("epsilon",nu=nu[0],mu=0,sigma=1,shape=(n_sources,6))

				jitter_vel = loc[3:] + chol_vel.dot(epsilon[:,3:].T).T
				offset_pos = chol_pos.dot(epsilon[:,:3].T).T
				source_pos = loc[:3] + offset_pos
				
			source_vel = jitter_vel + lnv.dot(offset_pos.T).T
		
		else:
			sys.exit("The specified prior is not yet supported")

		source = pm.Deterministic("source",
						tt.concatenate([source_pos,source_vel],axis=1),
						dims=("source_id","coordinate"))
		#=========================================================================================================

		#----------------------- Transformation-----------------------
		true = pm.Deterministic("true",transformation(source),
					dims=("source_id","observable"))
		#-------------------------------------------------------------

		#----------------------- Likelihood --------------------------------------
		if indep_measures:
			pm.Normal('obs', mu=pm.math.flatten(true)[idx_data], 
						sigma=tau_data,observed=mu_data)
		else:
			pm.MvNormal('obs', mu=pm.math.flatten(true)[idx_data], 
						chol=tau_data,observed=mu_data)
		#-------------------------------------------------------------------------

		#------------ Generated quantities ------------------------------------
		distance = pm.Deterministic("distance",
					var=tt.sqrt(tt.math.sum(tt.sqr(source[:,:3]),axis=1)),
					dims="source_id")
		#----------------------------------------------------------------------

#============================ Previous code ========================================================
# Velocity field of Model6D_linear and Model6D_age until version 2.3 (2 Jan 2027). Its "omega" are the
# off-diagonal elements of T, now called T_off.
# 		lnv = pytensor.shared(np.zeros((3,3)))
# 		if velocity_model == "linear":
# 			print("Working with the linear velocity model")
#
# 			#-------------------------- Omega ----------------------------------------
# 			if parameters["omega"] is None:
# 				omega = pm.Normal("omega",mu=0.0,sigma=hyper["omega"],shape=(2,3))
# 			else:
# 				omega = pm.Deterministic("omega",pytensor.shared(parameters["omega"]))
# 			#-------------------------------------------------------------------------
#
# 			lnv = tt.set_subtensor(lnv[np.triu_indices(3,1)],omega[0])
# 			lnv = tt.set_subtensor(lnv[np.tril_indices(3,-1)],omega[1])
# 		else:
# 			print("Working with the constant velocity model")
#
# 		lnv = tt.set_subtensor(lnv[np.diag_indices(3)],kappa)
