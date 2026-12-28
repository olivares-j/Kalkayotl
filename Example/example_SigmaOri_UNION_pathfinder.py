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

Example (23 Dec 2026): mixture models of the sigma Orionis UNION list sampled with the
Pathfinder approximation (nuts_sampler="pathfinder"; needs pymc-extras).

The input is the catalogue already processed by the IKYNSS pipeline (Gaia DR4, UNION_GLASSS),
and the data, prior and corrections are those of its runs, so the results can be compared
directly with the reference runs, which used fullrank_advi (FGMM_joint_0: about 10 hours with
5e5 initialisation iterations and 4 chains of 3000 draws). Only the sampler changes.
At the end, the population statistics and the labels are compared with the reference run,
if it exists.

Result of the first test (23 Dec 2026, PyMC 6.5.1, pymc-extras 0.19.0, one fit of 4 paths):
157 s instead of ~10 h, but Pareto k = 19.5 (reliable only below 0.7), L-BFGS stopped at its
1000-iteration limit in 3 of 4 paths, and the result is wrong: weights 0.90/0.10 (reference
0.973/0.027) and std[A] in X, Y, Z of 15.4, 8.3, 6.0 pc (reference 3.5, 2.9, 3.8 pc). The same
happens with beta Pic (k = 10-19, weights that change between fits). Pathfinder's L-BFGS
heads for the mode of the joint density of these centred hierarchical models, where the
low-rank approximation cannot describe the posterior. Do not use it for results; the example is
kept to reproduce the test.
'''
#------------ Load libraries -------------------
from __future__ import absolute_import, unicode_literals, print_function
import sys
import os
import time
os.environ["MKL_NUM_THREADS"] = "1" # Avoids overlapping of processes
os.environ["OMP_NUM_THREADS"] = "1" # Avoids overlapping of processes
import numpy as np
import pandas as pn

#----- Import the module -------------------------------
# sys.path.append('/home/jolivares/Repos/Kalkayotl/src/')
from kalkayotl.inference import Inference
#-------------------------------------------------------

#=============== Model: "FGMM" (decontamination) or "GMM" (groups) ===========
prior_type = "FGMM"
#=============================================================================

#============ Directory and data ===========================================
#---- Directory of the IKYNSS results of the UNION list (Gaia DR4) ---------
dir_ikynss = os.path.expanduser("~/Projects/IKYNSS/GaiaDR4/Results/SFRs/SOCLX/UNION_GLASSS/")
#---------------------------------------------------------------------------

#---- Reference run (fullrank_advi) and its processed input catalogue ------
# FGMM: FGMM_joint_0, 319 sources (the input catalogue after the IKYNSS cleaning).
# GMM : GMM_joint_4, the members left by the FGMM decontamination (312 sources).
dir_reference = dir_ikynss + {"FGMM":"FGMM_joint_0/","GMM":"GMM_joint_4/"}[prior_type]
file_data     = dir_reference + "members.csv"
#---------------------------------------------------------------------------

#---- Output directory (here, next to this script) -------------------------
dir_base = os.getcwd() + "/"
dir_out  = dir_base + "SigmaOri_UNION_6D_{0}_pathfinder".format(prior_type)
#---------------------------------------------------------------------------
#============================================================================

#=============== Tuning knobs ============================
dimension = 6

# Number of independent Pathfinder fits; each one becomes a chain, so R-hat compares
# independent fits. Four as in the reference run.
chains = 4
cores  = 4

# Draws of each fit (after Pareto-smoothed importance sampling), as in the reference run.
sample_iters = 3000

# Pathfinder is used as the sampler. It needs no ADVI initialisation, so init_method,
# init_iters and tuning_iters are not used. Its own options (see
# pymc_extras.inference.fit_pathfinder) are passed through nuts_sampler_kwargs:
#  - num_paths: L-BFGS paths per fit (more paths explore multimodal posteriors better);
#  - num_draws_per_path: draws of each path before the importance resampling;
#  - jitter: spread of the starting points of the paths (unconstrained space).
nuts_sampler = "pathfinder"
nuts_sampler_kwargs = {"num_paths":4,"num_draws_per_path":1000,"jitter":2.0}

# The Pareto k of the importance sampling of each fit is printed and recorded in
# Run_configuration.json (run.pathfinder). Above 0.7 the draws are only approximate,
# and the result should be confirmed with NUTS (nuts_sampler="numpyro").

hdi_prob = 0.95

# Membership: a source whose largest membership probability is below min_prob is
# labelled "uncertain" (as in IKYNSS, systems.min_prob).
min_prob = 0.5
#---------------------------------------------------------------------------

#--------- Gaia data release and data options (as in the reference run) ----
release          = "dr4"
release_args     = None
indep_measures   = False
sky_error_factor = 1.0e6
reference_system = "Galactic"
sampling_space   = "physical"
parametrization  = "central"
#---------------------------------------------------------------------------

#========================= PRIORS (as in the reference runs) ================
priors = {
"FGMM":{"type":"FGMM",
		"parameters":{"location":None,
					  "scale":None,
					  "weights":None,
					  "field_scale":[20.,20.,20.,20.,20.,20.]   # pc and km/s, as in FGMM_joint_0
					  },
		"hyper_parameters":{
							"location":{"loc":None,"scl":[20.,20.,20.,5.,5.,5.]},
							"scale":{"loc":[20.0,20.0,20.0,0.5,0.5,0.5]},
							"weights":{"a":np.array([8,2])},
							"eta":None,
							},
		},
"GMM":{"type":"GMM",
		"parameters":{"location":None,
					  "scale":None,
					  "weights":None
					  },
		"hyper_parameters":{
							"location":{"loc":None,"scl":[20.,20.,20.,5.,5.,5.]},
							"scale":{"loc":[5.0,5.0,5.0,1.,1.,1.]},
							"weights":{"a":np.array([1,1,1,1])},   # four components, as in GMM_joint_4
							"eta":None
							},
		},
}
prior = priors[prior_type]
#============================================================================

#======================= Inference and Analysis =============================
os.makedirs(dir_out,exist_ok=True)

kal = Inference(dimension=dimension,
				dir_out=dir_out,
				indep_measures=indep_measures,
				reference_system=reference_system,
				sampling_space=sampling_space)

kal.load_data(file_data,
			release=release,
			release_args=release_args,
			sky_error_factor=sky_error_factor)

kal.setup(prior=prior["type"],
		  parameters=prior["parameters"],
		  hyper_parameters=prior["hyper_parameters"],
		  parametrization=parametrization)

t_start = time.time()
kal.run(sample_iters=sample_iters,
		chains=chains,
		cores=cores,
		nuts_sampler=nuts_sampler,
		nuts_sampler_kwargs=nuts_sampler_kwargs,
		prior_predictive=True,
		prior_iters=chains*sample_iters,
		progressbar=True)
print("Sampling time: {0:.1f} min".format((time.time()-t_start)/60.))

kal.load_trace()
kal.convergence()
kal.plot_chains()
kal.plot_prior_check()
kal.plot_model()
kal.save_statistics(hdi_prob=hdi_prob,min_prob=min_prob)
#============================================================================

#================== Comparison with the reference run ======================
file_ref_cls = dir_reference + "Cluster_statistics.csv"
file_ref_src = dir_reference + "Sources_statistics.csv"
if os.path.exists(file_ref_cls):
	#------- Population parameters: difference in units of the reference sd -------
	ref = pn.read_csv(file_ref_cls,index_col="Parameter")
	new = pn.read_csv(dir_out+"/Cluster_statistics.csv",index_col="Parameter")
	common = ref.index.intersection(new.index)
	cmp = pn.DataFrame({
		"mean_reference":ref.loc[common,"mean"],
		"mean_pathfinder":new.loc[common,"mean"],
		"sd_reference":ref.loc[common,"sd"],
		"sd_pathfinder":new.loc[common,"sd"]})
	cmp["difference/sd_reference"] = (cmp["mean_pathfinder"]-cmp["mean_reference"])/cmp["sd_reference"]
	cmp["sd_ratio"] = cmp["sd_pathfinder"]/cmp["sd_reference"]
	cmp.to_csv(dir_out+"/Comparison_with_reference.csv",index_label="Parameter")
	print("Population parameters (pathfinder vs reference):")
	print(cmp.round(3).to_string())
	#-------------------------------------------------------------------------------

	#------- Labels: agreement source by source ------------------------------------
	if os.path.exists(file_ref_src):
		lab_ref = pn.read_csv(file_ref_src,usecols=["source_id","statistic","label"])
		lab_new = pn.read_csv(dir_out+"/Sources_statistics.csv",usecols=["source_id","statistic","label"])
		lab_ref = lab_ref[lab_ref["statistic"]=="mean"].set_index("source_id")["label"]
		lab_new = lab_new[lab_new["statistic"]=="mean"].set_index("source_id")["label"]
		both = lab_ref.index.intersection(lab_new.index)
		print("Labels (reference rows, pathfinder columns):")
		print(pn.crosstab(lab_ref.loc[both],lab_new.loc[both]))
	#-------------------------------------------------------------------------------
else:
	print("No reference statistics in {0}: comparison skipped.".format(dir_reference))
#============================================================================
