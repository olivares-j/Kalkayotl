'''
Validation of the velocity field of version 2.4 with a converged run of version 2.3 (2 Jan 2027).

Halo of sigma Orionis, list Hunt&Reffert2024-B (35 sources), linear model. The run of version 2.3 used
omega ~ Normal(0,0.1) for the six off-diagonal elements of T. Here it is repeated with the same data, corrections,
priors and sampler settings (read from its Run_configuration.json), but with the rotation omega and the shear gamma
~ Normal(0,0.1/sqrt(2)), which is the same prior of T. The two posteriors must agree within their Monte Carlo errors.

The files needed from the run of version 2.3 are first copied to Test_velocity_field_HR24B/v2.3/, because its folder
may be archived later. If it is run again, the existing chains are reused.

Run from Kalkayotl/Example:  python test_velocity_field_HR24B.py [folder of the run of version 2.3]
'''
import os
import sys
import json
import time
import shutil
import numpy as np
import pandas as pn
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from kalkayotl.inference import Inference

dir_ref = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
	"~/Projects/IKYNSS/GaiaDR4/Results/SFRs/SOCLX_new_recipe/Hunt&Reffert2024-B_GLASSS/Gaussian_linear")
dir_base = os.getcwd() + "/Test_velocity_field_HR24B/"
dir_old  = dir_base + "v2.3/"
dir_new  = dir_base + "v2.4/"
os.makedirs(dir_old,exist_ok=True)
os.makedirs(dir_new,exist_ok=True)

#------------ Run of version 2.3 --------------------------------------------------
for file in ["members.csv","Run_configuration.json","Cluster_statistics.csv","Linear_velocity_field_statistics.csv"]:
	if not os.path.exists(dir_old+file):
		shutil.copy2(os.path.join(dir_ref,file),dir_old+file)
cfg   = json.load(open(dir_old+"Run_configuration.json"))
data  = cfg["load_data"]
setup = cfg["setup"]["resolved"]
args  = cfg["run"]
scl_old = setup["hyper_parameters"]["omega"]
assert isinstance(scl_old,float), "the reference is not a run of version 2.3 with a free omega"

#------------ Same model, with rotation and shear ---------------------------------
parameters = dict(setup["parameters"])
hyper      = {k:(dict(v) if isinstance(v,dict) else v) for k,v in setup["hyper_parameters"].items()}
parameters.update({"omega":None,"gamma":None})
for name in ["omega","gamma"]:
	hyper[name] = {"loc":0.0,"scl":scl_old/np.sqrt(2.0),"parametrization":"central"}

kal = Inference(dimension=6,dir_out=dir_new,reference_system=cfg["init"]["reference_system"],
	indep_measures=cfg["init"]["indep_measures"],sampling_space=cfg["init"]["sampling_space"])
kal.load_data(dir_old+"members.csv",release=data["release"],
	release_args=data["recipe"]["release_args"],sky_error_factor=data["sky_error_factor"])

#--- The data and their corrections must be those of the reference ---
new_data = json.load(open(dir_new+"Run_configuration.json"))["load_data"]
assert new_data["file_data_sha256"] == data["file_data_sha256"], "the data differ from those of the run of version 2.3"
for key in ["n_sources","inflation","corr_func","release_args","parallax_bias"]:
	assert new_data["recipe"][key] == data["recipe"][key], "the corrections differ: {0}".format(key)

kal.setup(prior=setup["prior"],parameters=parameters,hyper_parameters=hyper,parametrization=setup["parametrization"])

start = time.time()
kal.run(**{k:args[k] for k in ["tuning_iters","sample_iters","target_accept","chains","cores","init_method",
	"init_iters","init_absolute_tol","init_relative_tol","init_refine","init_tracker","nuts_sampler"]})
print("run() took {0:.0f} min".format((time.time()-start)/60.))
kal.load_trace()
kal.plot_chains()
kal.save_statistics()

#------------ Comparison ----------------------------------------------------------
old = pn.read_csv(dir_old+"Cluster_statistics.csv",index_col=0)
new = pn.read_csv(dir_new+"Cluster_statistics.csv",index_col=0)
# Elements of the old omega: [[T_xy,T_xz,T_yz],[T_yx,T_zx,T_zy]]
elements = {"6D::omega[0, 0]":"6D::T[X, Y]","6D::omega[0, 1]":"6D::T[X, Z]","6D::omega[0, 2]":"6D::T[Y, Z]",
			"6D::omega[1, 0]":"6D::T[Y, X]","6D::omega[1, 1]":"6D::T[Z, X]","6D::omega[1, 2]":"6D::T[Z, Y]"}
old = old.rename(index=elements)
old = old.loc[old["sd"] > 1e-4]                         # without the constants
rows = [r for r in old.index if r in new.index]
assert all(r in rows for r in elements.values()), "elements of T missing"
old,new_all = old.loc[rows],new
new = new.loc[rows]
cmp = pn.DataFrame({"mean_2.3":old["mean"],"mean_2.4":new["mean"],"sd_2.3":old["sd"],"sd_2.4":new["sd"],
	"diff/sd":(new["mean"]-old["mean"])/old["sd"],
	"diff/mcse":(new["mean"]-old["mean"])/np.hypot(old["mcse_mean"],new["mcse_mean"]),
	"ratio_sd":new["sd"]/old["sd"],
	"ess_2.3":old["ess_bulk"],"ess_2.4":new["ess_bulk"],"r_hat_2.3":old["r_hat"],"r_hat_2.4":new["r_hat"]})
cmp.to_csv(dir_base+"Comparison.csv")
print("\n" + cmp.round({"mean_2.3":3,"mean_2.4":3,"sd_2.3":3,"sd_2.4":3,"diff/sd":2,"diff/mcse":1,"ratio_sd":2,
	"ess_2.3":0,"ess_2.4":0,"r_hat_2.3":3,"r_hat_2.4":3}).to_string())

r_hat = new_all["r_hat"].max()
converged = r_hat < 1.05
# A difference below 0.1 sd is irrelevant, even if the Monte Carlo errors are smaller
agree = ((cmp["diff/mcse"].abs() < 4) | (cmp["diff/sd"].abs() < 0.1)).all() and cmp["ratio_sd"].between(0.85,1.15).all()
print("\nLargest r_hat {0:.3f}, smallest ess {1:.0f}".format(r_hat,new_all["ess_bulk"].min()))
print("Largest |diff/sd| {0:.2f}, sd ratios {1:.2f} to {2:.2f}".format(
	cmp["diff/sd"].abs().max(),cmp["ratio_sd"].min(),cmp["ratio_sd"].max()))
print("RESULT: {0}".format("the chains did not converge, no conclusion" if not converged else
	"versions 2.3 and 2.4 agree" if agree else "TO BE CHECKED, some parameters differ"))
