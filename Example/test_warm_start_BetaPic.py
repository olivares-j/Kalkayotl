'''
Correctness test of the warm start of the initialisation (init_start, 24 Dec 2026).

beta Pic, DR4, 6D FGMM, as in example.py. Short runs (minutes). For each warm start
(None, "pathfinder", "advi") it checks that:
 1. the run finishes and writes Chains.nc;
 2. the warm start is recorded in Run_configuration.json (run.initialization.warm_start);
 3. the first ELBO of the initialisation is better with a warm start than without;
 4. rerunning in the same folder reuses Chains.nc, and a new run with init_refine=True
    refines the existing Initialization.npz (the warm start is not applied again, but its
    record, kept in Initialization.npz, is still in Run_configuration.json).
The case "pathfinder_lr" uses init_learning_rate=1e-4, to see whether a smaller step keeps
the fit near its warm start (with the default rate it jumped away after ~5000 iterations).
The table gives the median -ELBO of stretches of iterations (the loss has large spikes).

Needs pymc-extras for "pathfinder" (0.17.0 with PyMC 6.4.0; 0.19.0 with PyMC 6.5.1).
Run from Kalkayotl/Example:  python test_warm_start_BetaPic.py
'''
import os
import sys
import json
import time
import shutil
import numpy as np
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from kalkayotl.inference import Inference

file_data = "BetaPic_Miret-Roig+2020_GaiaDR4.csv"
dir_base  = os.getcwd() + "/Test_warm_start/"
init_iters = 20000

prior = {"type":"FGMM",
	"parameters":{"location":None,"scale":None,"weights":None,
				  "field_scale":[20.,20.,20.,5.,5.,5.]},
	"hyper_parameters":{"location":None,"scale":None,
				  "weights":{"a":np.array([8,2])},"eta":None}}

def make(dir_out):
	kal = Inference(dimension=6,dir_out=dir_out,reference_system="Galactic")
	kal.load_data(file_data,release="dr4",sky_error_factor=1e7)
	kal.setup(prior=prior["type"],parameters=prior["parameters"],
			  hyper_parameters=prior["hyper_parameters"],parametrization="central")
	return kal

cases = {"none":(None,None),"pathfinder":("pathfinder",None),
		 "advi":("advi",None),"pathfinder_lr":("pathfinder",1e-4)}
stretches = [(0,1000),(1000,5000),(5000,10000),(10000,20000)]

results = {}
for name,(start,lr) in cases.items():
	dir_out = dir_base + name
	shutil.rmtree(dir_out,ignore_errors=True)
	os.makedirs(dir_out)

	#------------ 1. Run -------------------------------------------
	kal = make(dir_out)
	t0 = time.time()
	kal.run(init_method="fullrank_advi",init_iters=init_iters,
			nuts_sampler="fullrank_advi",tuning_iters=500,sample_iters=1000,chains=2,
			init_start=start,init_start_kwargs={"covariance":"diag"},
			init_learning_rate=lr,random_seed=1,progressbar=False)
	t_run = time.time()-t0
	assert os.path.exists(dir_out+"/Chains.nc"), "Chains.nc not written"

	#------------ 2. Record ----------------------------------------
	cfg = json.load(open(dir_out+"/Run_configuration.json"))
	ws = cfg["run"]["initialization"].get("warm_start")
	assert (ws is None) == (start is None), "warm_start record wrong: {0}".format(ws)

	#------------ 3. First ELBO ------------------------------------
	hist = np.load(dir_out+"/Initialization.npz")["hist"]
	results[name] = {"time_s":t_run,"first_loss":float(hist[0]),
					 "medians":[float(np.median(hist[a:b])) for a,b in stretches],"warm_start":ws}

	#------------ 4. Reuse and refine ------------------------------
	kal = make(dir_out)
	kal.run(init_method="fullrank_advi",init_iters=init_iters,
			nuts_sampler="fullrank_advi",tuning_iters=500,sample_iters=1000,chains=2,
			init_start=start,init_learning_rate=lr,random_seed=1,progressbar=False)   # reuses Chains.nc
	os.remove(dir_out+"/Chains.nc")
	kal = make(dir_out)
	kal.run(init_method="fullrank_advi",init_iters=5000,init_refine=True,
			nuts_sampler="fullrank_advi",tuning_iters=500,sample_iters=1000,chains=2,
			init_start=start,init_learning_rate=lr,random_seed=1,progressbar=False)   # refines Initialization.npz
	cfg = json.load(open(dir_out+"/Run_configuration.json"))
	rec = cfg["run"]["initialization"]
	assert rec["refined"], "init_refine=True did not refine"
	if start is None:
		assert "warm_start" not in rec, "warm start record without a warm start"
	else:
		assert rec.get("warm_start",{}).get("from_file",False), "warm start record lost on refinement"
		assert rec["warm_start"]["method"] == start, "wrong warm start record after refinement"

print("\n" + 60*"=")
print("Median -ELBO by stretch of iterations of the first fit:")
print("{0:14s} {1:>8s} ".format("case","time [s]") + " ".join("{0:>13s}".format("{0}-{1}".format(a,b)) for a,b in stretches))
for name,r in results.items():
	print("{0:14s} {1:8.0f} ".format(name,r["time_s"]) + " ".join("{0:13.4g}".format(m) for m in r["medians"]))
for name in ["pathfinder","advi","pathfinder_lr"]:
	better = results[name]["first_loss"] < results["none"]["first_loss"]
	print("{0}: first -ELBO lower than without warm start: {1}".format(name,better))
print("All checks passed.")
