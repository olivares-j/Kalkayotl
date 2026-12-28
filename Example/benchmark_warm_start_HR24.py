'''
Benchmark of the warm start of the fullrank_advi initialisation (init_start, 24 Dec 2026).

sigma Ori, Hunt&Reffert2024 list, Gaia DR4, 6D FGMM. Same processed input, prior, data
options and sampler as the reference run of the IKYNSS pipeline (new recipe):
  GaiaDR4/Results/SFRs/SOCLX_new_recipe/Hunt&Reffert2024_GLASSS/FGMM_joint_0
(171 sources; fullrank_advi init, 500 000 iterations, not converged; fullrank_advi sampler,
4 chains x 3000 draws, 4000 tuning iterations; about 3 h in total).

Variants of the start of fullrank_advi (one process each, to run in parallel):
  A  None          PyMC's default start (control, as in the reference)
  B  pathfinder    Pathfinder mean (covariance "none")
  C  pathfinder    Pathfinder mean and covariance ("full", shrinkage 0.5)
  D  advi          short mean-field ADVI: mean and standard deviations ("diag")
  E  pathfinder    Pathfinder mean and standard deviations ("diag"), learning rate 1e-4
                   (in the beta Pic test the default rate let the fit jump away from the
                   Pathfinder start after ~5000 iterations)
All variants have the same init_iters budget and tolerances, then the reference sampler
(E with the same smaller learning rate in its refits).

Usage (from Kalkayotl/Example; one tmux window per variant):
  python benchmark_warm_start_HR24.py A        # also B, C, D, E
  python benchmark_warm_start_HR24.py compare  # when they have finished

"compare" writes, in the benchmark folder:
  ELBO_vs_iteration.pdf  -ELBO of the four initialisations (log scale);
  Benchmark_summary.csv  per variant: warm-start and total times, the iteration at which the
                         -ELBO comes within 1% of its final value, the final -ELBO, the largest
                         |difference| of the population parameters from the reference in units
                         of the reference sd, and the label agreement with the reference.
Decision rule (plan of 24 Dec): adopt a warm start if it reaches the same final -ELBO,
statistics (all |difference| < 1 sd) and labels as the reference with at least 3x fewer
fullrank_advi iterations, counting the warm start in the time.

Needs pymc-extras for B and C (0.17.0 with PyMC 6.4.0; 0.19.0 with PyMC 6.5.1).
'''
import os
import sys
import json
import time
import numpy as np
import pandas as pn
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

#================ Paths ===================================================
dir_reference = os.path.expanduser(
	"~/Projects/IKYNSS/GaiaDR4/Results/SFRs/SOCLX_new_recipe/Hunt&Reffert2024_GLASSS/FGMM_joint_0/")
file_data = dir_reference + "members.csv"
dir_bench = os.getcwd() + "/Benchmark_warm_start_HR24/"
#===========================================================================

#================ Settings (as in the reference run) ======================
init_iters = 100000      # same budget for every variant (the reference used 500000)
run_kwargs = dict(
	init_method="fullrank_advi",
	init_iters=init_iters,
	init_absolute_tol=5e-3,
	init_relative_tol=1e-5,
	nuts_sampler="fullrank_advi",
	tuning_iters=4000,
	sample_iters=3000,
	chains=4,
	cores=4,
	prior_predictive=False,
	progressbar=True)

variants = {
	"A":{"init_start":None,        "init_start_kwargs":None},
	"B":{"init_start":"pathfinder","init_start_kwargs":{"covariance":"none"}},
	"C":{"init_start":"pathfinder","init_start_kwargs":{"covariance":"full","shrinkage":0.5}},
	"D":{"init_start":"advi",      "init_start_kwargs":{"covariance":"diag","iterations":20000}},
	"E":{"init_start":"pathfinder","init_start_kwargs":{"covariance":"diag"},"init_learning_rate":1e-4},
	}

prior = {"type":"FGMM",
	"parameters":{"location":None,"scale":None,"weights":None,
				  "field_scale":[20.,20.,20.,20.,20.,20.]},
	"hyper_parameters":{"location":{"loc":None,"scl":[20.,20.,20.,5.,5.,5.]},
						"scale":{"loc":[20.,20.,20.,0.5,0.5,0.5]},
						"weights":{"a":np.array([8,2])},
						"eta":None}}
#===========================================================================

def run_variant(key):
	from kalkayotl.inference import Inference
	dir_out = dir_bench + key
	os.makedirs(dir_out,exist_ok=True)
	kal = Inference(dimension=6,dir_out=dir_out,reference_system="Galactic")
	kal.load_data(file_data,release="dr4",sky_error_factor=1e6)
	kal.setup(prior=prior["type"],parameters=prior["parameters"],
			  hyper_parameters=prior["hyper_parameters"],parametrization="central")
	t0 = time.time()
	kal.run(**run_kwargs,**variants[key])
	t_run = time.time()-t0
	kal.load_trace()
	kal.plot_model()
	kal.save_statistics(min_prob=0.5)
	json.dump({"variant":key,"run_time_s":t_run},open(dir_out+"/benchmark_time.json","w"))
	print("Variant {0} done in {1:.1f} min".format(key,t_run/60.))

def compare():
	import matplotlib
	matplotlib.use("PDF")
	import matplotlib.pyplot as plt

	ref_cls = pn.read_csv(dir_reference+"Cluster_statistics.csv",index_col="Parameter")
	ref_src = pn.read_csv(dir_reference+"Sources_statistics.csv",usecols=["source_id","statistic","label"])
	ref_lab = ref_src[ref_src.statistic=="mean"].set_index("source_id")["label"]

	rows = []
	fig,ax = plt.subplots(figsize=(8,5))
	for key in variants:
		dir_out = dir_bench + key
		if not os.path.exists(dir_out+"/Cluster_statistics.csv"):
			print("Variant {0} has not finished; skipped.".format(key))
			continue
		cfg  = json.load(open(dir_out+"/Run_configuration.json"))
		init = cfg["run"]["initialization"]
		ws   = init.get("warm_start") or {}
		hist = np.load(dir_out+"/Initialization.npz")["hist"]
		smooth = pn.Series(hist).rolling(1000,min_periods=1).median().to_numpy()
		final  = np.median(hist[-1000:])
		within = np.where(np.abs(smooth-final) <= 0.01*np.abs(final))[0]
		ax.plot(np.arange(1,len(hist)+1),hist,lw=0.5,
				label="{0}: {1}".format(key,variants[key]["init_start"]))

		new_cls = pn.read_csv(dir_out+"/Cluster_statistics.csv",index_col="Parameter")
		common = ref_cls.index.intersection(new_cls.index)
		diff = ((new_cls.loc[common,"mean"]-ref_cls.loc[common,"mean"])/ref_cls.loc[common,"sd"]).abs()

		new_src = pn.read_csv(dir_out+"/Sources_statistics.csv",usecols=["source_id","statistic","label"])
		new_lab = new_src[new_src.statistic=="mean"].set_index("source_id")["label"]
		both = ref_lab.index.intersection(new_lab.index)

		rows.append({"variant":key,
			"init_start":variants[key]["init_start"],
			"covariance":ws.get("covariance"),
			"warm_start_time_min":ws.get("time_s",0.0)/60.,
			"run_time_min":json.load(open(dir_out+"/benchmark_time.json"))["run_time_s"]/60.,
			"init_iterations":init["iterations"],
			"iterations_to_1pct":int(within[0]+1) if len(within) > 0 else np.nan,
			"first_loss":float(hist[0]),
			"final_loss":float(final),
			"max_abs_diff_sd":float(diff.max()),
			"n_params_diff_gt_1sd":int((diff > 1).sum()),
			"label_agreement":float((ref_lab.loc[both]==new_lab.loc[both]).mean()),
			"n_field":int((new_lab=="Field").sum())})

	ax.set_xscale("log")
	ax.set_yscale("log")
	ax.set_xlabel("Iteration")
	ax.set_ylabel("-ELBO")
	ax.legend()
	fig.savefig(dir_bench+"ELBO_vs_iteration.pdf",bbox_inches="tight")
	df = pn.DataFrame(rows)
	df.to_csv(dir_bench+"Benchmark_summary.csv",index=False)
	print(df.round(3).to_string(index=False))

if __name__ == "__main__":
	assert len(sys.argv) == 2, "Usage: python benchmark_warm_start_HR24.py A|B|C|D|E|compare"
	if sys.argv[1] == "compare":
		compare()
	else:
		assert sys.argv[1] in variants, "Variant must be one of {0}".format(list(variants))
		run_variant(sys.argv[1])
