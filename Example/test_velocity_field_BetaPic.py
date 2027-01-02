'''
Test of the linear velocity field of version 2.4: rotation (omega) and shear (gamma) (2 Jan 2027).

beta Pic, DR4, 6D Gaussian. It checks:
 1. definitions: the tensor T of the model, decomposed by linear_velocity_field, gives back omega and gamma;
 2. prior: omega and gamma with loc 0 and scl 1/sqrt(2) give the same prior of T as T_off with scl 1;
 3. wrong inputs stop with an error (the old omega; T_off together with omega; omega without kappa);
 4. an Initialization.npz of T_off is not reused for omega + gamma (same size, other variables);
 5. posterior: with the priors of item 2, the posterior density of omega + gamma equals that of T_off at the
    same points, up to the constant of the change of variables (exact, no sampling);
 6. every combination of terms, central and non-central, runs and writes its statistics;
 7. chains of version 2.3 (simulated by renaming the variables) are not set aside by run(), and can be analysed.
The runs of items 6 and 7 are short and their chains do NOT converge: they only test that the code works.

Run from Kalkayotl/Example:
  python test_velocity_field_BetaPic.py quick    (items 1-5: only builds the models)
  python test_velocity_field_BetaPic.py old      (items 1-5 and 7)
  python test_velocity_field_BetaPic.py          (all the items)
'''
import os
import sys
import shutil
import numpy as np
import pandas as pn
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import pymc as pm
import xarray
from kalkayotl.inference import Inference
from kalkayotl import Initialization

file_data = "BetaPic_Miret-Roig+2020_GaiaDR4.csv"
dir_base  = os.getcwd() + "/Test_velocity_field/"
quick     = "quick" in sys.argv[1:]
only_old  = "old" in sys.argv[1:]
HALF      = 1.0/np.sqrt(2.0)

def make(name,terms,hyper,age=False,clean=True):
	"""Model with kappa and the given terms; terms: {name: None or fixed value}."""
	dir_out = dir_base + name
	if clean:
		shutil.rmtree(dir_out,ignore_errors=True)
	os.makedirs(dir_out,exist_ok=True)
	parameters = {"location":None,"scale":None,"kappa":None,**terms}
	hypers = {"location":None,"scale":None,"eta":None,"kappa":None,**hyper}
	if age:
		parameters["age"] = None
		hypers["age"] = {"loc":20.0,"scl":10.0}
	kal = Inference(dimension=6,dir_out=dir_out,reference_system="Galactic")
	kal.load_data(file_data,release="dr4",sky_error_factor=1e7)
	kal.setup(prior="Gaussian",parameters=parameters,hyper_parameters=hypers,parametrization="central")
	return kal

def run(kal,tune=300,draws=300,init_iters=5000,**kwargs):
	kal.run(init_method="advi",init_iters=init_iters,tuning_iters=tune,sample_iters=draws,
		target_accept=0.8,chains=2,cores=2,nuts_sampler="numpyro",random_seed=1,progressbar=False,**kwargs)

def table(name,file):
	return pn.read_csv(dir_base + name + "/" + file,index_col=0)

new_zero = {"omega":{"loc":0.0,"scl":HALF},"gamma":{"loc":0.0,"scl":HALF}}
both     = {"omega":None,"gamma":None}

#------------ 1. Definitions ------------------------------------------------------
kal = make("definitions",both,{"omega":None,"gamma":None})
T,omega,gamma = pm.draw([kal.Model["6D::T"],kal.Model["6D::omega"],kal.Model["6D::gamma"]],draws=100,random_seed=1)
field = kal.linear_velocity_field(1000.*T)
for v,x in [("omega",omega),("gamma",gamma)]:
	for i,c in enumerate("xyz"):
		assert np.allclose(field["{0}_{1} [m.s-1.pc-1]".format(v,c)],1000.*x[:,i]), "definition of {0}_{1}".format(v,c)
print("\nTEST 1 passed: definitions of omega and gamma")

#------------ 2. Prior of T -------------------------------------------------------
N = 20000
T_new = pm.draw(make("prior_new",both,new_zero).Model["6D::T"],draws=N,random_seed=1).reshape((N,9))
T_old = pm.draw(make("prior_T_off",{"T_off":None},{"T_off":1.0}).Model["6D::T"],draws=N,random_seed=2).reshape((N,9))
for T in [T_new,T_old]:
	assert np.allclose(T.mean(axis=0),0.0,atol=0.04), "prior mean of T: {0}".format(T.mean(axis=0))
	assert np.allclose(np.cov(T.T),np.eye(9),atol=0.06), "prior covariance of T is not the identity"
print("\nTEST 2 passed: same prior of T")

#------------ 3. Wrong inputs -----------------------------------------------------
def fails(terms,hyper):
	try:
		make("wrong",terms,hyper)
	except (AssertionError,SystemExit) as e:
		print("  stops with: {0}".format(e))
		return True
	return False
assert fails({"omega":None},{"omega":0.1}), "a number as omega hyper-parameter was accepted"
assert fails({"omega":np.zeros((2,3))},{}), "a (2,3) omega was accepted"
assert fails({"omega":None,"T_off":None},{"omega":None,"T_off":1.0}), "omega and T_off were accepted together"
assert fails({"T_off":None},{"T_off":None}), "T_off without hyper-parameter was accepted"
kal = Inference(dimension=6,dir_out=dir_base+"wrong",reference_system="Galactic")
kal.load_data(file_data,release="dr4",sky_error_factor=1e7)
try:
	kal.setup(prior="Gaussian",parameters={"location":None,"scale":None,"omega":None},
		hyper_parameters={"location":None,"scale":None,"eta":None,"omega":None},parametrization="central")
except SystemExit as e:
	print("  stops with: {0}".format(e))
else:
	raise AssertionError("omega without kappa was accepted")
print("\nTEST 3 passed: wrong inputs stop")

#------------ 4. Initialisation with other variables ------------------------------
old = make("init",{"T_off":None},{"T_off":1.0}).Model
kal = make("init",both,new_zero)
new = kal.Model
file_init = dir_base + "init/test.npz"
for names in [Initialization.variable_names(old),None]:    # None: a file of version <= 2.3
	Initialization.save(file_init,Initialization.state(Initialization.make("advi",old),"advi","{}",variables=names))
	try:
		Initialization.restore(Initialization.load(file_init),new)
	except ValueError as e:
		print("  refused: {0}".format(e))
	else:
		raise AssertionError("an initialisation with other variables was reused")
Initialization.save(file_init,Initialization.state(Initialization.make("advi",new),"advi","{}",
	variables=Initialization.variable_names(new)))
Initialization.restore(Initialization.load(file_init),new)
print("\nTEST 4 passed: initialisations with other variables are refused")

#------------ 5. Same posterior density -------------------------------------------
# T = T(omega,gamma) is linear. With omega, gamma ~ Normal(0,s), s = 1/sqrt(2), and T_off ~ Normal(0,1), the two
# log-densities differ by the constant -6 log(s) = 3 log(2) at every point, whatever the other parameters are.
logp_old,logp_new = old.compile_logp(),new.compile_logp()
point_new = new.initial_point()
# Sources at their observed positions and velocities (the mean for the missing values)
observed = np.array(kal.starting_points["6D::source"],dtype=float)
observed = np.where(np.isfinite(observed),observed,np.nanmean(np.where(np.isfinite(observed),observed,np.nan),axis=0))
rng = np.random.default_rng(1)
diff,logp = [],[]
for i in range(50):
	p_new = {k:np.asarray(v) + 0.05*rng.normal(size=np.shape(v)) for k,v in point_new.items()}
	w,g = HALF*rng.normal(size=3),HALF*rng.normal(size=3)
	p_new["6D::omega"],p_new["6D::gamma"] = w,g
	p_old = {k:v for k,v in p_new.items() if k not in ["6D::omega","6D::gamma"]}
	p_old["6D::T_off"] = np.array([[g[2]-w[2],g[1]+w[1],g[0]-w[0]],    # T_xy, T_xz, T_yz
								   [g[2]+w[2],g[1]-w[1],g[0]+w[0]]])   # T_yx, T_zx, T_zy
	T_i = np.array([[p_new["6D::kappa"][0],g[2]-w[2],g[1]+w[1]],
					[g[2]+w[2],p_new["6D::kappa"][1],g[0]-w[0]],
					[g[1]-w[1],g[0]+w[0],p_new["6D::kappa"][2]]])
	for p in [p_new,p_old]:
		p["6D::source_pos"] = observed[:,:3]
		p["6D::jitter_vel"] = observed[:,3:] - (observed[:,:3]-p_new["6D::loc"][:3]).dot(T_i.T)
	a,b = float(logp_new(p_new)),float(logp_old(p_old))
	assert np.isfinite(a) and np.isfinite(b), "non-finite log-density"
	diff.append(a-b); logp.append(b)
diff,logp = np.array(diff),np.array(logp)
print("  log-density from {0:.4g} to {1:.4g}; difference {2:.6f} to {3:.6f} (expected {4:.6f})".format(
	logp.min(),logp.max(),diff.min(),diff.max(),3*np.log(2)))
# The second term of the tolerance allows for the rounding of the log-density
assert np.all(np.abs(diff-3*np.log(2)) < 1e-6 + 1e-11*np.abs(logp)), "the posterior densities differ"
print("\nTEST 5 passed: same posterior density with omega + gamma and with T_off")

if quick:
	print("\nQuick tests passed (1-5).")
	sys.exit()

#------------ 6. All the combinations ---------------------------------------------
nc = {"parametrization":"non-central"}
cases = {
"constant":          ({},{},False),
"omega":             ({"omega":None},{"omega":None},False),
"gamma":             ({"gamma":None},{"gamma":None},False),
"non-central":       (both,{"omega":nc,"gamma":nc},False),
"mixed":             (both,{"omega":nc,"gamma":None},False),
"omega_fixed":       ({"omega":[0.0,0.0,-0.0119],"gamma":None},{"gamma":None},False),
"age":               (both,{"omega":None,"gamma":None},True),
"age_non-central":   (both,{"omega":nc,"gamma":nc},True),
}
for name,(terms,hyper,age) in ({} if only_old else cases).items():
	print("\n" + 20*"=" + " " + name + " " + 20*"=")
	kal = make(name,terms,hyper,age=age)
	run(kal,prior_predictive=True,prior_iters=600)
	kal.load_trace()
	kal.plot_chains()
	kal.plot_prior_check()
	kal.save_statistics()
	rows = list(table(name,"Cluster_statistics.csv").index)
	assert any(r.startswith("6D::T[") for r in rows) == (len(terms) > 0), "{0}: T in Cluster_statistics.csv".format(name)
	for v in ["omega","gamma"]:
		assert any(r.startswith("6D::"+v+"[") for r in rows) == (v in terms), "{0}: {1}".format(name,v)
		is_nc = hyper.get(v) == nc
		assert ("6D::"+v+"_sigma" in rows) == is_nc, "{0}: {1}_sigma".format(name,v)
	vf = table(name,"Linear_velocity_field_statistics.csv")["mean"]
	for v in ["omega","gamma"]:
		if v not in terms:
			assert np.allclose(vf["|{0}| [m.s-1.pc-1]".format(v)] if "|{0}| [m.s-1.pc-1]".format(v) in vf.index
				else vf["{0}_x [m.s-1.pc-1]".format(v)],0.0,atol=1e-6), "{0}: {1} is not zero".format(name,v)
if not only_old:
	print("\nTEST 6 passed: all the combinations run")

#------------ 7. Chains of version 2.3 --------------------------------------------
kal = make("T_off",{"T_off":None},{"T_off":1.0})
run(kal)
kal.load_trace()
kal.save_statistics()
b = table("T_off","Linear_velocity_field_statistics.csv")
dir_old = dir_base + "old_chains/"
shutil.rmtree(dir_old,ignore_errors=True)
os.makedirs(dir_old)
dt = xarray.open_datatree(dir_base+"T_off/Chains.nc").load()
ds = dt["posterior"].to_dataset().drop_vars("6D::T").rename({"6D::T_off":"6D::omega"})
old = xarray.DataTree.from_dict({"posterior":ds})
old.to_netcdf(dir_old+"Chains.nc")
kal = make("old_chains",both,new_zero,clean=False)
try:
	run(kal)
except RuntimeError as e:
	print("  run() stops with: {0}".format(e))
else:
	raise AssertionError("run() did not stop with chains of version 2.3")
assert os.path.exists(dir_old+"Chains.nc"), "the chains of version 2.3 were set aside"
kal = make("old_chains",{"T_off":None},{"T_off":1.0},clean=False)
kal.load_trace()
kal.save_statistics()
c = table("old_chains","Linear_velocity_field_statistics.csv")
assert np.allclose(c["mean"],b["mean"],rtol=1e-6), "the statistics of the old chains differ"
print("\nTEST 7 passed: chains of version 2.3 are kept and analysed")

print("\nAll checks passed{0}.".format(" (1-5 and 7)" if only_old else ""))
