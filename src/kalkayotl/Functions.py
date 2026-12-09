import sys
import numpy as np
import scipy.stats as st

def my_mode(sample):
	"""Mode of a sample, from a Gaussian kernel density estimate.

	Parameters
	----------
	sample : ndarray
	    Sample values (flattened).

	Returns
	-------
	float
	    Position of the maximum of the density on a grid of 1000 points between
	    the minimum and maximum of the sample; NaN if the estimate fails.
	"""
	mins,maxs = np.min(sample),np.max(sample)
	x         = np.linspace(mins,maxs,num=1000)
	try:
		gkde      = st.gaussian_kde(sample.flatten())
		ctr       = x[np.argmax(gkde(x))]
	except:
		ctr = np.nan 
	return ctr

def get_principal(sigma,idx):
	"""Semi-axes and orientation of the ellipse of a 2D covariance.

	Parameters
	----------
	sigma : ndarray, shape (D, D)
	    Covariance matrix.
	idx : sequence of two int
	    Indices of the two coordinates.

	Returns
	-------
	width, height : float
	    Square roots of the larger and smaller eigenvalues of the 2x2 covariance
	    (the 1-sigma semi-axes).
	angle : float
	    Orientation of the major axis, in degrees.
	"""
	sd_x   = np.sqrt(sigma[idx[0],idx[0]])
	sd_y   = np.sqrt(sigma[idx[1],idx[1]])
	rho_xy = sigma[idx[0],idx[1]]/(sd_x*sd_y)


	# Author: Jake VanderPlas
	# License: BSD
	#----------------------------------------
	level = 1.0 
	sigma_xy2 = rho_xy * sd_x * sd_y

	alpha = 0.5 * np.arctan2(2 * sigma_xy2,(sd_x ** 2 - sd_y ** 2))
	tmp1  = 0.5 * (sd_x ** 2 + sd_y ** 2)
	tmp2  = np.sqrt(0.25 * (sd_x ** 2 - sd_y ** 2) ** 2 + sigma_xy2 ** 2)

	return level*np.sqrt(tmp1 + tmp2), level*np.sqrt(np.abs(tmp1 - tmp2)), alpha* 180. / np.pi


def AngularSeparation(a):

	"""Matrix of angular separations between sources.

	Parameters
	----------
	a : ndarray, shape (N, 2)
	    Right ascensions and declinations, in degrees.

	Returns
	-------
	ndarray, shape (N, N)
	    Angular separations in degrees (zero on the diagonal).
	"""
	ra  = np.deg2rad(a[:,0])
	dec = np.deg2rad(a[:,1])

	N   = len(ra)

	A = np.zeros((N,N))

	for i in range(N):
		for j in range(i+1,N):
			A[i,j] = np.degrees(np.arccos(np.sin(dec[i])*np.sin(dec[j]) + np.cos(dec[i])*np.cos(dec[j])*np.cos(ra[i] - ra[j])))

	A = A + A.T

	return A

def circmean_deg(x):
	"""Circular mean of angles in degrees.

	Parameters
	----------
	x : array_like
	    Angles in degrees.

	Returns
	-------
	float
	    Mean angle in degrees, in (-180, 180].
	"""
	r = np.deg2rad(np.asarray(x,dtype=float))
	return np.rad2deg(np.arctan2(np.mean(np.sin(r)),np.mean(np.cos(r))))

#------ The covariance functions now live in Gaia.py (kept here for backward compatibility) ----
from kalkayotl.Gaia import CovariancePM,CovarianceParallax


if __name__ == "__main__":
	"""
	Test the correlation functions
	"""
	import matplotlib.pyplot as plt
	from matplotlib.backends.backend_pdf import PdfPages

	file_plot = "./Angular_correlations.pdf"

	theta = np.linspace(0,6,1000)

	X_l   = CovariancePM(theta,case="Lindegren+2018")
	X_v   = CovariancePM(theta,case="Vasiliev+2019")
	X_e   = CovariancePM(theta,case="Lindegren+2020")

	Y_l   = CovarianceParallax(theta,case="Lindegren+2018")
	Y_v   = CovarianceParallax(theta,case="Vasiliev+2019")
	Y_e   = CovarianceParallax(theta,case="Lindegren+2020")

	pdf = PdfPages(filename=file_plot)
	plt.figure(0)
	plt.suptitle("Covariance of proper motions")
	plt.plot(theta,X_l,label="Lindegren+2018")
	plt.plot(theta,X_v,label="Vasiliev+2019")
	plt.plot(theta,X_e,label="Lindegren+2020")
	plt.xlabel("Angular separation [deg]")
	plt.ylabel("Covariance [(mas/yr)^2]")
	plt.legend()
	pdf.savefig(bbox_inches='tight')
	plt.close(0)

	plt.figure(0)
	plt.suptitle("Covariance of parallax")
	plt.plot(theta,Y_l,label="Lindegren+2018")
	plt.plot(theta,Y_v,label="Vasiliev+2019")
	plt.plot(theta,Y_e,label="Lindegren+2020")
	plt.xlabel("Angular separation [deg]")
	plt.ylabel("Covariance [mas^2]")
	plt.legend()
	pdf.savefig(bbox_inches='tight')
	plt.close(0)
	pdf.close()





