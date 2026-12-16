"""Calibration by the simulated method of moments."""
import numpy as np
from scipy import stats

from .model import simulate


def compute_moments(r):
    """[mean, std, skewness, excess kurtosis, ACF r (lag 5), ACF r^2 (lag 5)]."""
    if np.isnan(r).any():
        return np.full(6, np.nan)
    r2 = r**2
    return np.array([np.mean(r), np.std(r), stats.skew(r), stats.kurtosis(r),
                     stats.pearsonr(r[5:], r[:-5])[0],
                     stats.pearsonr(r2[5:], r2[:-5])[0]])


def simulated_moments(theta, N, T=10000):
    """Average moments over N simulations (seeds 1..N, common to every theta)."""
    moments = np.zeros((N, 6))
    for i in range(N):
        moments[i] = compute_moments(np.diff(simulate(theta, T, i + 1)))
    return np.mean(moments, axis=0)


def gmm_distance(theta, c_data, W, N, T=10000):
    """Weighted squared distance between simulated and data moments."""
    c_simu = simulated_moments(theta, N, T)
    if np.isnan(c_simu).any():
        return 1e10
    diff = c_simu - c_data
    return diff @ W @ diff


def moment_covariance(theta, M, first_seed, T=10000):
    """Covariance matrix of the moments over M simulations."""
    moments = np.zeros((M, 6))
    for i in range(M):
        moments[i] = compute_moments(np.diff(simulate(theta, T, first_seed + i)))
    return np.cov(moments.T)
