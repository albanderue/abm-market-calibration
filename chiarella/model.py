"""Model dynamics.

Parameter vector: theta = [lambda, sigma_n, kappa, beta, gamma, alpha].
"""
import numpy as np
from numba import njit


@njit
def simulate(theta, T, seed):
    """Simulate T log-prices. If the path diverges, the rest of it is NaN."""
    np.random.seed(seed)
    lamb, sigma, k, beta, gamma, alpha = theta
    noise = np.random.normal(0, sigma, T)
    p, v, m = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(2, T):
        p[t] = (p[t-1]
                + k*((v[t-1] - p[t-1])**3 - (v[t-2] - p[t-2])**3)
                + beta*(np.tanh(gamma*m[t-1]) - np.tanh(gamma*m[t-2]))
                + noise[t])
        if not np.isfinite(p[t]) or abs(p[t]) > 1e10:
            p[t:] = np.nan
            return p
        v[t] = (1 - lamb)*v[t-1] + lamb*p[t]
        m[t] = (1 - alpha)*m[t-1] + alpha*(p[t] - p[t-1])
    return p


@njit
def predict_returns(params5, p):
    """One-step-ahead predicted returns from observed prices.

    params5 = [lambda, kappa, beta, gamma, alpha]. Element t of the result
    predicts p[t] - p[t-1] using prices up to day t-1 only.
    """
    lamb, k, beta, gamma, alpha = params5
    T = len(p)
    v = np.zeros(T)
    m = np.zeros(T)
    r_pred = np.zeros(T)

    for t in range(1, T):
        v[t] = (1 - lamb)*v[t-1] + lamb*p[t]
        m[t] = (1 - alpha)*m[t-1] + alpha*(p[t] - p[t-1])

    for t in range(2, T):
        r_pred[t] = (k*((v[t-1] - p[t-1])**3 - (v[t-2] - p[t-2])**3)
                     + beta*(np.tanh(gamma*m[t-1]) - np.tanh(gamma*m[t-2])))

    return r_pred


def path_cost(params5, p, burn_in):
    """Mean squared one-step prediction error after the burn-in period."""
    T = len(p)
    true_return = np.diff(p)
    pred_return = predict_returns(params5, p)
    cost = (1/(T - burn_in))*np.sum((true_return[burn_in-1:] - pred_return[burn_in:])**2)
    if not np.isfinite(cost):
        return 1e10
    return cost
