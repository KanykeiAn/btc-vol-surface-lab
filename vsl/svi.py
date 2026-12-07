"""Raw SVI (Gatheral 2004) per expiry, as a second surface model to compare with SABR.

Total implied variance:  w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )
Constraints used in the fit: b >= 0, |rho| < 1, sigma > 0, and a + b*sigma*sqrt(1 - rho^2) >= 0
(non-negative variance). Butterfly arbitrage is checked afterwards with Gatheral's g(k).
"""
import numpy as np
from scipy.optimize import least_squares


def svi_total_var(k, a, b, rho, m, sigma):
    k = np.asarray(k, dtype=float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def calibrate_svi(k, iv, T):
    """Fit raw SVI to one slice. Returns (params tuple, rmse in implied-vol units)."""
    k = np.asarray(k, dtype=float)
    w_mkt = np.asarray(iv, dtype=float) ** 2 * T
    atm_w = float(np.interp(0.0, k, w_mkt))

    def resid(p):
        a, b, rho, m, sig = p
        w = svi_total_var(k, a, b, rho, m, sig)
        min_w = a + b * sig * np.sqrt(1 - rho ** 2)
        penalty = 10.0 * min(min_w, 0.0)                 # keep variance non-negative
        return np.append(np.sqrt(np.maximum(w, 1e-12) / T) - iv, penalty)

    x0 = [0.5 * atm_w, 0.1, -0.2, 0.0, 0.1]
    lb = [-1.0, 0.0, -0.999, -1.0, 1e-4]
    ub = [2.0, 5.0, 0.999, 1.0, 2.0]
    sol = least_squares(resid, x0, bounds=(lb, ub), method="trf")
    p = tuple(sol.x)
    fitted = np.sqrt(np.maximum(svi_total_var(k, *p), 1e-12) / T)
    return p, float(np.sqrt(np.mean((fitted - iv) ** 2)))
