"""SABR model: Hagan et al. (2002) lognormal implied-vol approximation and per-expiry calibration.

dF = alpha * F^beta * dW1,  d(alpha) = nu * alpha * dW2,  d<W1, W2> = rho dt
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu: float


def hagan_vol(F, K, T, alpha, beta, rho, nu):
    """Hagan lognormal implied volatility. F scalar, K array-like."""
    K = np.asarray(K, dtype=float)
    F = float(F)
    eps = 1e-7
    one_b = 1.0 - beta
    fk = F * K
    log_fk = np.log(F / K)
    fk_pow = fk ** (one_b / 2.0)

    z = (nu / alpha) * fk_pow * log_fk
    sqrt_term = np.sqrt(1.0 - 2.0 * rho * z + z * z)
    x_z = np.log((sqrt_term + z - rho) / (1.0 - rho))
    # z / x(z) -> 1 as z -> 0 (at the money)
    zx = np.where(np.abs(z) < eps, 1.0, z / np.where(np.abs(x_z) < eps, 1.0, x_z))

    denom = fk_pow * (1.0 + one_b**2 / 24.0 * log_fk**2 + one_b**4 / 1920.0 * log_fk**4)
    correction = 1.0 + T * (
        one_b**2 / 24.0 * alpha**2 / fk ** one_b
        + rho * beta * nu * alpha / (4.0 * fk_pow)
        + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    )
    return alpha / denom * zx * correction


def calibrate(F, K, T, market_vols, beta=1.0, weights=None):
    """Fit (alpha, rho, nu) for one expiry with beta fixed. Returns (SABRParams, rmse in vol points)."""
    K = np.asarray(K, dtype=float)
    v = np.asarray(market_vols, dtype=float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)

    atm_vol = float(np.interp(0.0, np.log(K / F), v)) if len(K) > 1 else float(v[0])
    alpha0 = atm_vol * F ** (1.0 - beta)

    def resid(p):
        a, r, n = p
        return np.sqrt(w) * (hagan_vol(F, K, T, a, beta, r, n) - v)

    x0 = [alpha0, -0.1, 1.0]
    lb = [1e-6, -0.999, 1e-4]
    ub = [10.0 * max(alpha0, 1e-3), 0.999, 20.0]
    sol = least_squares(resid, x0, bounds=(lb, ub), method="trf")
    a, r, n = sol.x
    fitted = hagan_vol(F, K, T, a, beta, r, n)
    rmse = float(np.sqrt(np.mean((fitted - v) ** 2)))
    return SABRParams(a, beta, r, n), rmse
