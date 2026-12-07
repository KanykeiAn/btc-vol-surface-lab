"""Risk-neutral density from the surface (Breeden-Litzenberger): q(K) = d^2 C / dK^2.

Returned as a density of the log-return x = ln(S_T / F), so days with different spot levels
are directly comparable.
"""
import numpy as np

from .black import call_price


def log_return_density(surface, T, x_grid):
    """Density of x = ln(S_T/F) on x_grid (uniform), normalised to integrate to 1.

    Also returns the negative mass that was clipped, a quick no-arbitrage quality check.
    """
    x = np.asarray(x_grid, dtype=float)
    K = np.exp(x)                      # forward normalised to 1
    sigma = surface.vol(x, T)
    C = call_price(1.0, K, T, sigma)
    # second derivative in K on a non-uniform grid
    dC = np.gradient(C, K)
    d2C = np.gradient(dC, K)
    q_x = d2C * K                      # change of variables K -> x
    neg_mass = float(-np.trapezoid(np.minimum(q_x, 0.0), x))
    q_x = np.maximum(q_x, 0.0)
    total = np.trapezoid(q_x, x)
    if total <= 0:
        raise ValueError("degenerate density")
    return q_x / total, neg_mass


def moments(q, x):
    m = np.trapezoid(q * x, x)
    var = np.trapezoid(q * (x - m) ** 2, x)
    sd = np.sqrt(var)
    skew = np.trapezoid(q * (x - m) ** 3, x) / sd**3
    kurt = np.trapezoid(q * (x - m) ** 4, x) / sd**4 - 3.0
    return {"mean": m, "sd": sd, "skew": skew, "ex_kurt": kurt}
