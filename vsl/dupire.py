"""Dupire local volatility from the implied surface, in Gatheral's total-variance form:

    sigma_loc^2(k, T) = (dw/dT) / [ 1 - (k/w) dw/dk + 1/4 (-1/4 - 1/w + k^2/w^2) (dw/dk)^2 + 1/2 d2w/dk2 ]

with w(k, T) the total implied variance and k = ln(K/F).
"""
import numpy as np


def local_vol_grid(surface, k_grid, T_grid):
    k = np.asarray(k_grid, dtype=float)
    T = np.asarray(T_grid, dtype=float)
    W = np.array([surface.total_var(k, t) for t in T])        # shape (nT, nk)
    dk = k[1] - k[0]
    w_k = np.gradient(W, dk, axis=1)
    w_kk = np.gradient(w_k, dk, axis=1)
    w_T = np.gradient(W, T, axis=0)

    denom = (1 - k / W * w_k
             + 0.25 * (-0.25 - 1 / W + k**2 / W**2) * w_k**2
             + 0.5 * w_kk)
    lv2 = w_T / denom
    lv = np.sqrt(np.where((lv2 > 0) & (denom > 0), lv2, np.nan))
    return lv  # NaN marks points where the surface implies arbitrage
