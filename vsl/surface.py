"""Implied-volatility surface built from per-expiry SABR slices.

Coordinates: log-moneyness k = ln(K / F) and time to expiry T (years).
Total implied variance w(k, T) = sigma(k, T)^2 * T is interpolated linearly in T at fixed k,
which keeps the surface free of calendar arbitrage whenever the fitted slices are.
"""
from dataclasses import dataclass, field

import numpy as np

from .sabr import SABRParams, calibrate, hagan_vol


@dataclass
class Slice:
    T: float
    F: float
    params: SABRParams
    rmse: float
    n_quotes: int

    def vol(self, k):
        K = self.F * np.exp(np.asarray(k, dtype=float))
        p = self.params
        return hagan_vol(self.F, K, self.T, p.alpha, p.beta, p.rho, p.nu)

    def total_var(self, k):
        return self.vol(k) ** 2 * self.T


@dataclass
class Surface:
    slices: list = field(default_factory=list)  # sorted by T

    @classmethod
    def fit(cls, quotes, beta=1.0, min_quotes=5, engine="auto"):
        """quotes: DataFrame with columns T, F, K, iv (decimal) for ONE date.
        engine: 'cpp' (C++ Levenberg-Marquardt), 'python' (SciPy), or 'auto' (C++ if built)."""
        from . import sabr_cpp
        use_cpp = engine == "cpp" or (engine == "auto" and sabr_cpp.available())
        groups = []
        for T, grp in quotes.groupby("T"):
            if len(grp) < min_quotes:
                continue
            grp = grp.sort_values("K")
            groups.append((float(grp["F"].median()), float(T), grp["K"].values, grp["iv"].values))
        if use_cpp:
            fits = sabr_cpp.calibrate_batch(groups, beta=beta)
        else:
            fits = [calibrate(F, K, T, v, beta=beta) for F, T, K, v in groups]
        slices = [Slice(T, F, p, rmse, len(K)) for (F, T, K, _), (p, rmse) in zip(groups, fits)]
        slices.sort(key=lambda s: s.T)
        return cls(slices)

    def total_var(self, k, T):
        k = np.asarray(k, dtype=float)
        Ts = np.array([s.T for s in self.slices])
        if len(Ts) == 0:
            raise ValueError("empty surface")
        if T <= Ts[0]:
            return self.slices[0].total_var(k) * T / Ts[0]
        if T >= Ts[-1]:
            return self.slices[-1].vol(k) ** 2 * T
        j = np.searchsorted(Ts, T)
        s0, s1 = self.slices[j - 1], self.slices[j]
        a = (T - s0.T) / (s1.T - s0.T)
        return (1 - a) * s0.total_var(k) + a * s1.total_var(k)

    def vol(self, k, T):
        return np.sqrt(np.maximum(self.total_var(k, T), 0.0) / T)

    # ---------- static-arbitrage diagnostics ----------
    def calendar_violations(self, k_grid):
        """Share of (k, adjacent-expiry) pairs where total variance decreases with T."""
        if len(self.slices) < 2:
            return 0.0
        W = np.array([s.total_var(k_grid) for s in self.slices])
        return float(np.mean(np.diff(W, axis=0) < -1e-10))

    @staticmethod
    def butterfly_g(w, k):
        """Gatheral's density condition g(k) >= 0 for one slice of total variance w(k)."""
        dk = k[1] - k[0]
        w1 = np.gradient(w, dk)
        w2 = np.gradient(w1, dk)
        return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2

    def butterfly_violations(self, k_grid):
        bad = [np.mean(self.butterfly_g(s.total_var(k_grid), k_grid) < -1e-8) for s in self.slices]
        return float(np.mean(bad)) if bad else 0.0
