"""Synthetic market used ONLY to test the pipeline end to end without internet access.

Results on synthetic data prove the code runs; they say nothing about real BTC options.
Design: volatility follows a mean-reverting log process with occasional shocks. On a shock
the option market reprices the *shape* of the distribution at once (skew and vol-of-vol jump),
while the ATM level adjusts only partly. This gives the W2 signal something to find, so the
backtest machinery can be checked.
"""
import numpy as np
import pandas as pd

from ..sabr import hagan_vol

EXPIRIES_DAYS = [7, 14, 30, 60, 90, 180]


def generate(n_days=600, seed=7, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")

    log_sig = np.empty(n_days)
    shock = np.zeros(n_days)
    log_sig[0] = np.log(0.55)
    s = 0.0
    for t in range(1, n_days):
        hit = rng.random() < 0.03
        s = 0.92 * s + (1.0 if hit else 0.0)
        shock[t] = s
        log_sig[t] = (log_sig[t - 1] + 0.05 * (np.log(0.55) - log_sig[t - 1])
                      + 0.04 * rng.standard_normal())
    true_vol = np.exp(log_sig) * (1 + 0.6 * shock)        # vol that returns will realise

    r = true_vol / np.sqrt(365) * rng.standard_t(5, n_days) / np.sqrt(5 / 3)
    closes = pd.Series(40000 * np.exp(np.cumsum(r)), index=dates, name="close")

    rows = []
    for i, d in enumerate(dates):
        F = closes.iloc[i]
        atm = np.exp(log_sig[i]) * (1 + 0.25 * shock[i]) + 0.02   # under-reacts to shocks
        rho = -0.10 - 0.35 * min(shock[i], 1.0)
        nu = 0.9 + 2.0 * min(shock[i], 1.0)
        for e in EXPIRIES_DAYS:
            T = e / 365
            sd = atm * np.sqrt(T)
            k = np.linspace(-2.2 * sd, 2.2 * sd, 15)
            K = F * np.exp(k)
            iv = hagan_vol(F, K, T, atm, 1.0, rho, nu) + 0.004 * rng.standard_normal(len(K))
            for Kj, ivj in zip(K, iv):
                rows.append((d, T, F, Kj, "C" if Kj >= F else "P", ivj, 1.0))
    quotes = pd.DataFrame(rows, columns=["date", "T", "F", "K", "cp", "iv", "volume"])
    return quotes, closes
