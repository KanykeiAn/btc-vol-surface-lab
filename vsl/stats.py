"""Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

When N strategy variants are tried, the best Sharpe is biased upward. The DSR is the
probability that the true Sharpe of the selected strategy exceeds the Sharpe one would
expect from the best of N skill-less trials, correcting for skew, fat tails and sample size.
All Sharpe ratios here are per period (not annualised).
"""
import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649


def expected_max_sharpe(trial_sharpes):
    """Expected maximum Sharpe of N trials with zero true skill."""
    sr = np.asarray(trial_sharpes, dtype=float)
    n = len(sr)
    if n < 2:
        return 0.0
    sd = np.std(sr, ddof=1)
    return sd * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e)))


def deflated_sharpe(returns, trial_sharpes):
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    t = len(r)
    sr = r.mean() / r.std(ddof=1)
    sr0 = expected_max_sharpe(trial_sharpes)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(norm.cdf((sr - sr0) * np.sqrt(t - 1) / denom)), float(sr), float(sr0)
