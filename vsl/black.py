"""Black-76 pricing on a forward (rates set to zero: crypto options are priced off the forward)."""
import numpy as np
from scipy.stats import norm


def call_price(F, K, T, sigma):
    """Undiscounted Black-76 call price. Works with numpy arrays."""
    F, K, T, sigma = map(np.asarray, (F, K, T, sigma))
    s = sigma * np.sqrt(T)
    s = np.maximum(s, 1e-12)
    d1 = (np.log(F / K) + 0.5 * s**2) / s
    d2 = d1 - s
    return F * norm.cdf(d1) - K * norm.cdf(d2)


def put_price(F, K, T, sigma):
    return call_price(F, K, T, sigma) - (np.asarray(F) - np.asarray(K))
