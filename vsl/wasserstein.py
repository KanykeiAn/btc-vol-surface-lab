"""2-Wasserstein distance and the W2 geodesic between 1-D densities.

In one dimension optimal transport is monotone, so with quantile functions Q0, Q1:
    W2^2 = int_0^1 (Q0(u) - Q1(u))^2 du
and the displacement-interpolation geodesic is Q_t = (1 - t) Q0 + t Q1.
"""
import numpy as np

U_GRID = np.linspace(0.0005, 0.9995, 2000)


def quantiles(q, x, u=U_GRID):
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(x))])
    cdf /= cdf[-1]
    # strictly increasing cdf for interpolation
    cdf, idx = np.unique(cdf, return_index=True)
    return np.interp(u, cdf, x[idx])


def w2(q0, q1, x, u=U_GRID):
    Q0, Q1 = quantiles(q0, x, u), quantiles(q1, x, u)
    return float(np.sqrt(np.trapezoid((Q0 - Q1) ** 2, u)))


def w2_decomposition(q0, q1, x, u=U_GRID):
    """Split W2^2 into location (mean shift), scale (sd change) and shape parts."""
    Q0, Q1 = quantiles(q0, x, u), quantiles(q1, x, u)
    m0, m1 = Q0.mean(), Q1.mean()
    s0, s1 = Q0.std(), Q1.std()
    total = np.trapezoid((Q0 - Q1) ** 2, u)
    loc = (m0 - m1) ** 2
    scale = (s0 - s1) ** 2
    return {"w2": float(np.sqrt(total)), "location": float(loc), "scale": float(scale),
            "shape": float(max(total - loc - scale, 0.0))}


def geodesic_quantiles(q0, q1, x, t, u=U_GRID):
    """Quantile function of the point at time t on the W2 geodesic from q0 to q1."""
    return (1 - t) * quantiles(q0, x, u) + t * quantiles(q1, x, u)
