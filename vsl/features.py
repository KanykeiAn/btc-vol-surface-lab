"""Daily pipeline: quotes -> SABR surface -> 30-day risk-neutral density -> W2 signal."""
import numpy as np
import pandas as pd

from .density import log_return_density, moments
from .surface import Surface
from .svi import calibrate_svi, svi_total_var
from .wasserstein import w2_decomposition

X_GRID = np.linspace(-1.5, 1.5, 1501)   # log-return grid for densities
K_CHECK = np.linspace(-0.6, 0.6, 121)   # log-moneyness grid for arbitrage checks


def daily_features(quotes, horizon_days=30, beta=1.0, verbose=False):
    """Returns (features DataFrame indexed by date, dict date -> density, dict date -> Surface)."""
    T_star = horizon_days / 365.0
    feats, dens, surfs = [], {}, {}
    for date, q in quotes.groupby("date"):
        try:
            surf = Surface.fit(q, beta=beta)
            if len(surf.slices) < 2:
                continue
            dens_x, neg = log_return_density(surf, T_star, X_GRID)
        except (ValueError, FloatingPointError):
            continue
        m = moments(dens_x, X_GRID)
        svi_rmse, svi_bad = [], []
        for s in surf.slices:                              # same slices, second model
            qs = q[np.isclose(q["T"], s.T)].sort_values("K")
            kk = np.log(qs["K"].values / s.F)
            p, rmse = calibrate_svi(kk, qs["iv"].values, s.T)
            svi_rmse.append(rmse)
            w = svi_total_var(K_CHECK, *p)
            svi_bad.append(np.mean(Surface.butterfly_g(np.maximum(w, 1e-10), K_CHECK) < -1e-8))
        feats.append({
            "date": pd.Timestamp(date),
            "atm_iv": float(surf.vol(np.array([0.0]), T_star)[0]),
            "atm_iv_7d": float(surf.vol(np.array([0.0]), 7 / 365)[0]),
            "rn_sd": m["sd"] / np.sqrt(T_star),          # annualised
            "rn_skew": m["skew"], "rn_kurt": m["ex_kurt"],
            "fit_rmse": float(np.mean([s.rmse for s in surf.slices])),
            "svi_rmse": float(np.mean(svi_rmse)),
            "svi_butterfly_viol": float(np.mean(svi_bad)),
            "n_expiries": len(surf.slices),
            "neg_density_mass": neg,
            "calendar_viol": surf.calendar_violations(K_CHECK),
            "butterfly_viol": surf.butterfly_violations(K_CHECK),
        })
        dens[pd.Timestamp(date)] = dens_x
        surfs[pd.Timestamp(date)] = surf
        if verbose and len(feats) % 50 == 0:
            print(f"  fitted {len(feats)} days")
    f = pd.DataFrame(feats).set_index("date").sort_index()

    # W2 distance between today's and yesterday's (and 5 days ago) implied distributions
    dates = list(f.index)
    for lag, col in ((1, "w2_1d"), (5, "w2_5d")):
        vals = [np.nan] * len(dates)
        parts = {"loc": [np.nan] * len(dates), "scale": [np.nan] * len(dates), "shape": [np.nan] * len(dates)}
        for i in range(lag, len(dates)):
            d = w2_decomposition(dens[dates[i - lag]], dens[dates[i]], X_GRID)
            vals[i] = d["w2"]
            if lag == 1:
                parts["loc"][i], parts["scale"][i], parts["shape"][i] = d["location"], d["scale"], d["shape"]
        f[col] = vals
        if lag == 1:
            f["w2_loc"], f["w2_scale"], f["w2_shape"] = parts["loc"], parts["scale"], parts["shape"]
    return f, dens, surfs
