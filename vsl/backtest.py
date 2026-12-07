"""Walk-forward tests with no look-ahead.

1. Forecast: do the W2 signal and/or news features (5-minute jumps, known within 30 minutes,
   plus scheduled FOMC/CPI days) improve a HAR + implied-vol forecast of next-week realised vol?
2. Strategy: a short-variance (volatility-risk-premium) trade, held h days, non-overlapping,
   with and without a W2 filter that steps aside after large distribution shifts.
   P&L is a variance-swap proxy, not a traded option book (see README).
"""
import numpy as np
import pandas as pd


def closes_to_rvar(closes):
    """Daily realised variance from daily closes (squared log return). Noisy fallback."""
    return np.log(closes.sort_index()).diff().pow(2).dropna().rename("rvar")


def realised_vol(rvar, window, forward=False):
    """Annualised realised vol over `window` days from a daily realised-variance series.
    The index is made calendar-daily first, so a missing day cannot stretch the window."""
    rvar = rvar.sort_index().asfreq("D")
    rv = np.sqrt(rvar.rolling(window, min_periods=window).sum() * 365 / window)
    return rv.shift(-window) if forward else rv


def build_panel(feats, rvar, h=7):
    """rvar: one of
      * DataFrame from intraday.daily_intraday_features (5-minute data: rvar + news features),
      * Series of daily realised variance,
      * Series of daily closes named 'close' (noisy daily-return fallback)."""
    news = None
    if isinstance(rvar, pd.DataFrame):
        news = rvar.drop(columns=["rvar", "bvar"], errors="ignore")
        rvar = rvar["rvar"]
    elif rvar.name == "close":
        rvar = closes_to_rvar(rvar)
    df = feats.join(pd.DataFrame({
        "rv_1": realised_vol(rvar, 1), "rv_7": realised_vol(rvar, 7), "rv_30": realised_vol(rvar, 30),
        "rv_fwd": realised_vol(rvar, h, forward=True)}), how="inner")
    df["log_w2"] = np.log(df["w2_1d"] + 1e-6)
    df["log_w2_5d"] = np.log(df["w2_5d"] + 1e-6)
    if news is not None:
        from .events import event_features
        df = df.join(news, how="left").join(event_features(df.index, h), how="left")
        # news intensity over the last 3 days, known by 23:30 UTC of day t
        df["jumps_3d"] = df["n_jumps"].rolling(3, min_periods=1).sum()
    return df


BASE = ["log_rv_1", "log_rv_7", "log_rv_30", "log_atm_iv"]          # HAR + implied vol
W2 = ["log_w2", "log_w2_5d"]
NEWS = ["jump_share", "log1p_jumps_3d", "max_abs_z", "late_move", "fomc_next", "cpi_next"]
MODELS = {"base": BASE, "w2": BASE + W2, "news": BASE + NEWS, "all": BASE + W2 + NEWS}


def _design(df):
    X = pd.DataFrame(index=df.index)
    X["log_rv_1"] = np.log(df["rv_1"].clip(lower=0.02))
    X["log_rv_7"] = np.log(df["rv_7"])
    X["log_rv_30"] = np.log(df["rv_30"])
    X["log_atm_iv"] = np.log(df["atm_iv"])
    X["log_w2"] = df["log_w2"]
    X["log_w2_5d"] = df["log_w2_5d"]
    if "n_jumps" in df:
        X["jump_share"] = df["jump_share"]
        X["log1p_jumps_3d"] = np.log1p(df["jumps_3d"])
        X["max_abs_z"] = df["max_abs_z"].clip(upper=15)
        X["late_move"] = df["late_move"].clip(upper=5)
        X["fomc_next"] = df["fomc_next"]
        X["cpi_next"] = df["cpi_next"]
    X.insert(0, "const", 1.0)
    return X


def walk_forward(df, h=7, min_train=120):
    """Expanding-window OLS on log forward RV, one model per feature set. At date t only rows
    s <= t - h are used, because the target of row s is only known h days later."""
    X = _design(df)
    models = {k: v for k, v in MODELS.items() if all(c in X for c in v)}
    needed = sorted({c for v in models.values() for c in v})
    ok = X[needed].notna().all(axis=1)
    d, X = df[ok], X[ok]
    y = np.log(d["rv_fwd"])
    preds = {k: [] for k in ["mean", *models]}
    idx, dates = [], d.index
    for i, t in enumerate(dates):
        train = (dates <= t - pd.Timedelta(days=h)) & y.notna().values
        if train.sum() < min_train or np.isnan(y.iloc[i]):
            continue
        yt = y[train].values
        for name, cols in models.items():
            A = X.loc[train, ["const", *cols]].values
            beta, *_ = np.linalg.lstsq(A, yt, rcond=None)
            preds[name].append(float(X.iloc[i][["const", *cols]].values @ beta))
        preds["mean"].append(float(yt.mean()))
        idx.append(t)
    out = pd.DataFrame(preds, index=idx)
    out["actual"] = y.loc[idx]
    return out


def forecast_report(pred, h=7):
    """Out-of-sample R^2 of each model vs the training mean, and Diebold-Mariano t-stats
    (Newey-West, h-1 lags) for 'model beats base'."""
    models = [c for c in pred.columns if c not in ("actual", "mean")]
    err = {k: pred["actual"] - pred[k] for k in ["mean", *models]}
    mse = {k: float(np.mean(e ** 2)) for k, e in err.items()}
    rep = {"n_oos": len(pred)}
    for m in models:
        rep[f"oos_r2_{m}"] = 1 - mse[m] / mse["mean"]
    for m in models:
        if m == "base":
            continue
        ld = (err["base"] ** 2 - err[m] ** 2).values
        rep[f"dm_t_{m}_vs_base"] = float(np.mean(ld) / np.sqrt(_nw_var(ld, h - 1) / len(ld)))
    return rep


def _nw_var(x, lags):
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    s = np.sum(x * x) / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * np.sum(x[L:] * x[:-L]) / n
    return s


def vrp_strategy(df, h=7, cost_vol_pts=1.0, quantile=0.8, lookback=90):
    """Short variance every h days, struck at the implied vol of the same horizon.
    P&L in variance points (vol^2 * 100^2) per holding period."""
    iv_col = "atm_iv_7d" if "atm_iv_7d" in df and h <= 10 else "atm_iv"
    d = df.dropna(subset=[iv_col, "rv_fwd", "w2_1d"]).copy()
    d = d.iloc[::h]                                    # non-overlapping holding periods
    iv = d[iv_col]
    var_pnl = (iv ** 2 - d["rv_fwd"] ** 2) * h / 365 * 1e4
    cost = 2 * iv * (cost_vol_pts / 100) * h / 365 * 1e4
    always = var_pnl - cost
    # threshold from PAST signal values only
    thr = d["w2_1d"].rolling(lookback // h, min_periods=8).quantile(quantile).shift(1)
    on = (d["w2_1d"] <= thr).astype(float)
    filtered = on * always
    res = pd.DataFrame({"always_short": always, "w2_filtered": filtered, "in_market": on})
    return res.dropna()


def perf(pnl, h=7):
    pnl = pd.Series(pnl).dropna()
    ann = 365 / h
    sharpe = pnl.mean() / pnl.std() * np.sqrt(ann) if pnl.std() > 0 else np.nan
    eq = pnl.cumsum()
    dd = (eq - eq.cummax()).min()
    return {"sharpe": float(sharpe), "mean_pnl": float(pnl.mean()), "hit_rate": float((pnl > 0).mean()),
            "max_drawdown": float(dd), "worst_period": float(pnl.min()), "n_periods": int(len(pnl))}


def variance_pnl(df, h=7, cost_vol_pts=1.0):
    """Non-overlapping h-day periods: P&L of LONG variance (+1) and its cost, in variance points."""
    iv_col = "atm_iv_7d" if "atm_iv_7d" in df and h <= 10 else "atm_iv"
    d = df.dropna(subset=[iv_col, "rv_fwd"]).iloc[::h]
    iv = d[iv_col]
    gross = (d["rv_fwd"] ** 2 - iv ** 2) * h / 365 * 1e4
    cost = 2 * iv * (cost_vol_pts / 100) * h / 365 * 1e4
    return d, iv, gross, cost


def all_trials(panel, pred, h=7):
    """Every strategy variant tried during the research, evaluated on the same periods.
    Returns {name: per-period P&L Series}. Used for the deflated Sharpe ratio."""
    joined = panel.join(pred.drop(columns=["actual", "mean"]), how="inner")
    d, iv, gross, cost = variance_pnl(joined, h)
    trials = {"short_always": -gross - cost, "long_always": gross - cost}
    filt = vrp_strategy(panel, h=h)
    trials["short_w2_filter"] = filt["w2_filtered"]
    for model in ("base", "w2"):
        if model not in d:
            continue
        fc = np.exp(d[model])
        for m in (0, 1, 2, 3, 5):
            pos = np.where(fc > iv + m / 100, 1, np.where(fc < iv - m / 100, -1, 0))
            trials[f"forecast_{model}_m{m}"] = pd.Series(pos * gross - np.abs(pos) * cost, index=d.index)
    return trials


def multiple_testing_report(trials, h=7):
    from .stats import deflated_sharpe
    sr = {k: v.mean() / v.std(ddof=1) for k, v in trials.items() if v.std(ddof=1) > 0}
    best = max(sr, key=sr.get)
    dsr, sr_best, sr0 = deflated_sharpe(trials[best].values, list(sr.values()))
    ann = np.sqrt(365 / h)
    return {"n_trials": len(sr), "best_trial": best, "best_sharpe_ann": float(sr_best * ann),
            "expected_max_sharpe_ann_if_no_skill": float(sr0 * ann), "deflated_sharpe_prob": dsr,
            "all_sharpes_ann": {k: round(float(v * ann), 2) for k, v in sorted(sr.items(), key=lambda x: -x[1])}}
