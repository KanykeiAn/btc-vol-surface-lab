"""End-to-end run.

  python scripts/run.py --source synthetic                          # offline demo
  python scripts/run.py --source deribit                 # all free history (from 2024-11-21)
  python scripts/run.py --source cached                  # re-run analysis on downloaded data
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsl import plots  # noqa: E402
from vsl.backtest import (all_trials, build_panel, forecast_report, multiple_testing_report,  # noqa: E402
                          perf, vrp_strategy, walk_forward)
from vsl.features import daily_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "deribit", "cached"], default="synthetic")
    ap.add_argument("--start", default="2024-11-21")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--window-hours", type=int, default=6,
                    help="use trades from the last N hours of each UTC day (24 = whole day)")
    ap.add_argument("--workers", type=int, default=4, help="days downloaded in parallel")
    ap.add_argument("--keep-raw", action="store_true", help="also save raw trades (large)")
    ap.add_argument("--rv", choices=["5m", "1h", "daily"], default="5m",
                    help="price data for realised vol: 5-minute (with news features), hourly, or daily closes")
    ap.add_argument("--horizon", type=int, default=7, help="forecast / holding period in days")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out) / a.source
    out.mkdir(parents=True, exist_ok=True)

    if a.source == "synthetic":
        from vsl.data.synthetic import generate
        quotes, closes = generate()
    elif a.source == "deribit":
        from vsl.data.deribit import download
        quotes, _ = download(pd.Timestamp(a.start), pd.Timestamp(a.end),
                             window_hours=a.window_hours, workers=a.workers, keep_raw=a.keep_raw)
    else:
        quotes = pd.read_csv("data/quotes.csv.gz", parse_dates=["date"])
    if a.source != "synthetic":
        lo, hi = quotes["date"].min(), quotes["date"].max()
        if a.rv == "daily":
            closes = pd.read_csv("data/closes.csv", index_col=0, parse_dates=True).iloc[:, 0].rename("close")
        elif a.rv == "1h":
            from vsl.data.deribit import ensure_realised_variance
            closes = ensure_realised_variance(lo, hi)
        else:
            from vsl.data.deribit import ensure_intraday
            closes = ensure_intraday(lo, hi)

    print(f"{quotes['date'].nunique()} days, {len(quotes)} quotes "
          f"({quotes['date'].min():%Y-%m-%d} .. {quotes['date'].max():%Y-%m-%d})")
    feats, dens, surfs = daily_features(quotes, verbose=True)
    feats.to_csv(out / "features.csv")

    panel = build_panel(feats, closes, h=a.horizon)
    pred = walk_forward(panel, h=a.horizon)
    fc = forecast_report(pred, h=a.horizon)
    strat = vrp_strategy(panel, h=a.horizon)
    summary = {
        "source": a.source,
        "days_fitted": len(feats),
        "surface_quality": {
            "mean_sabr_rmse_vol_pts": float(feats["fit_rmse"].mean() * 100),
            "calendar_violation_rate": float(feats["calendar_viol"].mean()),
            "butterfly_violation_rate": float(feats["butterfly_viol"].mean()),
            "mean_negative_density_mass": float(feats["neg_density_mass"].mean()),
        },
        "sabr_vs_svi": {
            "sabr_rmse_vol_pts": float(feats["fit_rmse"].mean() * 100),
            "svi_rmse_vol_pts": float(feats["svi_rmse"].mean() * 100),
            "sabr_butterfly_violation_rate": float(feats["butterfly_viol"].mean()),
            "svi_butterfly_violation_rate": float(feats["svi_butterfly_viol"].mean()),
        },
        "forecast": fc,
        "strategy": {c: perf(strat[c], a.horizon) for c in ("always_short", "w2_filtered")},
        "time_in_market_filtered": float(strat["in_market"].mean()),
        "multiple_testing": multiple_testing_report(all_trials(panel, pred, a.horizon), a.horizon),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # figures
    d_example = feats["n_expiries"].idxmax()
    plots.smile_fit(quotes[quotes["date"] == d_example], surfs[d_example], out / "smile_fit.png")
    d1 = feats["w2_1d"].idxmax()
    d0 = feats.index[feats.index.get_loc(d1) - 1]
    plots.density_shift(dens, d0, d1, out / "density_shift.png")
    plots.signal_vs_rv(panel, out / "w2_vs_vol.png")
    plots.equity_curves(strat, out / "equity.png")
    plots.local_vol_heatmap(surfs[d_example], out / "local_vol.png")
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
