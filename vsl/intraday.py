"""Daily features from 5-minute prices: realised variance, jumps, and a "news" proxy.

News assumption: information that hits the market is known to us within 30 minutes.
The decision is taken at the end of each UTC day (when the option snapshot ends), so the
news features of day t use only returns up to 23:30 UTC. Realised variance (the target and
the HAR inputs) uses the whole day, because prices are known instantly.

Jumps follow the bipower-variation idea (Barndorff-Nielsen & Shephard 2004): continuous
variance is estimated robustly by BV; a 5-minute return larger than JUMP_Z local standard
deviations is flagged as a jump, i.e. a likely news event.
"""
import numpy as np
import pandas as pd

JUMP_Z = 4.0
NEWS_LAG = pd.Timedelta(minutes=30)


def daily_intraday_features(closes, min_obs_share=0.85):
    closes = closes.sort_index()
    r = np.log(closes).diff().dropna()
    step = r.index.to_series().diff().median()
    per_day = int(pd.Timedelta(days=1) / step)
    day = r.index.normalize()

    out = []
    for d, rd in r.groupby(day):
        if len(rd) < min_obs_share * per_day:
            continue
        a = rd.abs().values
        rv = float(np.sum(rd.values ** 2))
        bv = float(np.pi / 2 * np.sum(a[1:] * a[:-1]))
        local_sd = np.sqrt(bv / len(rd))
        known = rd[rd.index <= d + pd.Timedelta(days=1) - NEWS_LAG]      # news known by 23:30 UTC
        late = known[known.index >= d + pd.Timedelta(hours=18)]          # last ~6 hours
        z = known.abs() / local_sd if local_sd > 0 else known.abs() * 0
        out.append({
            "date": d,
            "rvar": rv,
            "bvar": bv,
            "jump_share": max(rv - bv, 0.0) / rv if rv > 0 else 0.0,
            "n_jumps": int((z > JUMP_Z).sum()),
            "max_abs_z": float(z.max()) if len(z) else 0.0,
            "late_move": float(np.sqrt(np.sum(late.values ** 2) / max(rv, 1e-12) * per_day / max(len(late), 1)))
            if len(late) else np.nan,   # >1: last hours were busier than the day's average
        })
    return pd.DataFrame(out).set_index("date")
