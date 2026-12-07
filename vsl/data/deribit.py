"""Free historical data from Deribit's public API.

* Option trades (with implied vol and index price) for any past day:
  https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time
* Daily bars for the realised-vol target:
  https://www.deribit.com/api/v2/public/get_tradingview_chart_data

Raw trades are cached per day as CSV, so a long download can be stopped and resumed.
"""
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HISTORY_URL = "https://history.deribit.com/api/v2/public/"
LIVE_URL = "https://www.deribit.com/api/v2/public/"
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def _get(base, method, params, retries=5):
    for attempt in range(retries):
        try:
            r = requests.get(base + method, params=params, timeout=30)
            if r.status_code == 429:           # rate limited
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()["result"]
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{method} failed after {retries} retries")


def _ms(dt):
    return int(dt.timestamp() * 1000)


def fetch_option_trades_day(day, currency="BTC", cache_dir=None, pause=0.06, window_hours=24):
    """Option trades on one UTC day, from (24 - window_hours):00 to midnight.

    A shorter window (e.g. 6 h) cuts download time ~4x and gives an end-of-day snapshot.
    If cache_dir is set, raw trades are saved there as CSV.gz.
    """
    cache = Path(cache_dir) / f"{currency}_options_{day:%Y-%m-%d}_{window_hours}h.csv.gz" if cache_dir else None
    if cache is not None and cache.exists():
        return pd.read_csv(cache)
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(days=1)
    end_ms = _ms(midnight) - 1
    cursor = _ms(midnight - timedelta(hours=window_hours))
    rows, seen = [], set()
    while True:
        res = _get(HISTORY_URL, "get_last_trades_by_currency_and_time", {
            "currency": currency, "kind": "option", "start_timestamp": cursor,
            "end_timestamp": end_ms, "count": 1000, "sorting": "asc"})
        trades = res.get("trades", [])
        new = [t for t in trades if t["trade_id"] not in seen]
        for t in new:
            seen.add(t["trade_id"])
            rows.append({k: t.get(k) for k in
                         ("trade_id", "timestamp", "instrument_name", "price", "iv",
                          "index_price", "mark_price", "amount", "direction")})
        if not res.get("has_more") or not trades:
            break
        last_ts = trades[-1]["timestamp"]
        if new:
            cursor = last_ts                       # re-read that ms; duplicates are skipped
        else:
            # >1000 trades share one millisecond: time paging cannot go deeper, so move on
            warnings.warn(f"{day:%Y-%m-%d}: over 1000 trades at ms {last_ts}; some skipped")
            cursor = last_ts + 1
        time.sleep(pause)
    df = pd.DataFrame(rows)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


def fetch_daily_closes(start, end, instrument="BTC-PERPETUAL"):
    """Daily closes, requested one year at a time."""
    parts, s = [], start
    while s < end:
        e = min(s + timedelta(days=365), end)
        res = _get(LIVE_URL, "get_tradingview_chart_data", {
            "instrument_name": instrument, "start_timestamp": _ms(s),
            "end_timestamp": _ms(e), "resolution": "1D"})
        if res.get("status") == "ok":
            idx = pd.to_datetime(res["ticks"], unit="ms", utc=True).normalize().tz_localize(None)
            parts.append(pd.Series(res["close"], index=idx, name="close"))
        s = e
        time.sleep(0.1)
    if not parts:
        raise RuntimeError("no chart data returned")
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")].sort_index()


def fetch_hourly_closes(start, end, instrument="BTC-PERPETUAL", chunk_days=120):
    return fetch_candles(start, end, "60", instrument, chunk_days)


def fetch_candles(start, end, resolution="5", instrument="BTC-PERPETUAL", chunk_days=None):
    """Intraday closes at `resolution` minutes ('5', '60', ...), fetched in chunks of
    at most ~3,000 bars per request."""
    if chunk_days is None:
        chunk_days = max(1, int(3000 * int(resolution) / 1440))
    parts, s = [], start
    while s < end:
        e = min(s + timedelta(days=chunk_days), end)
        res = _get(LIVE_URL, "get_tradingview_chart_data", {
            "instrument_name": instrument, "start_timestamp": _ms(s),
            "end_timestamp": _ms(e), "resolution": resolution})
        if res.get("status") == "ok":
            idx = pd.to_datetime(res["ticks"], unit="ms", utc=True).tz_localize(None)
            parts.append(pd.Series(res["close"], index=idx, name="close"))
        s = e
        time.sleep(0.1)
    if not parts:
        raise RuntimeError(f"no {resolution}-minute chart data returned")
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")].sort_index()


def daily_realised_variance(hourly_closes):
    """Sum of squared hourly log returns per UTC day (not annualised)."""
    r = np.log(hourly_closes).diff().dropna()
    dv = r.pow(2).groupby(r.index.normalize()).sum()
    counts = r.groupby(r.index.normalize()).size()
    return dv[counts >= 20].rename("rvar")          # drop days with missing hours


def parse_instrument(name):
    """'BTC-27DEC24-60000-C' -> (expiry datetime UTC 08:00, strike, 'C'/'P')."""
    _, exp, strike, cp = name.split("-")
    day, mon, yr = int(exp[:-5]), MONTHS[exp[-5:-2]], 2000 + int(exp[-2:])
    return datetime(yr, mon, day, 8, tzinfo=timezone.utc), float(strike), cp


def trades_to_quotes(trades, day, min_T_days=2.0, max_T_days=370.0):
    """Collapse one day of trades into one implied-vol quote per out-of-the-money option.

    iv = amount-weighted trade IV; F = the day's median index price (forward proxy,
    ignores the small futures basis).
    """
    if trades.empty:
        return pd.DataFrame()
    t = trades.dropna(subset=["iv"]).copy()
    t = t[(t["iv"] > 1) & (t["iv"] < 500)]
    parsed = t["instrument_name"].map(parse_instrument)
    t["expiry"] = [p[0] for p in parsed]
    t["K"] = [p[1] for p in parsed]
    t["cp"] = [p[2] for p in parsed]
    snap = datetime(day.year, day.month, day.day, 23, 59, tzinfo=timezone.utc)
    F = float(t["index_price"].median())

    g = t.groupby(["expiry", "K", "cp"])
    q = pd.DataFrame({
        "iv": g.apply(lambda d: np.average(d["iv"], weights=d["amount"]), include_groups=False) / 100.0,
        "volume": g["amount"].sum(),
    }).reset_index()
    q["T"] = (q["expiry"] - snap).dt.total_seconds() / (365.0 * 86400)
    q["F"] = F
    q = q[(q["T"] * 365 >= min_T_days) & (q["T"] * 365 <= max_T_days)]
    otm = ((q["cp"] == "C") & (q["K"] >= F)) | ((q["cp"] == "P") & (q["K"] < F))
    q = q[otm]
    # drop far wings: beyond 3.5 ATM standard deviations
    k = np.log(q["K"] / F)
    q = q[np.abs(k) <= 3.5 * q["iv"] * np.sqrt(q["T"])]
    q["date"] = pd.Timestamp(day.year, day.month, day.day)
    return q[["date", "T", "F", "K", "cp", "iv", "volume"]].reset_index(drop=True)


def _quotes_for_day(d, currency, window_hours, raw_dir, quotes_dir):
    """Build (or load) one day's quotes. Only the small per-day quote file is kept by default."""
    qfile = Path(quotes_dir) / f"{currency}_{d:%Y-%m-%d}_{window_hours}h.csv.gz"
    if qfile.exists():
        q = pd.read_csv(qfile, parse_dates=["date"])
        return d, -1, q
    trades = fetch_option_trades_day(d, currency, raw_dir, window_hours=window_hours)
    q = trades_to_quotes(trades, d)
    qfile.parent.mkdir(parents=True, exist_ok=True)
    q.to_csv(qfile, index=False)
    return d, len(trades), q


def download(start, end, currency="BTC", window_hours=6, workers=4, keep_raw=False,
             data_dir="data", verbose=True):
    """Quotes for every day in [start, end] plus daily closes.

    Resumable: finished days are cached in data/quotes_daily/. Stop with Ctrl+C and run
    again to continue. `workers` days are downloaded in parallel (keep it <= 4 to stay
    well inside Deribit's public rate limits).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw" if keep_raw else None
    quotes_dir = data_dir / "quotes_daily"
    days = list(pd.date_range(start, end, freq="D"))
    frames, t0 = {}, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_quotes_for_day, d, currency, window_hours, raw_dir, quotes_dir) for d in days]
        for i, f in enumerate(as_completed(futs), 1):
            d, n_trades, q = f.result()
            frames[d] = q
            if verbose and (n_trades >= 0 or i % 100 == 0):
                eta = (time.time() - t0) / i * (len(days) - i) / 60
                src = "cached" if n_trades < 0 else f"{n_trades:6d} trades"
                print(f"[{i}/{len(days)}] {d:%Y-%m-%d}: {src} -> {len(q):4d} quotes  (~{eta:.0f} min left)")
    quotes = pd.concat([frames[d] for d in sorted(frames)], ignore_index=True)
    quotes.to_csv(data_dir / "quotes.csv.gz", index=False)
    have = sorted(quotes["date"].unique()) if len(quotes) else []
    if verbose and have:
        print(f"option data found for {len(have)} of {len(days)} days "
              f"({pd.Timestamp(have[0]):%Y-%m-%d} .. {pd.Timestamp(have[-1]):%Y-%m-%d})")

    return quotes, None


def ensure_intraday(start, end, currency="BTC", data_dir="data", resolution="5"):
    """5-minute closes (cached) -> daily realised variance, jump and news features."""
    from ..intraday import daily_intraday_features

    path = Path(data_dir) / f"closes_{resolution}m.csv.gz"
    need_lo = pd.Timestamp(start) - pd.Timedelta(days=30)
    need_hi = min(pd.Timestamp(end), pd.Timestamp.now().normalize() - pd.Timedelta(days=2))
    closes = None
    if path.exists():
        closes = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        if not (len(closes) and closes.index.min() <= need_lo and closes.index.max() >= need_hi):
            closes = None
    if closes is None:
        s = datetime(start.year, start.month, start.day, tzinfo=timezone.utc) - timedelta(days=45)
        e = datetime(end.year, end.month, end.day, tzinfo=timezone.utc) + timedelta(days=30)
        print(f"downloading {resolution}-minute prices ...")
        closes = fetch_candles(s, min(e, datetime.now(timezone.utc)), resolution, f"{currency}-PERPETUAL")
        closes.to_csv(path)
    return daily_intraday_features(closes)


def ensure_realised_variance(start, end, currency="BTC", data_dir="data"):
    """Daily realised variance from hourly closes; downloaded once and cached."""
    path = Path(data_dir) / "realised_variance.csv"
    if path.exists():
        rv = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        if len(rv) and rv.index.min() <=pd.Timestamp(start) - pd.Timedelta(days=30) and \
           rv.index.max() >= min(pd.Timestamp(end), pd.Timestamp.now().normalize() - pd.Timedelta(days=2)):
            return rv
    s = datetime(start.year, start.month, start.day, tzinfo=timezone.utc) - timedelta(days=45)
    e = datetime(end.year, end.month, end.day, tzinfo=timezone.utc) + timedelta(days=30)
    hourly = fetch_hourly_closes(s, min(e, datetime.now(timezone.utc)), f"{currency}-PERPETUAL")
    rv = daily_realised_variance(hourly)
    rv.to_csv(path)
    return rv
