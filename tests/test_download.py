"""Download logic tested offline with a fake Deribit API."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import vsl.data.deribit as dr  # noqa: E402


def fake_api(n_per_day=2500, same_ms_block=1200):
    """Trades every few ms; one block of `same_ms_block` trades shares a single timestamp."""
    calls = {"n": 0}

    def _get(base, method, params, retries=5):
        calls["n"] += 1
        if method == "get_tradingview_chart_data":
            s, e = params["start_timestamp"], params["end_timestamp"]
            res_ = params["resolution"]
            step = 86400000 if res_ in ("1D", "D") else int(res_) * 60000
            ticks = list(range(s - s % step, e, step))
            closes = [100.0 * (1.001 if i % 2 else 0.999) for i in range(len(ticks))]
            return {"status": "ok", "ticks": ticks, "close": closes}
        s, e = params["start_timestamp"], params["end_timestamp"]
        day0 = s - s % 86400000
        trades = []
        for i in range(n_per_day):
            ts = day0 + 18 * 3600 * 1000 + (0 if i < same_ms_block else i * 7)
            if s <= ts <= e:
                trades.append({"trade_id": f"{day0}-{i}", "timestamp": ts,
                               "instrument_name": "BTC-27DEC24-110000-C", "price": 0.01,
                               "iv": 55.0, "index_price": 100000.0, "mark_price": 0.01,
                               "amount": 1.0, "direction": "buy"})
        trades.sort(key=lambda t: (t["timestamp"], t["trade_id"]))
        # mimic the API: page of 1000 starting at the first trade with timestamp >= start
        page = trades[:params["count"]]
        return {"trades": page, "has_more": len(trades) > len(page)}
    return _get, calls


def test_pagination_gets_every_trade_across_page_boundaries(monkeypatch):
    _get, _ = fake_api(n_per_day=2500, same_ms_block=600)   # same-ms block straddles pages
    monkeypatch.setattr(dr, "_get", _get)
    monkeypatch.setattr(dr.time, "sleep", lambda s: None)
    df = dr.fetch_option_trades_day(pd.Timestamp("2024-12-01"), window_hours=6)
    assert df["trade_id"].nunique() == 2500


def test_pagination_warns_when_one_ms_holds_over_1000_trades(monkeypatch):
    import pytest
    _get, _ = fake_api(n_per_day=1500, same_ms_block=1200)
    monkeypatch.setattr(dr, "_get", _get)
    monkeypatch.setattr(dr.time, "sleep", lambda s: None)
    with pytest.warns(UserWarning):
        df = dr.fetch_option_trades_day(pd.Timestamp("2024-12-01"), window_hours=6)
    assert df["trade_id"].nunique() == 1300   # 1000 of the block + the 300 after it


def test_download_is_resumable(tmp_path, monkeypatch):
    _get, calls = fake_api(n_per_day=50, same_ms_block=0)
    monkeypatch.setattr(dr, "_get", _get)
    monkeypatch.setattr(dr.time, "sleep", lambda s: None)
    q1, _ = dr.download(pd.Timestamp("2024-12-01"), pd.Timestamp("2024-12-05"),
                             data_dir=tmp_path, verbose=False)
    first = calls["n"]
    q2, _ = dr.download(pd.Timestamp("2024-12-01"), pd.Timestamp("2024-12-05"),
                        data_dir=tmp_path, verbose=False)
    trade_calls_second = calls["n"] - first
    assert len(q1) == len(q2) == 5                 # one OTM quote per day
    assert trade_calls_second == 0                 # every finished day is cached
    f1 = dr.ensure_intraday(pd.Timestamp("2024-12-01"), pd.Timestamp("2024-12-05"), data_dir=tmp_path)
    n = calls["n"]
    f2 = dr.ensure_intraday(pd.Timestamp("2024-12-01"), pd.Timestamp("2024-12-05"), data_dir=tmp_path)
    assert calls["n"] == n                          # 5-minute prices cached too
    assert f1.index.min() <= pd.Timestamp("2024-11-01")       # history for 30-day RV
    assert (f1["rvar"] > 0).all() and len(f1) == len(f2)


def test_realised_variance_from_hourly_matches_known_vol():
    import numpy as np
    rng = np.random.default_rng(1)
    idx = pd.date_range("2025-01-01", periods=24 * 400, freq="h")
    sig = 0.6
    r = sig / np.sqrt(365 * 24) * rng.standard_normal(len(idx))
    rvar = dr.daily_realised_variance(pd.Series(100 * np.exp(np.cumsum(r)), index=idx))
    from vsl.backtest import realised_vol
    assert abs(realised_vol(rvar, 30).dropna().mean() - sig) < 0.02
