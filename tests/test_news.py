import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsl.backtest import build_panel, walk_forward  # noqa: E402
from vsl.events import event_features  # noqa: E402
from vsl.intraday import daily_intraday_features  # noqa: E402


def five_min_prices(days=3, sig=0.5, seed=0, jumps=()):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-03-01", periods=288 * days + 1, freq="5min")
    r = sig / np.sqrt(365 * 288) * rng.standard_normal(len(idx))
    for t, size in jumps:
        r[idx.get_loc(pd.Timestamp(t))] += size
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


def test_realised_variance_matches_true_vol():
    f = daily_intraday_features(five_min_prices(days=60))
    ann = np.sqrt(f["rvar"].mean() * 365)
    assert abs(ann - 0.5) < 0.03


def test_jump_is_detected():
    f = daily_intraday_features(five_min_prices(jumps=[("2025-03-02 12:00", 0.03)]))
    assert f.loc["2025-03-02", "n_jumps"] >= 1
    assert f.loc["2025-03-01", "n_jumps"] == 0
    assert f.loc["2025-03-02", "jump_share"] > 0.3


def test_news_after_2330_is_not_known_that_day():
    """A jump at 23:45 UTC is learned only after midnight, so it must not count on that day."""
    f = daily_intraday_features(five_min_prices(jumps=[("2025-03-02 23:45", 0.03)]))
    assert f.loc["2025-03-02", "n_jumps"] == 0
    assert f.loc["2025-03-02", "rvar"] > f.loc["2025-03-01", "rvar"] * 1.8   # but the price moved


def test_event_window_is_forward_looking_and_excludes_today():
    e = event_features(pd.to_datetime(["2025-03-12", "2025-03-11", "2025-03-05"]))
    assert e.loc["2025-03-12", "cpi_next"] == 0          # CPI on 12 Mar is "today"
    assert e.loc["2025-03-11", "cpi_next"] == 1
    assert e.loc["2025-03-11", "fomc_next"] == 0         # FOMC 19 Mar is 8 days away
    assert e.loc["2025-03-12", "fomc_next"] == 1


def test_walk_forward_with_news_has_all_models():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2025-01-01", periods=260)
    feats = pd.DataFrame({"atm_iv": 0.5 + 0.03 * rng.standard_normal(260),
                          "w2_1d": np.abs(rng.standard_normal(260)) * 0.01,
                          "w2_5d": np.abs(rng.standard_normal(260)) * 0.02}, index=idx)
    intr = pd.DataFrame({"rvar": (0.5**2 / 365) * rng.chisquare(5, 300) / 5,
                         "bvar": 0.0, "jump_share": rng.random(300) * 0.2,
                         "n_jumps": rng.poisson(0.5, 300), "max_abs_z": 3 + rng.random(300),
                         "late_move": 1 + 0.1 * rng.standard_normal(300)},
                        index=pd.date_range("2024-12-01", periods=300))
    pred = walk_forward(build_panel(feats, intr, h=7), h=7)
    assert {"base", "w2", "news", "all"} <= set(pred.columns)
    assert len(pred) > 50
