import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsl.backtest import build_panel, walk_forward  # noqa: E402
from vsl.data.deribit import parse_instrument, trades_to_quotes  # noqa: E402
from vsl.density import log_return_density, moments  # noqa: E402
from vsl.dupire import local_vol_grid  # noqa: E402
from vsl.sabr import calibrate, hagan_vol  # noqa: E402
from vsl.surface import Surface  # noqa: E402
from vsl.wasserstein import geodesic_quantiles, quantiles, w2  # noqa: E402


def flat_surface(vol=0.6):
    rows = []
    for T in (14 / 365, 30 / 365, 90 / 365):
        for k in np.linspace(-0.4, 0.4, 11):
            rows.append({"T": T, "F": 1.0, "K": np.exp(k), "iv": vol})
    return Surface.fit(pd.DataFrame(rows))


def test_sabr_atm_beta1_equals_alpha_at_short_T():
    v = hagan_vol(100.0, [100.0], 1e-6, 0.5, 1.0, -0.3, 0.8)[0]
    assert abs(v - 0.5) < 1e-6


def test_sabr_calibration_recovers_params():
    F, T = 50000.0, 30 / 365
    K = F * np.exp(np.linspace(-0.35, 0.35, 15))
    true = dict(alpha=0.6, beta=1.0, rho=-0.3, nu=1.4)
    vols = hagan_vol(F, K, T, **true)
    p, rmse = calibrate(F, K, T, vols, beta=1.0)
    assert rmse < 1e-6
    assert abs(p.alpha - 0.6) < 1e-3 and abs(p.rho + 0.3) < 1e-2 and abs(p.nu - 1.4) < 1e-2


def test_density_matches_lognormal_under_flat_vol():
    s = flat_surface(0.6)
    T = 30 / 365
    x = np.linspace(-1.5, 1.5, 1501)
    q, neg = log_return_density(s, T, x)
    m = moments(q, x)
    sd = 0.6 * np.sqrt(T)
    assert abs(np.trapezoid(q, x) - 1) < 1e-6
    assert abs(m["sd"] - sd) < 2e-3
    assert abs(m["mean"] + 0.5 * sd**2) < 2e-3      # martingale drift
    assert neg < 1e-6


def test_dupire_flat_surface_gives_flat_local_vol():
    s = flat_surface(0.6)
    lv = local_vol_grid(s, np.linspace(-0.3, 0.3, 61), np.linspace(20 / 365, 80 / 365, 30))
    assert np.nanmax(np.abs(lv[2:-2, 5:-5] - 0.6)) < 5e-3


def test_w2_two_normals_closed_form():
    x = np.linspace(-3, 3, 6001)
    q0, q1 = norm.pdf(x, 0.0, 0.2), norm.pdf(x, 0.1, 0.3)
    expected = np.sqrt(0.1**2 + 0.1**2)
    assert abs(w2(q0, q1, x) - expected) < 2e-3


def test_geodesic_midpoint_is_halfway():
    x = np.linspace(-3, 3, 6001)
    q0, q1 = norm.pdf(x, 0.0, 0.2), norm.pdf(x, 0.2, 0.2)
    mid = geodesic_quantiles(q0, q1, x, 0.5)
    assert abs(np.median(mid) - 0.1) < 2e-3
    assert abs(np.median(quantiles(q0, x)) - 0.0) < 2e-3


def test_parse_instrument():
    exp, K, cp = parse_instrument("BTC-27DEC24-60000-C")
    assert (exp.year, exp.month, exp.day, exp.hour) == (2024, 12, 27, 8) and K == 60000 and cp == "C"


def test_trades_to_quotes_keeps_otm_only():
    day = pd.Timestamp("2024-12-01")
    t = pd.DataFrame({
        "instrument_name": ["BTC-27DEC24-110000-C", "BTC-27DEC24-90000-C", "BTC-27DEC24-90000-P"],
        "iv": [55.0, 50.0, 52.0], "index_price": [100000.0] * 3, "amount": [1.0, 2.0, 1.5],
        "price": [0.01, 0.1, 0.01], "timestamp": [0, 0, 0]})
    q = trades_to_quotes(t, day)
    assert set(zip(q["K"], q["cp"])) == {(110000.0, "C"), (90000.0, "P")}


def test_walk_forward_uses_only_known_targets():
    """Corrupt every future target; past predictions must not change."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=300)
    feats = pd.DataFrame({"atm_iv": 0.5 + 0.05 * rng.standard_normal(300),
                          "w2_1d": np.abs(rng.standard_normal(300)) * 0.01,
                          "w2_5d": np.abs(rng.standard_normal(300)) * 0.02}, index=idx)
    closes = pd.Series(100 * np.exp(np.cumsum(0.03 * rng.standard_normal(300))), index=idx)
    p1 = walk_forward(build_panel(feats, closes, h=7), h=7)
    cut = idx[200]
    c2 = closes.copy()
    c2[c2.index > cut] *= np.exp(np.cumsum(0.2 * rng.standard_normal((c2.index > cut).sum())))
    p2 = walk_forward(build_panel(feats, c2, h=7), h=7)
    early = p1.index[p1.index <= cut - pd.Timedelta(days=7)]
    assert len(early) > 10
    np.testing.assert_allclose(p1.loc[early, "w2"], p2.loc[early, "w2"])
