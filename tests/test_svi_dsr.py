import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsl.stats import deflated_sharpe, expected_max_sharpe  # noqa: E402
from vsl.svi import calibrate_svi, svi_total_var  # noqa: E402


def test_svi_recovers_its_own_smile():
    T = 30 / 365
    k = np.linspace(-0.4, 0.4, 15)
    true = (0.004, 0.06, -0.3, 0.02, 0.15)
    iv = np.sqrt(svi_total_var(k, *true) / T)
    p, rmse = calibrate_svi(k, iv, T)
    assert rmse < 1e-4


def test_expected_max_sharpe_grows_with_trials():
    rng = np.random.default_rng(0)
    assert expected_max_sharpe(rng.normal(0, 0.1, 50)) > expected_max_sharpe(rng.normal(0, 0.1, 3))


def test_dsr_low_for_lucky_noise_high_for_real_edge():
    rng = np.random.default_rng(1)
    noise_trials = [rng.standard_normal(100) for _ in range(20)]
    srs = [x.mean() / x.std(ddof=1) for x in noise_trials]
    best = noise_trials[int(np.argmax(srs))]
    assert deflated_sharpe(best, srs)[0] < 0.9
    edge = rng.standard_normal(500) + 0.5
    assert deflated_sharpe(edge, srs + [edge.mean() / edge.std()])[0] > 0.95
