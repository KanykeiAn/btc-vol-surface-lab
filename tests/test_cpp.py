"""C++ SABR engine must match the Python/SciPy engine. Skipped if the library is not built."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsl import sabr_cpp  # noqa: E402
from vsl.sabr import calibrate, hagan_vol  # noqa: E402

pytestmark = pytest.mark.skipif(not sabr_cpp.available(), reason="C++ library not built")


def test_cpp_recovers_parameters():
    F, T = 50000.0, 30 / 365
    K = F * np.exp(np.linspace(-0.35, 0.35, 15))
    v = hagan_vol(F, K, T, 0.6, 1.0, -0.3, 1.4)
    (p, rmse), = sabr_cpp.calibrate_batch([(F, T, K, v)])
    assert rmse < 1e-8 and abs(p.rho + 0.3) < 1e-4 and abs(p.nu - 1.4) < 1e-4


def test_cpp_matches_scipy_on_noisy_smiles():
    rng = np.random.default_rng(0)
    slices = []
    for _ in range(50):
        F, T = 1.0, rng.uniform(5, 180) / 365
        K = np.exp(np.linspace(-0.4, 0.4, 13))
        a, r, n = rng.uniform(0.3, 0.9), rng.uniform(-0.6, 0.2), rng.uniform(0.5, 3.0)
        v = hagan_vol(F, K, T, a, 1.0, r, n) + 0.004 * rng.standard_normal(len(K))
        slices.append((F, T, K, v))
    cpp = sabr_cpp.calibrate_batch(slices)
    for (F, T, K, v), (_, rmse_c) in zip(slices, cpp):
        _, rmse_p = calibrate(F, K, T, v)
        assert rmse_c <= rmse_p + 1e-4          # at least as good a fit as SciPy
