"""Benchmark: C++ Levenberg-Marquardt vs SciPy least_squares on every SABR slice in data/quotes.csv.gz."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsl import sabr_cpp  # noqa: E402
from vsl.sabr import calibrate  # noqa: E402


def main(path="data/quotes.csv.gz"):
    q = pd.read_csv(path, parse_dates=["date"])
    slices = []
    for (_, T), g in q.groupby(["date", "T"]):
        if len(g) >= 5:
            g = g.sort_values("K")
            slices.append((float(g["F"].median()), float(T), g["K"].values, g["iv"].values))
    print(f"{len(slices)} expiry slices")

    t0 = time.perf_counter()
    py = [calibrate(F, K, T, v) for F, T, K, v in slices]
    t_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    cpp = sabr_cpp.calibrate_batch(slices)
    t_cpp = time.perf_counter() - t0

    rmse_py = np.array([r for _, r in py]) * 100
    rmse_cpp = np.array([r for _, r in cpp]) * 100
    print(f"SciPy : {t_py:7.2f} s  ({t_py / len(slices) * 1e3:.2f} ms/slice)  mean RMSE {rmse_py.mean():.3f} vol pts")
    print(f"C++   : {t_cpp:7.2f} s  ({t_cpp / len(slices) * 1e3:.3f} ms/slice)  mean RMSE {rmse_cpp.mean():.3f} vol pts")
    print(f"speed-up x{t_py / t_cpp:.0f};  C++ fit as good or better on {np.mean(rmse_cpp <= rmse_py + 1e-3):.1%} of slices")


if __name__ == "__main__":
    main(*sys.argv[1:])
