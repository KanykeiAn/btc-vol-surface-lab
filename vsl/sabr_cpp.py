"""ctypes bridge to the C++ SABR library in cpp/ (build it with CMake, see README).

If the library is not built, `available()` is False and callers fall back to SciPy.
"""
import ctypes
from pathlib import Path

import numpy as np

from .sabr import SABRParams

_ROOT = Path(__file__).resolve().parents[1] / "cpp" / "build"
_NAMES = ["libvslcpp.so", "libvslcpp.dylib", "vslcpp.dll", "libvslcpp.dll",
          "Release/vslcpp.dll", "Release/libvslcpp.dll"]
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    for name in _NAMES:
        p = _ROOT / name
        if p.exists():
            lib = ctypes.CDLL(str(p))
            dp = ctypes.POINTER(ctypes.c_double)
            ip = ctypes.POINTER(ctypes.c_int)
            lib.vsl_sabr_calibrate_batch.argtypes = [ctypes.c_int, dp, dp, ip, dp, dp, ctypes.c_double, dp]
            lib.vsl_sabr_calibrate_batch.restype = ctypes.c_int
            lib.vsl_sabr_vols.argtypes = [ctypes.c_double] * 6 + [dp, dp, ctypes.c_int]
            lib.vsl_sabr_vols.restype = None
            _lib = lib
            return lib
    return None


def available():
    return _load() is not None


def _ptr(a, ctype=ctypes.c_double):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def calibrate_batch(slices, beta=1.0):
    """slices: list of (F, T, K array, vol array). Returns list of (SABRParams, rmse)."""
    lib = _load()
    if lib is None:
        raise RuntimeError("C++ library not built: run  cmake -S cpp -B cpp/build && cmake --build cpp/build --config Release")
    F = np.ascontiguousarray([s[0] for s in slices], dtype=np.float64)
    T = np.ascontiguousarray([s[1] for s in slices], dtype=np.float64)
    K = np.ascontiguousarray(np.concatenate([np.asarray(s[2], float) for s in slices]))
    V = np.ascontiguousarray(np.concatenate([np.asarray(s[3], float) for s in slices]))
    offsets = np.ascontiguousarray(np.cumsum([0] + [len(s[2]) for s in slices]), dtype=np.int32)
    out = np.zeros(5 * len(slices), dtype=np.float64)
    rc = lib.vsl_sabr_calibrate_batch(len(slices), _ptr(F), _ptr(T), _ptr(offsets, ctypes.c_int),
                                      _ptr(K), _ptr(V), float(beta), _ptr(out))
    if rc != 0:
        raise RuntimeError("C++ calibration failed")
    out = out.reshape(-1, 5)
    return [(SABRParams(a, beta, r, n), rmse) for a, r, n, rmse, _ in out]
