# BTC Volatility Surface Lab

Do shifts in the option market's implied distribution of Bitcoin returns predict future volatility?

This project builds the full BTC implied-volatility surface from free Deribit option trades every day, turns it into a risk-neutral distribution of 30-day returns, and measures how far that distribution moves from one day to the next using the 2-Wasserstein (optimal transport) distance. It then tests, strictly out of sample, whether that signal improves volatility forecasts and a volatility-risk-premium trade.

## Pipeline

1. **Data:** every BTC option trade on Deribit (`history.deribit.com`, free, no API key). For each day, one amount-weighted implied vol per out-of-the-money option.
2. **SABR and SVI surfaces:** Hagan (2002) lognormal SABR calibrated per expiry (β = 1), compared with Gatheral's raw SVI on the same slices. Total variance is interpolated linearly in maturity. Calendar and butterfly (Gatheral g(k) ≥ 0) arbitrage are checked every day.
3. **Dupire local volatility:** local vol from the implied surface in Gatheral's total-variance form. Points where the surface implies arbitrage are flagged, not hidden.
4. **Risk-neutral density:** Breeden–Litzenberger, q(K) = ∂²C/∂K², converted to a density of the 30-day log return so days are comparable.
5. **Optimal transport signal:** W2 distance between consecutive daily densities, computed from quantile functions (exact in 1-D), split into location, scale and shape parts. The W2 geodesic (displacement interpolation) between two days is available in `wasserstein.geodesic_quantiles`.
6. **News and jumps (5-minute prices):** realised variance from 288 five-minute returns a day; bipower variation separates jumps from continuous moves. A 5-minute move above 4 local standard deviations is treated as a news event. We assume news is known within 30 minutes, so day t's news features use only returns up to 23:30 UTC. Scheduled FOMC and CPI days in the next week are added as known-in-advance events.
7. **Backtest, no look-ahead:**
   - Forecast of next-7-day realised vol: expanding-window OLS with four feature sets: base (HAR + ATM implied vol), base + W2, base + news, and all. Out-of-sample R² and Diebold–Mariano tests against the base model with Newey–West errors.
   - Strategy: short variance every 7 days (variance-swap P&L proxy, 1 vol point cost), with and without a filter that stands aside when W2 is above its trailing 80th percentile.

## C++ engine

SABR calibration is also implemented in C++17 (`cpp/`): Hagan's formula plus a Levenberg–Marquardt solver on transformed parameters (alpha = e^x, rho = tanh x, nu = e^x), so every step is a valid model without box constraints. Python calls it through a C API with `ctypes` and batches all expiries of a day into one call; if the library is not built, the pipeline falls back to SciPy.

On all 6,772 expiry slices of the real data, the C++ engine calibrates **61x faster than SciPy** (0.04 vs 2.3 ms per slice) with the same mean fit error (1.07 vol points), and fits at least as well on 100% of slices (`python scripts/bench_sabr.py`).

```bash
cmake -S cpp -B cpp/build
cmake --build cpp/build --config Release
cpp/build/test_sabr          # C++ unit tests (Windows: cpp\build\Release\test_sabr.exe)
```

On Windows this needs Visual Studio Build Tools (workload "Desktop development with C++") and CMake.

## Run

```bash
pip install -r requirements.txt
python -m pytest tests                    # 23 tests: SABR (Python vs C++), SVI, density, Dupire, W2, DSR, no look-ahead, download
python scripts/run.py --source synthetic  # offline demo, ~15 s
python scripts/run.py --source deribit    # real data: all free history, from 2024-11-21
python scripts/run.py --source cached     # re-run the analysis (downloads 5-minute prices once)
python scripts/run.py --source cached --rv 1h   # hourly prices instead, no news features
```

Options for the download: `--start/--end` dates, `--window-hours 6` (trades from the last 6 hours of each UTC day; 24 = whole day), `--workers 4` (days fetched in parallel), `--keep-raw` (also keep raw trades, several GB for 5 years).

Deribit's free history endpoint returned option trades only from 2024-11-21 onward (about two years); earlier days come back empty. Longer history needs a paid source such as Tardis.dev. Realised volatility is measured from hourly BTC-PERPETUAL prices (24 squared returns a day), which is far less noisy than daily closes. It is resumable: each finished day is saved in `data/quotes_daily/`, so you can stop with Ctrl+C and run the same command again to continue. The analysis itself takes under a minute.

Results land in `results/<source>/`: `summary.json`, `features.csv` and five figures (SABR fit, Dupire local vol, largest density shift, W2 vs volatility, equity curves).

## Results

**Real data, Deribit BTC options, 2024-11-21 to 2026-11-30 (740 days, 135,577 daily quotes; realised vol from 5-minute BTC-PERPETUAL prices):**

| | Value |
| --- | --- |
| SABR fit error, mean per expiry | 1.08 vol points |
| SVI fit error, same slices | 0.58 vol points |
| Butterfly arbitrage, SABR / SVI | 0.0% / 2.1% of checked points |
| Calendar arbitrage (SABR surface) | 3.4% of checked points |
| Next-week realised vol, out-of-sample R² (608 days), base: HAR + ATM IV | 0.289 |
| base + W2 signal | 0.293 (DM t = 0.23 vs base) |
| base + news (5-min jumps known within 30 min, FOMC/CPI next week) | 0.270 (DM t = −1.26) |
| base + W2 + news | 0.276 (DM t = −0.80) |
| Short variance, always on: Sharpe / max drawdown | −2.70 / −1,386 var pts |
| Short variance, W2 filter: Sharpe / max drawdown | −2.21 / −1,096 var pts |

**Multiple testing.** 13 trading variants were tried during the research (short / long variance, W2 filter, and trading the forecast against implied vol with two models and five entry thresholds). The best, always long variance, has an annualised Sharpe of 1.16, below the 1.44 expected from the best of 13 skill-less trials; its deflated Sharpe ratio (Bailey & López de Prado) is 0.32, so no variant shows real skill.

**Conclusion.** SVI fits the smile about twice as tightly as SABR but breaks butterfly no-arbitrage on 2% of points, while SABR never does: a fit-versus-arbitrage trade-off. Measuring realised volatility from 5-minute data makes the standard HAR + implied-vol forecast solid (out-of-sample R² 0.29, up from 0.27 with hourly data). Neither the Wasserstein-2 signal nor the news features add significant out-of-sample power; the news features slightly hurt, which is what extra regressors do when they carry little new information. Selling variance lost money: realised vol ran above 7-day implied vol over these two years. The W2 filter cut the drawdown by about 21% but did not make the trade profitable. Caveat: implied vols come from trades rather than bid/ask quotes, and 5-minute realised variance can be slightly inflated by microstructure noise.

## Honest limitations

- About two years of free option data (Nov 2024 – Nov 2026), so out-of-sample tests have ~600 days.
- The forward is proxied by the Deribit index price (the futures basis is ignored).
- Implied vols come from trades, not quotes; thin wings are noisy, so quotes beyond 3.5 ATM standard deviations are dropped.
- Linear interpolation of total variance in maturity makes ∂w/∂T piecewise constant, which shows as bands in the local-vol map.
- The strategy P&L is a variance-swap proxy, not a hedged option book; real execution, margin and gamma risk are not modelled.

## Layout

```
vsl/sabr.py         SABR formula and calibration (SciPy)
vsl/sabr_cpp.py     ctypes bridge to the C++ engine
cpp/                C++17 SABR library, unit tests, CMake build
vsl/surface.py      surface + arbitrage checks
vsl/svi.py          raw SVI calibration
vsl/stats.py        deflated Sharpe ratio
vsl/intraday.py     5-minute realised variance, jumps, news proxy
vsl/events.py       FOMC and CPI calendar
vsl/dupire.py       Dupire local volatility
vsl/density.py      Breeden–Litzenberger density
vsl/wasserstein.py  W2 distance, decomposition, geodesic
vsl/features.py     daily pipeline
vsl/backtest.py     walk-forward forecast + strategy
vsl/data/           Deribit downloader, synthetic generator
```
