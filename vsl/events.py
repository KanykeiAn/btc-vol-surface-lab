"""Scheduled US macro events (known in advance, so no look-ahead).

FOMC statement days: federalreserve.gov/monetarypolicy/fomccalendars.htm
CPI release days:    bls.gov/schedule/news_release/cpi.htm and bls.gov/schedule/2025,
                     including dates moved by the 2025 and 2026 funding lapses
                     (October 2025 CPI was cancelled).
"""
import pandas as pd

FOMC = ["2024-12-18",
        "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17",
        "2025-10-29", "2025-12-10",
        "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16",
        "2026-10-28", "2026-12-09"]

CPI = ["2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10", "2025-05-13", "2025-06-11",
       "2025-07-15", "2025-08-12", "2025-09-11", "2025-10-24", "2025-12-18",
       "2026-01-13", "2026-02-13", "2026-03-11", "2026-04-10", "2026-05-12", "2026-06-10",
       "2026-07-14", "2026-08-12", "2026-09-11", "2026-10-14", "2026-11-10", "2026-12-10"]


def event_features(dates, horizon=7):
    """For each decision date t: number of FOMC / CPI days in (t, t + horizon]."""
    fomc, cpi = pd.to_datetime(FOMC), pd.to_datetime(CPI)
    rows = []
    for t in pd.DatetimeIndex(dates):
        lo, hi = t + pd.Timedelta(days=1), t + pd.Timedelta(days=horizon)
        rows.append({"date": t,
                     "fomc_next": int(((fomc >= lo) & (fomc <= hi)).sum()),
                     "cpi_next": int(((cpi >= lo) & (cpi <= hi)).sum())})
    return pd.DataFrame(rows).set_index("date")
