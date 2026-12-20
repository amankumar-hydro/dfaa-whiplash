# -*- coding: utf-8 -*-
"""Synthetic monsoon-like daily precipitation, for the examples and tests (no real data)."""
import numpy as np
import pandas as pd


def synthetic_precip(n_years=12, start="2001-01-01", seed=1, whiplash=True):
    """
    Daily precipitation (mm) with one rainy season a year, wet-day persistence and
    year-to-year variability. With whiplash=True, some years get a long dry spell that ends
    in a burst of heavy rain, so the series contains drought-to-flood switches.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=int(365.25 * n_years), freq="D")
    doy = dates.dayofyear.values
    season = np.exp(-((doy - 200) / 45.0) ** 2)            # peak in mid-July
    p_wet = 0.08 + 0.70 * season
    year_factor = dict(zip(np.unique(dates.year), rng.lognormal(0.0, 0.35, n_years + 1)))
    P = np.zeros(dates.size)
    wet = False
    for i in range(dates.size):
        p = min(0.95, p_wet[i] + 0.15) if wet else p_wet[i] * 0.8
        wet = rng.random() < p
        if wet:
            P[i] = rng.gamma(0.8, 4.0 + 18.0 * season[i]) * year_factor[dates.year[i]]
    if whiplash:
        for y in np.unique(dates.year)[1::3]:
            onset = dates.get_indexer([pd.Timestamp(f"{y}-06-10")])[0]
            if onset < 60 or onset + 20 >= dates.size:
                continue
            P[onset - 50:onset] = 0.0                                    # dry pre-monsoon
            P[onset:onset + 12] = rng.uniform(25.0, 70.0, 12)            # heavy onset rain
    return pd.Series(P, index=dates, name="precip_mm")
