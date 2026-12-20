# -*- coding: utf-8 -*-
"""
Checks that the fast functions in dfaa.core give the same results as the original
day-by-day implementation (dfaa.reference) on synthetic data.

Run:  python -m pytest tests      or      python tests/test_reference.py
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dfaa import DFAAParams, detect, events, spells, swap, wap  # noqa: E402
from dfaa import reference as ref  # noqa: E402
from dfaa.synthetic import synthetic_precip  # noqa: E402

P0 = DFAAParams(merge_gap=0)   # the reference code does not merge spells


def _series(seed=3, n_years=8):
    p = synthetic_precip(n_years=n_years, seed=seed)
    return p.values, p.index


def test_wap_matches_reference():
    P, _ = _series()
    N = P0.window
    w_ref = np.full(P.size, np.nan)
    for i in range(N, P.size):
        w_ref[i] = ref.calculate_WAP(P[i - N:i + 1].tolist(), a=P0.decay, N=N)
    assert np.nanmax(np.abs(w_ref - wap(P, P0.decay, N))) < 1e-9


def test_wap_1d_equals_2d():
    P, _ = _series()
    two = np.column_stack([P, P[::-1]])
    np.testing.assert_allclose(wap(two)[:, 0], wap(P), equal_nan=True)


def _reference_pipeline(P, dates):
    N = P0.window
    w = np.array([np.nan] * N + [ref.calculate_WAP(P[i - N:i + 1].tolist(), P0.decay, N)
                                 for i in range(N, P.size)])[N:]
    col = pd.Series(w).dropna()
    mean, var = col.mean(), col.var()
    beta, gam = var / mean, mean ** 2 / var
    n_valid, n_zero = len(col), int((col == 0).sum())
    s_ref = np.array([ref.calculate_SWAP(v, beta, gam, n_zero / n_valid, n_valid, n_zero) for v in w])
    sdf = pd.DataFrame({"c": s_ref}, index=dates[N:])
    ev = ref.detect_events(sdf, "c", P0.drought_threshold, P0.flood_threshold,
                           P0.min_drought_days, P0.min_flood_days)
    pairs = ref.dfaa_pairs(ev, sdf["c"], P0.max_gap_dtf, P0.max_gap_ftd)
    km = [ref.calculate_kmax(r, sdf["c"], r["DFAA Type"],
                             P0.kmax_window_dtf if r["DFAA Type"] == "DTF" else P0.kmax_window_ftd)
          for _, r in pairs.iterrows()]
    return s_ref, ev, pairs, km


def test_swap_spells_events_match_reference():
    P, dates = _series()
    s_ref, ev, pairs, km = _reference_pipeline(P, dates)
    s_fast, _ = swap(wap(P, P0.decay, P0.window)[P0.window:])
    d = dates[P0.window:]

    both = np.isfinite(s_ref) & np.isfinite(s_fast)
    assert np.max(np.abs(s_ref[both] - s_fast[both])) < 1e-7

    typ, st, en = spells(s_fast, P0)
    fast_spells = [("Drought" if t == -1 else "Flood", d[a], d[b]) for t, a, b in zip(typ, st, en)]
    assert fast_spells == list(zip(ev["Event Type"], ev["Start Date"], ev["End Date"]))

    fast = events(s_fast, P0)
    assert len(fast) == len(pairs) > 0, "synthetic series should contain DFAA events"
    for e, (_, r), (k_ref, t_ref) in zip(fast, pairs.iterrows(), km):
        assert e.kind == r["DFAA Type"]
        assert d[e.drought_start] == r["Drought Start Date"] and d[e.flood_end] == r["Flood End Date"]
        assert abs(e.drought_intensity - r["Drought Intensity"]) < 1e-9
        assert abs(e.flood_magnitude - r["Flood Magnitude"]) < 1e-7
        if k_ref is None:
            assert e.transition < 0
        else:
            assert abs(e.kmax - k_ref) < 1e-9 and d[e.transition] == t_ref


def test_merging_never_adds_spells():
    P, _ = _series(seed=5)
    s, _ = swap(wap(P)[44:])
    assert spells(s, DFAAParams(merge_gap=5))[0].size <= spells(s, P0)[0].size


def test_grid_detect_matches_single_series():
    a, b = synthetic_precip(n_years=6, seed=7), synthetic_precip(n_years=6, seed=8)
    da = xr.DataArray(np.stack([a.values, b.values], axis=1)[:, None, :], dims=("time", "lat", "lon"),
                      coords={"time": a.index, "lat": [20.0], "lon": [75.0, 75.25]})
    res = detect(da, P0)
    for j, ser in enumerate((a, b)):
        s, _ = swap(wap(ser.values)[44:])
        n_single = len(events(s, P0))
        assert int(res.annual["DFAA"].isel(lat=0, lon=j).sum()) == n_single
        assert (res.events["lon"] == da.lon.values[j]).sum() == n_single


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed:", name)
