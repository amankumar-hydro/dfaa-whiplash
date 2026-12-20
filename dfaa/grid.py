# -*- coding: utf-8 -*-
"""Run DFAA detection over a daily precipitation dataset held in xarray."""
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
import xarray as xr

from .core import DFAAParams, Event, events, swap, wap

TIME_NAMES = ("time", "valid_time", "TIME", "t", "date")


class DFAAResult(NamedTuple):
    swap: xr.DataArray     # daily SWAP over the analysis period
    events: pd.DataFrame   # one row per DTF or FTD event
    annual: xr.Dataset     # yearly counts of DTF, FTD and all DFAA events
    fit: xr.Dataset        # gamma fit used for SWAP (shape, scale, p0, counts)


def find_time_dim(da):
    for name in TIME_NAMES:
        if name in da.dims:
            return name
    raise ValueError(f"No time dimension found; dims are {da.dims}. Pass time_dim=...")


def to_mm_per_day(da):
    """Convert precipitation to mm/day using the units attribute; negative values become 0."""
    units = str(da.attrs.get("units", "")).strip().lower()
    if units in ("m", "metre", "meter", "m of water equivalent", "m/day", "m day-1", "m d-1"):
        da = da * 1000.0
    elif units in ("kg m-2 s-1", "kg/m2/s", "kg m**-2 s**-1", "mm/s", "mm s-1"):
        da = da * 86400.0
    da = da.where(~(da < 0), 0.0)
    da.attrs["units"] = "mm/day"
    return da


def open_precip(path, var=None):
    """Open a NetCDF file of daily precipitation and return it in mm/day."""
    ds = xr.open_dataset(path)
    if var is None:
        names = list(ds.data_vars)
        if len(names) != 1:
            raise ValueError(f"The file has several variables {names}; choose one with var=...")
        var = names[0]
    return to_mm_per_day(ds[var])


def detect(da, params: DFAAParams = DFAAParams(), start: Optional[str] = None,
           end: Optional[str] = None, time_dim: Optional[str] = None,
           with_kmax: bool = True) -> DFAAResult:
    """
    Detect DFAA events in every cell of `da`.

    da     : daily precipitation in mm/day, with a time dimension and any spatial dimensions
             (e.g. lat, lon), or a single series with time only.
    start  : first day of the analysis, e.g. "1951-01-01". Days before it are used only to
             spin up WAP, and at least `params.window` of them are needed. With start=None
             the first `params.window` days are the spin-up.
    end    : last day of the analysis (default: the last day in `da`).
    The gamma distribution for SWAP is fitted to the analysis period.
    """
    time_dim = time_dim or find_time_dim(da)
    da = da.sortby(time_dim)
    if end is not None:
        da = da.sel({time_dim: slice(None, pd.Timestamp(end))})
    times = pd.DatetimeIndex(da[time_dim].values).normalize()
    full = pd.date_range(times[0], times[-1], freq="D")
    if len(full) != len(times) or not (full == times).all():
        raise ValueError("The time axis must be daily, with no missing or repeated days.")
    i0 = params.window if start is None else int(np.searchsorted(times, pd.Timestamp(start)))
    if i0 < params.window:
        raise ValueError(f"WAP needs {params.window} days before the analysis start; found {i0}.")

    sdims = [d for d in da.dims if d != time_dim]
    da = da.transpose(time_dim, *sdims)
    sp_shape = da.shape[1:]
    sp_coords = {d: da[d].values for d in sdims}
    P = da.values.astype(float).reshape(da.shape[0], -1)

    S, fit = swap(wap(P, params.decay, params.window)[i0:])
    dates = times[i0:]
    years = dates.year.values
    y0, n_years = int(years[0]), int(years[-1] - years[0] + 1)
    G = S.shape[1]
    annual = {k: np.zeros((n_years, G), dtype=np.int32) for k in ("DTF", "FTD")}
    rows = []
    for g in range(G):
        s = S[:, g]
        if not np.isfinite(s).any():
            continue
        for ev in events(s, params, with_kmax):
            annual[ev.kind][years[ev.first_start] - y0, g] += 1
            rows.append((g,) + tuple(ev))
    annual["DFAA"] = annual["DTF"] + annual["FTD"]

    swap_da = xr.DataArray(S.reshape((len(dates),) + sp_shape), dims=(time_dim, *sdims),
                           coords={time_dim: dates, **sp_coords}, name="swap",
                           attrs={"long_name": "standardised weighted average of precipitation"})
    ann = xr.Dataset({k: (("year", *sdims), annual[k].reshape((n_years,) + sp_shape))
                      for k in ("DTF", "FTD", "DFAA")},
                     coords={"year": np.arange(y0, y0 + n_years), **sp_coords})
    fit_ds = xr.Dataset({k: (tuple(sdims), np.asarray(v).reshape(sp_shape)) for k, v in fit.items()},
                        coords=sp_coords)
    fit_ds.attrs.update({k: str(v) for k, v in params.as_dict().items()})
    return DFAAResult(swap_da, _catalogue(rows, dates, sdims, sp_shape, sp_coords), ann, fit_ds)


def _catalogue(rows, dates, sdims, sp_shape, sp_coords):
    cols = ["cell"] + list(Event._fields)
    ev = pd.DataFrame(rows, columns=cols)
    d = dates.values
    out = pd.DataFrame({"cell": ev["cell"].astype(int)})
    if sdims and len(ev):
        idx = np.unravel_index(ev["cell"].values, sp_shape)
        for dim, ii in zip(sdims, idx):
            out[dim] = sp_coords[dim][ii]
    if not len(ev):
        return out
    out["type"] = ev["kind"]
    out["year"] = dates.year.values[ev["first_start"].values]
    for part in ("drought", "flood"):
        st, en = ev[f"{part}_start"].values, ev[f"{part}_end"].values
        out[f"{part}_start"] = d[st]
        out[f"{part}_end"] = d[en]
        out[f"{part}_days"] = en - st + 1
        out[f"{part}_intensity"] = ev[f"{part}_intensity"].values
        out[f"{part}_magnitude"] = ev[f"{part}_magnitude"].values
    out["gap_days"] = ev["gap"].values
    out["kmax"] = ev["kmax"].values
    te = ev["transition"].values
    out["transition_date"] = pd.to_datetime(np.where(te >= 0, d[np.clip(te, 0, None)], np.datetime64("NaT")))
    return out


def events_per_decade(result: DFAAResult) -> xr.Dataset:
    """Mean number of DTF, FTD and DFAA events per decade in each cell."""
    n_years = result.annual.sizes["year"]
    return result.annual.sum("year") / n_years * 10.0
