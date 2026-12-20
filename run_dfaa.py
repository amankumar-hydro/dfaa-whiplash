# -*- coding: utf-8 -*-
"""
Detect DFAA events in a NetCDF file of daily precipitation.

Example (IMD 0.25 deg rainfall, 1951-2022, with 1950 as WAP spin-up):
    python run_dfaa.py IMD_rain_1950_2022.nc --start 1951-01-01 --end 2022-12-31 --out results --plot

Outputs in --out:
    events.csv            one row per drought-to-flood (DTF) or flood-to-drought (FTD) event
    annual_counts.nc      yearly DTF, FTD and DFAA counts per cell
    events_per_decade.csv mean events per decade per cell
    params.json           method settings used
    swap.nc               daily SWAP (with --save-swap)
    dfaa_per_decade.png   map of DFAA events per decade (with --plot, gridded data only)
"""
import argparse
import json
import os
import time

from dfaa import DFAAParams, detect, events_per_decade, open_precip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="NetCDF file of daily precipitation")
    ap.add_argument("--var", default=None, help="variable name (needed if the file has several)")
    ap.add_argument("--start", default=None, help="first day of the analysis, e.g. 1951-01-01")
    ap.add_argument("--end", default=None, help="last day of the analysis, e.g. 2022-12-31")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--merge-gap", type=int, default=DFAAParams.merge_gap,
                    help="join same-type spells this many days apart (0 = off)")
    ap.add_argument("--no-kmax", action="store_true", help="skip the abruptness index (faster)")
    ap.add_argument("--save-swap", action="store_true", help="also write daily SWAP to swap.nc")
    ap.add_argument("--plot", action="store_true", help="draw a map of DFAA events per decade")
    a = ap.parse_args(argv)

    t0 = time.time()
    params = DFAAParams(merge_gap=a.merge_gap)
    da = open_precip(a.input, a.var)
    res = detect(da, params, start=a.start, end=a.end, with_kmax=not a.no_kmax)
    os.makedirs(a.out, exist_ok=True)

    res.events.to_csv(os.path.join(a.out, "events.csv"), index=False)
    res.annual.to_netcdf(os.path.join(a.out, "annual_counts.nc"))
    per_dec = events_per_decade(res)
    per_dec.to_dataframe().reset_index().to_csv(os.path.join(a.out, "events_per_decade.csv"), index=False)
    with open(os.path.join(a.out, "params.json"), "w") as f:
        json.dump({**params.as_dict(), "input": os.path.basename(a.input),
                   "start": str(res.swap[res.swap.dims[0]].values[0])[:10],
                   "end": str(res.swap[res.swap.dims[0]].values[-1])[:10]}, f, indent=2)
    if a.save_swap:
        res.swap.astype("float32").to_netcdf(os.path.join(a.out, "swap.nc"))
    if a.plot and per_dec["DFAA"].ndim == 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        field = per_dec["DFAA"].where(res.fit["n_valid"] > 0)
        field.plot(ax=ax, cmap="viridis", cbar_kwargs={"label": "DFAA events per decade"})
        ax.set_title("Drought-flood abrupt alternation")
        fig.savefig(os.path.join(a.out, "dfaa_per_decade.png"), dpi=200, bbox_inches="tight")

    n_dtf = int((res.events["type"] == "DTF").sum()) if len(res.events) else 0
    print(f"{len(res.events)} events ({n_dtf} DTF, {len(res.events) - n_dtf} FTD) "
          f"written to {a.out} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
