# -*- coding: utf-8 -*-
"""
Demo on synthetic data: compute SWAP, find drought and flood spells and DFAA events,
and draw them. Writes docs/demo.png.

Run:  python examples/synthetic_demo.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import xarray as xr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dfaa import DFAAParams, detect, spells  # noqa: E402
from dfaa.synthetic import synthetic_precip  # noqa: E402

p = synthetic_precip(n_years=12, seed=11)
da = xr.DataArray(p.values, dims="time", coords={"time": p.index}, attrs={"units": "mm"})
params = DFAAParams()
res = detect(da, params)
print(res.events[["type", "drought_start", "drought_end", "flood_start", "flood_end", "kmax"]]
      .to_string(index=False))

# Plot three years around the first drought-to-flood event
s = res.swap.to_series()
first = res.events[res.events["type"] == "DTF"].iloc[0]
y = first["year"]
win = s[f"{y - 1}-01-01":f"{y + 1}-12-31"]
pr = p[win.index[0]:win.index[-1]]
typ, st, en = spells(s.values, params)

fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True,
                               gridspec_kw={"height_ratios": [1, 2]})
ax0.bar(pr.index, pr.values, width=1.0, color="#4a6fa5")
ax0.set_ylabel("Rain (mm/day)")
ax0.set_title("Drought-flood abrupt alternation in a synthetic daily series")
ax1.plot(win.index, win.values, color="#222222", lw=0.9)
ax1.axhline(params.flood_threshold, color="#257de0", lw=0.8, ls="--")
ax1.axhline(params.drought_threshold, color="#d9822b", lw=0.8, ls="--")
for t, a, b in zip(typ, st, en):
    if s.index[a] > win.index[-1] or s.index[b] < win.index[0]:
        continue
    ax1.axvspan(s.index[a], s.index[b], color="#d9822b" if t == -1 else "#257de0", alpha=0.18, lw=0)
for _, e in res.events.iterrows():
    if win.index[0] <= e["transition_date"] <= win.index[-1]:
        ax1.axvline(e["transition_date"], color="#c0392b", lw=1.2)
        ax1.annotate(e["type"], (e["transition_date"], 2.6), color="#c0392b", fontsize=9,
                     ha="center", annotation_clip=False)
ax1.set_ylabel("SWAP")
ax1.set_ylim(-3, 3)
ax1.text(0.005, 0.03, "orange: drought spells   blue: flood spells   red: transition (Kmax)",
         transform=ax1.transAxes, fontsize=8, color="#555555")
for ax in (ax0, ax1):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
out = os.path.join(ROOT, "docs", "demo.png")
fig.savefig(out, dpi=150)
print("saved", out)
