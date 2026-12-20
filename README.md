# dfaa-whiplash

**Detect drought–flood abrupt alternation (DFAA) — hydroclimatic whiplash — in daily precipitation.**

A drought that ends in a flood within days, or a flood that gives way to a drought, does more damage than either extreme alone. This package finds such switches in any daily precipitation series or grid (station data, gridded observations, reanalysis or climate-model output) and describes each event by its timing, duration, intensity and abruptness.

It is the method of:

> Kumar, A., & Arya, D. S. (2025). Spatiotemporal analysis and mechanisms of drought flood abrupt alternation events in India. *Journal of Hydrology: Regional Studies*, 62, 102992. https://doi.org/10.1016/j.ejrh.2025.102992

where it was applied to 122 years (1901–2022) of 0.25° daily rainfall from the India Meteorological Department.

![Drought and flood spells and a drought-to-flood transition in a synthetic series](docs/demo.png)

## Method

| Step | What is computed | Default |
|---|---|---|
| 1. WAP | Weighted average of precipitation: WAP(t) = Σ aⁿ P(t−n) / Σ aⁿ over n = 0…N | a = 0.9, N = 44 days |
| 2. SWAP | WAP standardised per cell: gamma fit (method of moments), zero-WAP adjustment, standard normal quantile | — |
| 3. Spells | Drought day: SWAP ≤ −0.5; flood day: SWAP ≥ +0.5. Same-type spells up to `merge_gap` days apart are joined if the joined mean still passes the threshold | drought ≥ 15 days, flood ≥ 5 days, merge gap 5 days |
| 4. Events | **DTF**: flood starts within 5 days of a drought's end. **FTD**: drought starts within 15 days of a flood's end | — |
| 5. Abruptness | K(t) = \|Σ SWAP over n₁ days from t − Σ over n₁ days before t\| / n₁; Kmax is its largest value between the two spells, and the day of Kmax is the transition date | n₁ = 5 (DTF), 15 (FTD) |

The WAP/SWAP index follows Lu (2009). Every setting is a field of `DFAAParams` and can be changed.

## Install

```bash
git clone https://github.com/amankumar-hydro/dfaa-whiplash.git
cd dfaa-whiplash
pip install -r requirements.txt
```

## Use

**Python**

```python
import xarray as xr
from dfaa import DFAAParams, detect, events_per_decade, open_precip

pr = open_precip("IMD_rain_1950_2022.nc")                  # converted to mm/day
res = detect(pr, DFAAParams(), start="1951-01-01")         # 1950 spins up WAP

res.events.head()                # one row per event: type, dates, durations, intensities, Kmax
res.annual["DFAA"]               # yearly counts per grid cell (xarray)
events_per_decade(res)["DTF"]    # map of drought-to-flood events per decade
```

For a single series, `dfaa.wap`, `dfaa.swap` and `dfaa.events` work directly on NumPy arrays.

**Command line**

```bash
python run_dfaa.py IMD_rain_1950_2022.nc --start 1951-01-01 --end 2022-12-31 --out results --plot
```

This writes `events.csv`, `annual_counts.nc`, `events_per_decade.csv`, `params.json` and, with `--plot`, a map of DFAA events per decade.

**Demo** (synthetic data, no download needed): `python examples/synthetic_demo.py`

## Data

No data are included. The code reads any NetCDF file with a daily time axis, for example:

- IMD 0.25° gridded rainfall (download with [`imdlib`](https://pypi.org/project/imdlib/))
- ERA5 daily precipitation from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
- Bias-corrected CMIP6 projections, e.g. Mishra et al. (2020) for South Asia

Units are read from the `units` attribute (m, kg m⁻² s⁻¹ and mm are recognised).

## Verification

`dfaa/reference.py` keeps the original day-by-day code used for the paper. The tests check that the fast vectorised functions reproduce it exactly (WAP, SWAP, spells, events and Kmax):

```bash
python -m pytest tests
```

## Citation

If you use this code, please cite the paper above. Citation metadata is in [`CITATION.cff`](CITATION.cff).

## References

- Lu, E. (2009). Determining the start, duration, and strength of flood and drought with daily precipitation: Rationale. *Geophysical Research Letters*, 36, L12707. https://doi.org/10.1029/2009GL038817
- Mishra, V., Bhatia, U., & Tiwari, A. D. (2020). Bias-corrected climate projections for South Asia from Coupled Model Intercomparison Project-6. *Scientific Data*, 7, 338. https://doi.org/10.1038/s41597-020-00681-1

## Author

Aman Kumar, Department of Hydrology, Indian Institute of Technology Roorkee · [ORCID](https://orcid.org/0000-0002-5657-6776) · [Google Scholar](https://scholar.google.com/citations?hl=en&user=6ObshosAAAAJ)

Released under the [MIT License](LICENSE).
