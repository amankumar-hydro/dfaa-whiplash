# -*- coding: utf-8 -*-
"""
dfaa: detect drought-flood abrupt alternation (DFAA, "whiplash") in daily precipitation.

Method: Kumar, A., & Arya, D. S. (2025). Spatiotemporal analysis and mechanisms of drought
flood abrupt alternation events in India. Journal of Hydrology: Regional Studies, 62, 102992.
https://doi.org/10.1016/j.ejrh.2025.102992
"""
from .core import DFAAParams, Event, events, find_runs, kmax, merge_runs, spells, swap, wap
from .grid import DFAAResult, detect, events_per_decade, open_precip, to_mm_per_day

__version__ = "0.1.0"
__all__ = ["DFAAParams", "Event", "wap", "swap", "find_runs", "merge_runs", "spells", "kmax",
           "events", "detect", "DFAAResult", "events_per_decade", "open_precip", "to_mm_per_day"]
