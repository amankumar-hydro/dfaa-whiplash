# -*- coding: utf-8 -*-
"""
Core DFAA functions: WAP, SWAP, drought and flood spells, drought-to-flood (DTF) and
flood-to-drought (FTD) pairing, and the abruptness index Kmax.

These are vectorised versions of the day-by-day code used for Kumar & Arya (2025).
`dfaa.reference` keeps that original implementation, and `tests/test_reference.py`
checks that both give the same answer.
"""
from dataclasses import asdict, dataclass
from typing import List, NamedTuple, Tuple

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class DFAAParams:
    """Method settings. The defaults follow Kumar & Arya (2025)."""

    decay: float = 0.9               # a: the day n days back gets weight a**n in WAP
    window: int = 44                 # N: earlier days in WAP (N + 1 days in total)
    drought_threshold: float = -0.5  # drought day: SWAP <= this value
    flood_threshold: float = 0.5     # flood day: SWAP >= this value
    min_drought_days: int = 15       # shortest drought spell (days)
    min_flood_days: int = 5          # shortest flood spell (days)
    max_gap_dtf: int = 5             # the flood must start within this many days of the drought end
    max_gap_ftd: int = 15            # the drought must start within this many days of the flood end
    kmax_window_dtf: int = 5         # days on each side of the transition day used for K (DTF)
    kmax_window_ftd: int = 15        # the same for FTD
    merge_gap: int = 5               # join two spells of the same type this close; 0 = no merging

    def as_dict(self):
        return asdict(self)


class Event(NamedTuple):
    """One DFAA event. Day values are indices into the SWAP series."""

    kind: str                 # "DTF" (drought to flood) or "FTD" (flood to drought)
    drought_start: int
    drought_end: int
    drought_intensity: float  # mean SWAP over the drought spell
    drought_magnitude: float  # sum of SWAP over the drought spell
    flood_start: int
    flood_end: int
    flood_intensity: float    # mean SWAP over the flood spell
    flood_magnitude: float    # sum of SWAP over the flood spell
    gap: int                  # start of the second spell minus end of the first (days)
    kmax: float               # abruptness: the largest K(t) between the two spells
    transition: int           # day index of Kmax (-1 when not computed)
    first_start: int          # start of the first spell (assigns the event to a year)


# ---------------------------------------------------------------------------- index
def wap(precip, decay=0.9, window=44):
    """
    Weighted average of precipitation (WAP) for every day.

    precip : array (days, ...) of daily precipitation in mm, oldest day first.
    Returns an array of the same shape. The first `window` days are NaN.
    WAP(t) = sum_{n=0..N} a**n * P(t - n) / sum_{n=0..N} a**n
    """
    P = np.asarray(precip, dtype=float)
    one_d = P.ndim == 1
    if one_d:
        P = P[:, None]
    T = P.shape[0]
    out = np.full(P.shape, np.nan)
    if T > window:
        w = decay ** np.arange(window + 1)
        acc = np.zeros((T - window,) + P.shape[1:])
        for n in range(window + 1):
            acc += w[n] * P[window - n:T - n]   # weight a**n on the day n days before today
        out[window:] = acc / w.sum()
    return out[:, 0] if one_d else out


def swap(wap_values):
    """
    Standardised WAP (SWAP).

    For each cell, a gamma distribution is fitted to all valid WAP values by the method of
    moments, the share of zero-WAP days is handled as in the standardised precipitation
    index, and the probability is turned into a standard normal value.
    Days with probability above 0.5 use the upper-tail form
    norm.isf((1 - p0) * gamma.sf(x)), which gives the same number as norm.ppf but does not
    round to infinity on very wet days.

    Returns (swap_values, fit) where fit holds the gamma shape and scale, p0 and counts.
    """
    W = np.asarray(wap_values, dtype=float)
    shape_in = W.shape
    W2 = W.reshape(shape_in[0], -1)
    T, G = W2.shape
    S = np.full(W2.shape, np.nan)
    fit = {k: np.full(G, np.nan) for k in ("shape", "scale", "p0", "n_valid", "n_zero")}
    for g in range(G):
        w = W2[:, g]
        ok = np.isfinite(w)
        x = w[ok]
        n = x.size
        if n < 3:
            continue
        mean, var = x.mean(), x.var(ddof=1)
        if not (mean > 0 and var > 0):
            continue
        scale, shp = var / mean, mean ** 2 / var
        zero = x == 0
        n_zero = int(zero.sum())
        p0 = n_zero / n
        s = np.empty(n)
        s[zero] = stats.norm.ppf((n_zero + 1) / (2 * (n + 1)))
        xp = x[~zero]
        px = stats.gamma.cdf(xp, a=shp, scale=scale) * (1 - p0) + p0
        z = stats.norm.ppf(px)
        up = px > 0.5
        if up.any():
            z[up] = stats.norm.isf((1 - p0) * stats.gamma.sf(xp[up], a=shp, scale=scale))
        s[~zero] = z
        col = np.full(T, np.nan)
        col[ok] = s
        S[:, g] = col
        fit["shape"][g], fit["scale"][g], fit["p0"][g] = shp, scale, p0
        fit["n_valid"][g], fit["n_zero"][g] = n, n_zero
    S = S.reshape(shape_in)
    fit = {k: (v[0] if len(shape_in) == 1 else v.reshape(shape_in[1:])) for k, v in fit.items()}
    return S, fit


# ---------------------------------------------------------------------------- spells
def find_runs(s, p=DFAAParams()):
    """Raw drought (-1) and flood (+1) runs of a SWAP series. NaN days count as neutral."""
    s = np.asarray(s, dtype=float)
    state = np.zeros(s.size, dtype=np.int8)
    state[s <= p.drought_threshold] = -1
    state[s >= p.flood_threshold] = 1
    edges = np.flatnonzero(np.diff(state)) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges - 1, [s.size - 1]))
    typ = state[starts].astype(int)
    keep = typ != 0
    return typ[keep], starts[keep], ends[keep]


def merge_runs(typ, st, en, s, p=DFAAParams()):
    """
    Join two runs of the same type, with no run of the other type between them, when the
    second starts within `merge_gap` days of the end of the first and the mean SWAP over
    the joined span still passes the drought or flood threshold.
    """
    if p.merge_gap <= 0 or typ.size == 0:
        return typ, st, en
    t_out, s_out, e_out = [typ[0]], [st[0]], [en[0]]
    for k in range(1, typ.size):
        if typ[k] == t_out[-1] and (st[k] - e_out[-1]) <= p.merge_gap:
            m = s[s_out[-1]:en[k] + 1].mean()
            if np.isfinite(m) and ((typ[k] == -1 and m <= p.drought_threshold)
                                   or (typ[k] == 1 and m >= p.flood_threshold)):
                e_out[-1] = en[k]
                continue
        t_out.append(typ[k])
        s_out.append(st[k])
        e_out.append(en[k])
    return np.array(t_out), np.array(s_out), np.array(e_out)


def spells(s, p=DFAAParams()) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Valid drought and flood spells: (type, start, end), type -1 = drought, +1 = flood.
    A spell still running on the last day is not closed and is left out.
    """
    s = np.asarray(s, dtype=float)
    typ, st, en = find_runs(s, p)
    typ, st, en = merge_runs(typ, st, en, s, p)
    dur = en - st + 1
    ok = ((typ == -1) & (dur >= p.min_drought_days)) | ((typ == 1) & (dur >= p.min_flood_days))
    ok &= en < s.size - 1
    return typ[ok], st[ok], en[ok]


# ---------------------------------------------------------------------------- events
def kmax(s, i0, i1, n1):
    """
    Abruptness of a transition: Kmax and its day index.
    K(t) = |sum of the n1 days from t - sum of the n1 days before t| / n1, for t from i0 to i1.
    The first maximum wins.
    """
    best, best_t = np.nan, -1
    T = s.size
    for t in range(i0, i1 + 1):
        if t - n1 >= 0 and t + n1 < T:
            k = abs(np.nansum(s[t:t + n1]) - np.nansum(s[t - n1:t])) / n1
            if best_t < 0 or k > best:
                best, best_t = k, t
    return best, best_t


def events(s, p=DFAAParams(), with_kmax=True) -> List[Event]:
    """All DTF and FTD events of one SWAP series."""
    s = np.asarray(s, dtype=float)
    typ, st, en = spells(s, p)
    out = []
    for k in range(typ.size - 1):
        t1, t2 = typ[k], typ[k + 1]
        gap = int(st[k + 1] - en[k])
        if t1 == -1 and t2 == 1 and gap <= p.max_gap_dtf:
            kind, n1, d, f = "DTF", p.kmax_window_dtf, k, k + 1
        elif t1 == 1 and t2 == -1 and gap <= p.max_gap_ftd:
            kind, n1, d, f = "FTD", p.kmax_window_ftd, k + 1, k
        else:
            continue
        seg_d = s[st[d]:en[d] + 1]
        seg_f = s[st[f]:en[f] + 1]
        km, te = kmax(s, en[k], st[k + 1], n1) if with_kmax else (np.nan, -1)
        out.append(Event(kind, int(st[d]), int(en[d]), float(np.nanmean(seg_d)), float(np.nansum(seg_d)),
                         int(st[f]), int(en[f]), float(np.nanmean(seg_f)), float(np.nansum(seg_f)),
                         gap, float(km), int(te), int(st[k])))
    return out
