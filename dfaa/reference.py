# -*- coding: utf-8 -*-
"""
Original day-by-day implementation used for Kumar & Arya (2025), condensed for reading
(repeated blocks moved into a helper; the logic is unchanged).

It is slow (pure Python loops over days) and is kept only to verify the fast functions in
`dfaa.core`; see tests/test_reference.py. It does not merge nearby spells, so compare it
with the core functions run with merge_gap=0.
"""
import numpy as np
import pandas as pd
import scipy.stats as stats


def calculate_WAP(precipitation, a=0.9, N=44):
    """
    Weighted Average of Precipitation (WAP) of the last day of `precipitation`.

    :param precipitation: list of daily precipitation values, oldest first, at least N+1 long.
    :param a: decay factor.
    :param N: number of preceding days considered.
    """
    if len(precipitation) < N + 1:
        raise ValueError("Precipitation data should contain at least N+1 values.")
    weights = [a ** n for n in range(N + 1)]
    recent_precipitation = precipitation[-(N + 1):]
    recent_precipitation.reverse()
    return np.dot(weights, recent_precipitation) / sum(weights)


def calculate_SWAP(WAP, beta, gamma, p0, n, count_wap_zero):
    """
    Standardized Weighted Average of Precipitation (SWAP) of one WAP value.

    :param beta: scale parameter of the gamma distribution.
    :param gamma: shape parameter of the gamma distribution.
    :param p0: probability of WAP = 0.
    :param n: number of valid WAP values.
    :param count_wap_zero: number of WAP values equal to 0.
    """
    if WAP == 0:
        px = (count_wap_zero + 1) / (2 * (n + 1))
    else:
        px = stats.gamma.cdf(WAP, a=gamma, scale=beta) * (1 - p0) + p0
    return stats.norm.ppf(px)


def _close(results, kind, start, end, series):
    results['Start Date'].append(start)
    results['End Date'].append(end)
    results['Event Type'].append(kind)
    results['Duration'].append((end - start).days + 1)
    results['Magnitude'].append(sum(series))
    results['Intensity'].append(sum(series) / len(series))


def detect_events(swap_df, col, drought_threshold=-0.5, flood_threshold=0.5, n0_drought=15, n0_flood=5):
    """Drought and flood spells of one column of a daily SWAP DataFrame (DatetimeIndex)."""
    res = {'Start Date': [], 'End Date': [], 'Event Type': [], 'Duration': [], 'Magnitude': [], 'Intensity': []}
    drought_in_progress = flood_in_progress = False
    drought_start = flood_start = None
    drought_series, flood_series = [], []

    for i in range(len(swap_df)):
        value = swap_df[col].iloc[i]
        day = swap_df.index[i]
        if value <= drought_threshold:
            if flood_in_progress:
                end = swap_df.index[i - 1]
                if (end - flood_start).days + 1 >= n0_flood:
                    _close(res, 'Flood', flood_start, end, flood_series)
                flood_in_progress, flood_series = False, []
            if not drought_in_progress:
                drought_start, drought_in_progress = day, True
            drought_series.append(value)
        elif value >= flood_threshold:
            if drought_in_progress:
                end = swap_df.index[i - 1]
                if (end - drought_start).days + 1 >= n0_drought:
                    _close(res, 'Drought', drought_start, end, drought_series)
                drought_in_progress, drought_series = False, []
            if not flood_in_progress:
                flood_start, flood_in_progress = day, True
            flood_series.append(value)
        else:
            if drought_in_progress:
                end = swap_df.index[i - 1]
                if (end - drought_start).days + 1 >= n0_drought:
                    _close(res, 'Drought', drought_start, end, drought_series)
                drought_in_progress, drought_series = False, []
            if flood_in_progress:
                end = swap_df.index[i - 1]
                if (end - flood_start).days + 1 >= n0_flood:
                    _close(res, 'Flood', flood_start, end, flood_series)
                flood_in_progress, flood_series = False, []
    return pd.DataFrame(res)


def dfaa_pairs(events_df, swap_series, n1_dtf=5, n1_ftd=15):
    """DTF and FTD events from consecutive spells (output of detect_events)."""
    rows = []
    for i in range(1, len(events_df)):
        prev, curr = events_df.iloc[i - 1], events_df.iloc[i]
        gap = (curr['Start Date'] - prev['End Date']).days
        if prev['Event Type'] == 'Drought' and curr['Event Type'] == 'Flood' and gap <= n1_dtf:
            kind, d, f = 'DTF', prev, curr
        elif prev['Event Type'] == 'Flood' and curr['Event Type'] == 'Drought' and gap <= n1_ftd:
            kind, d, f = 'FTD', curr, prev
        else:
            continue
        rows.append({
            'DFAA Type': kind,
            'Drought Start Date': d['Start Date'], 'Drought End Date': d['End Date'],
            'Drought Duration': d['Duration'],
            'Drought Intensity': swap_series[d['Start Date']:d['End Date']].mean(),
            'Drought Magnitude': swap_series[d['Start Date']:d['End Date']].sum(),
            'Flood Start Date': f['Start Date'], 'Flood End Date': f['End Date'],
            'Flood Duration': f['Duration'],
            'Flood Intensity': swap_series[f['Start Date']:f['End Date']].mean(),
            'Flood Magnitude': swap_series[f['Start Date']:f['End Date']].sum(),
            'Total Duration': (curr['End Date'] - prev['Start Date']).days,
        })
    return pd.DataFrame(rows)


def calculate_k(swap_series, te, n1):
    """K at day index te from the n1 days before and after te."""
    if te - n1 >= 0 and te + n1 < len(swap_series):
        before = swap_series.iloc[te - n1:te].sum()
        after = swap_series.iloc[te:te + n1].sum()
        return abs(after - before) / n1
    return None


def calculate_kmax(event, swap_series, event_type, n1):
    """Kmax and transition date of one DTF or FTD event (a row of dfaa_pairs)."""
    if event_type == 'DTF':
        i0 = swap_series.index.get_loc(event['Drought End Date'])
        i1 = swap_series.index.get_loc(event['Flood Start Date'])
    else:
        i0 = swap_series.index.get_loc(event['Flood End Date'])
        i1 = swap_series.index.get_loc(event['Drought Start Date'])
    k_values, dates = [], []
    for te in range(i0, i1 + 1):
        k = calculate_k(swap_series, te, n1)
        if k is not None:
            k_values.append(k)
            dates.append(swap_series.index[te])
    if k_values:
        km = max(k_values)
        return km, dates[k_values.index(km)]
    return None, None
