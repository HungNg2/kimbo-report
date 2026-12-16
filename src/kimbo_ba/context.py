"""AP1.12: site outdoor temperature and calendar.

Outdoor temperature of a site = median (per 15-min bin) of the largest group of outdoor sensors whose daily
means correlate at >= outdoor_min_corr with each other (connected component). Sensors outside the group
(e.g. a smoothed heating-curve input or a mislabelled water sensor) are dropped and listed.
"""
import numpy as np
import pandas as pd


def components(corr: pd.DataFrame, thr: float):
    nodes = list(corr.index)
    seen, comps = set(), []
    for n in nodes:
        if n in seen:
            continue
        stack, comp = [n], []
        seen.add(n)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in nodes:
                if y not in seen and pd.notna(corr.loc[x, y]) and corr.loc[x, y] >= thr:
                    seen.add(y)
                    stack.append(y)
        comps.append(comp)
    return comps


def site_outdoor(bins_by_dp: dict, dp_site: dict, tz: str, thr: float, detrend_days: int = 0,
                 min_diurnal_ratio: float = 0.0):
    """bins_by_dp: datapoint_id -> 15-min Series (UTC). Returns (site series dict, membership table).
    With detrend_days > 0 the correlation uses daily means minus their centred rolling mean, so that over a
    long window the common seasonal trend does not make every temperature sensor correlate.
    A member must also show at least min_diurnal_ratio x the median daily swing of the group: a sensor in a
    sheltered or partly indoor position follows the weather from day to day but with a damped daily cycle."""
    rows, site_series = [], {}
    for site in sorted(set(dp_site.values())):
        ids = [i for i, s in dp_site.items() if s == site and i in bins_by_dp]
        if not ids:
            continue
        frame = pd.DataFrame({i: bins_by_dp[i] for i in ids})
        loc = frame.copy()
        loc.index = loc.index.tz_convert(tz)
        daily = loc.groupby(loc.index.date).mean()
        dmin = loc.groupby(loc.index.date).min()
        dmax = loc.groupby(loc.index.date).max()
        diurnal = (dmax - dmin).median()
        basis = daily
        if detrend_days:
            basis = daily.copy()
            basis.index = pd.to_datetime(basis.index)
            basis = basis.asfreq("D")
            basis = basis - basis.rolling(detrend_days, center=True, min_periods=detrend_days // 2 + 1).mean()
        corr = basis.corr(min_periods=10)
        comps = components(corr, thr)
        def swing(c):
            """Median daily swing of a component; -inf if no member has data (a NaN would make the order of
            equally large components arbitrary)."""
            v = np.array([diurnal[i] for i in c], dtype=float)
            return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else -np.inf

        comps.sort(key=lambda c: (len(c), swing(c)), reverse=True)
        group = comps[0]
        if min_diurnal_ratio and len(group) > 1:
            ref = float(np.nanmedian([diurnal[i] for i in group]))
            group = [i for i in group if diurnal[i] >= min_diurnal_ratio * ref] or group
        site_series[site] = frame[group].median(axis=1, skipna=True)
        for i in ids:
            rows.append({"site": site, "datapoint_id": i, "in_group": i in group,
                         "daily_mean": float(daily[i].mean()), "median_diurnal_range": float(diurnal[i]),
                         "group_size": len(group)})
    return site_series, pd.DataFrame(rows)


def context_day(site_series: dict, tz: str, holidays: dict, dates, sites=None, nationwide=(),
                possible_regional=()) -> pd.DataFrame:
    """One row per site and local date. Sites without an outdoor sensor still get their calendar rows.
    is_holiday: nationwide holidays plus site-specific ones (none since D-40, the federal states are unknown);
    possible_regional_holiday: a holiday in some federal states only (context, never a holiday flag)."""
    rows = []
    for site in sorted(set(site_series) | set(sites or [])):
        s = site_series.get(site, pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
        loc = s.copy()
        loc.index = loc.index.tz_convert(tz)
        g = loc.groupby(loc.index.date)
        stat = pd.DataFrame({"T_out_mean": g.mean(), "T_out_min": g.min(), "T_out_max": g.max(),
                             "T_out_bins": g.count()})
        hol = set(pd.to_datetime(list(nationwide) + list(holidays.get(site, []))).date)
        reg = set(pd.to_datetime(list(possible_regional)).date)
        for d in dates:
            r = stat.loc[d] if d in stat.index else None
            ok = r is not None and r.T_out_bins >= 80
            ts = pd.Timestamp(d)
            rows.append({"site": site, "local_date": d,
                         "T_out_mean": r.T_out_mean if ok else np.nan,
                         "T_out_min": r.T_out_min if ok else np.nan,
                         "T_out_max": r.T_out_max if ok else np.nan,
                         "weekday": ts.day_name(), "is_weekend": ts.dayofweek >= 5, "is_holiday": d in hol,
                         "possible_regional_holiday": d in reg and d not in hol})
    return pd.DataFrame(rows)
