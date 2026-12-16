"""AP1.9-AP1.10: 15-minute grid with hold semantics, valid hours and valid days, short-gap interpolation.

Hold semantics: the data are written on change of value with a 15-minute heartbeat, so a sample is taken
to hold until the next sample, but never longer than the hold horizon (16 min for heartbeat series,
24 h for change-only series such as setpoints and states). The time-weighted bin value is computed on a
1-minute helper grid (error below one minute).
"""
from functools import lru_cache

import numpy as np
import pandas as pd


def minute_index(window) -> pd.DatetimeIndex:
    return pd.date_range(window[0], window[1], freq="1min", inclusive="left")


def silent_mask(window, silent_hours) -> np.ndarray:
    """Boolean array over the minute index of `window`: True inside an hour in which the bundle wrote nothing."""
    idx = minute_index(window)
    if silent_hours is None or len(silent_hours) == 0:
        return np.zeros(len(idx), dtype=bool)
    return np.asarray(idx.floor("h").isin(pd.DatetimeIndex(silent_hours)))


def silent_bins(silent_minutes: np.ndarray, bin_minutes: int) -> np.ndarray:
    """Boolean array over the bins: True where at least one minute of the bin is silent (see silent_mask)."""
    if silent_minutes is None or not len(silent_minutes):
        return None
    return np.asarray(silent_minutes, dtype=bool).reshape(-1, bin_minutes).any(axis=1)


def to_bins(s: pd.Series, window, hold_minutes: int, bin_minutes: int, min_cov: float, silent=None,
            silent_barrier: bool = True) -> pd.Series:
    """s: cleaned samples indexed by UTC time. Returns bin values (NaN where coverage < min_cov).
    silent: boolean mask over the minute index (see silent_mask) or a DatetimeIndex of silent minutes.
    A silent hour is a barrier: a hold never bridges it, so after the silence a series has a value only once
    a new sample arrives (during the outage the value may have changed unseen). silent_barrier=False gives the
    behaviour before 02.12.2026 (silent minutes only blanked), used only to count the effect of the fix."""
    idx = minute_index(window)
    bins = pd.date_range(window[0], window[1], freq=f"{bin_minutes}min", inclusive="left")
    if s.empty:
        return pd.Series(np.nan, index=bins)
    m = s.resample("1min").last().reindex(idx)
    mask = None
    if silent is not None and len(silent):
        mask = silent if isinstance(silent, np.ndarray) and silent.dtype == bool else m.index.isin(silent)
    if mask is not None and silent_barrier:
        # a new hold segment starts at every silent minute; the hold runs only inside a segment
        m = m.groupby(np.cumsum(mask)).ffill(limit=hold_minutes - 1)
    else:
        m = m.ffill(limit=hold_minutes - 1)
    if mask is not None:
        m[mask] = np.nan
    r = m.resample(f"{bin_minutes}min")
    val, cov = r.mean().reindex(bins), (r.count() / bin_minutes).reindex(bins)
    return val.where(cov >= min_cov)


def interpolate_short_gaps(b: pd.Series, max_bins: int, method: str = "linear", blocked=None) -> pd.Series:
    """Fill only NaN runs of length <= max_bins that lie between two valid values.
    blocked: boolean array over the bins (see silent_bins); a run that touches a blocked bin is not filled,
    so an outage of the bundle is never interpolated or held over."""
    isna = b.isna()
    if not isna.any():
        return b
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    inside = b.ffill().notna() & b.bfill().notna()
    fillable = isna & (run_len <= max_bins) & inside
    if blocked is not None:
        touches = pd.Series(np.asarray(blocked, dtype=bool), index=b.index).groupby(run_id).transform("any")
        fillable &= ~touches
    if method == "hold":
        filled = b.ffill()
    else:
        filled = b.interpolate(method="time", limit_area="inside")
    return b.where(~fillable, filled)


@lru_cache(maxsize=None)
def local_hours(d, tz: str) -> pd.DatetimeIndex:
    """The elapsed hours of local date d, as UTC hour starts: 23 on the spring DST day, 25 on the autumn DST day
    (the repeated hour is two real hours of data), 24 otherwise."""
    a = pd.Timestamp(d).tz_localize(tz)
    b = (pd.Timestamp(d) + pd.Timedelta(days=1)).tz_localize(tz)
    return pd.date_range(a, b, freq="h", inclusive="left").tz_convert("UTC")


def day_validity(b: pd.Series, tz: str, cfg: dict) -> pd.DataFrame:
    """Per local date: valid hours, longest run of invalid hours, valid flag (judged before interpolation).
    Hours are elapsed hours, so a gap is measured in real time also across a DST change. Hours that exist on the
    date but lie outside the data window count as invalid. b: 15-min bins indexed by UTC timestamp."""
    ok = b.notna()
    hour_utc = b.index.tz_convert("UTC").floor("h")
    per_hour = ok.groupby(hour_utc).sum() >= cfg["valid_hour_min_bins"]
    dates = per_hour.index.tz_convert(tz).date
    rows = []
    for d in sorted(set(dates)):
        exp = local_hours(d, tz)
        flags = per_hour.reindex(exp, fill_value=False).to_numpy()
        run = best = 0
        for f in flags:
            run = 0 if f else run + 1
            best = max(best, run)
        n_ok = int(flags.sum())
        rows.append({"local_date": d, "hours_in_day": len(exp), "valid_hours": n_ok, "max_gap_hours": best,
                     "valid": n_ok >= cfg["min_valid_hours"] and best <= cfg["max_gap_hours"]})
    return pd.DataFrame(rows)
