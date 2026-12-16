"""AP2.1-AP2.4 for AHUs: daily descriptors (representation A) and hourly shape (representation B).

Input of both functions: the 15-min bins of ONE unit (UTC index) with the columns T_sup, T_ext, FAN, as AP1
writes them to unit_ts (cleaned, short gaps interpolated; NaN where unknown). Methodology Plan v2:
  AP2.1/AP2.2 (D-34): run time in real time = number of 15-min bins with FAN > 5 % x 0.25 h; schedule features on
         every day, on-only features only over running bins and only on days with >= 2 h running; missing fan
         data is never taken as "off".
  AP2.3: hourly means on the local 24-hour grid; on the DST days the repeated hour is averaged and the missing
         hour interpolated; fan-off hours (every known bin <= 5 %) are marked for the scaling step (D-34).
  AP2.4 (Q4): a day is flat when the within-day range of the main channel (hourly means) is below 1 K.

Water loops (heating stage, D-44; definitions H-1..H-4 of config/preregistration_heating.yaml): loop_day_features
gives representation A over the whole valid day (no on-only part); hourly_profile(..., fan=None) gives B from the
channels F and R without a fan-off rule.
"""
import numpy as np
import pandas as pd

SCHEDULE = ["ON_hours", "ON_first", "ON_last", "ON_night", "FAN_starts"]
ON_ONLY = ["FAN_mean_on", "SUP_mean_on", "SUP_std_on", "SUP_p95_on", "EXT_mean_on", "DIF_mean_on", "DIF_std_on"]
FEATURES_A = SCHEDULE + ON_ONLY           # order = Q5 priority ("simpler meaning first", AP2.6)
LOOP_FEATURES_A = ["F_mean", "F_std", "F_p05", "F_p95", "F_ramp", "F_daynight", "R_mean", "R_std", "R_p05", "R_p95",
                   "R_ramp", "D_std", "D_p95", "D_low"]   # order = Q5 priority (heating file)
BIN_H = 0.25
NIGHT = (22, 6)                            # local hours 22-24 and 0-6


def _regular(w: pd.DataFrame) -> pd.DataFrame:
    """Reindex to a gap-free 15-min grid, so that 'the previous bin' is the previous quarter hour."""
    if w.empty:
        return w
    full = pd.date_range(w.index.min(), w.index.max(), freq="15min")
    return w.reindex(full)


def ahu_day_features(w: pd.DataFrame, tz: str, fan_pct: float = 5.0, min_run_h: float = 2.0) -> pd.DataFrame:
    """Descriptors of representation A, one row per local date present in `w`.

    ON_hours    running bins x 0.25 h (bins with unknown fan state count neither as on nor off)
    ON_first    local clock time (h) at which the first running bin of the day starts; NaN if it never runs
    ON_last     local clock time (h) at which the last running bin ends; NaN if it never runs
    ON_night    running hours between 22:00 and 06:00 local
    FAN_starts  bins that run while the last KNOWN state before them was off; this includes a start at 00:00 after
                an evening that ended off. Unknown bins in between do not create a stop.
    on-only     FAN_mean_on, SUP_mean_on, SUP_std_on, SUP_p95_on, EXT_mean_on, DIF_mean_on, DIF_std_on (DIF =
                T_ext - T_sup) over running bins; NaN on days with < min_run_h running (no median fill, D-34).
                Standard deviations are population values (ddof = 0); p95 uses linear interpolation.
    """
    w = _regular(w)
    loc = w.index.tz_convert(tz)
    fan = w["FAN"].to_numpy(dtype=float)
    known = ~np.isnan(fan)
    on = known & (fan > fan_pct)
    state = pd.Series(np.where(known, on.astype(float), np.nan), index=w.index)
    prev = state.shift(1).ffill().to_numpy()          # last known state before each bin
    start = on & (prev == 0.0)
    clock = loc.hour.to_numpy() + loc.minute.to_numpy() / 60.0
    night = (loc.hour.to_numpy() >= NIGHT[0]) | (loc.hour.to_numpy() < NIGHT[1])
    sup, ext = w["T_sup"].to_numpy(dtype=float), w["T_ext"].to_numpy(dtype=float)
    dif = ext - sup
    rows = []
    for d, ix in pd.Series(np.arange(len(w))).groupby(np.asarray(loc.date)).groups.items():
        ix = np.asarray(ix)
        o = on[ix]
        run_h = o.sum() * BIN_H
        r = {"local_date": d, "ON_hours": run_h,
             "ON_first": clock[ix][o].min() if o.any() else np.nan,
             "ON_last": (clock[ix][o] + BIN_H).max() if o.any() else np.nan,
             "ON_night": (o & night[ix]).sum() * BIN_H,
             "FAN_starts": int(start[ix].sum())}
        long_run = run_h >= min_run_h
        oi = ix[o]

        def on_stat(x, f):
            v = x[oi]
            v = v[~np.isnan(v)]
            return f(v) if long_run and len(v) else np.nan

        r.update({"FAN_mean_on": on_stat(fan, np.mean),
                  "SUP_mean_on": on_stat(sup, np.mean), "SUP_std_on": on_stat(sup, np.std),
                  "SUP_p95_on": on_stat(sup, lambda v: np.percentile(v, 95)),
                  "EXT_mean_on": on_stat(ext, np.mean),
                  "DIF_mean_on": on_stat(dif, np.mean), "DIF_std_on": on_stat(dif, np.std)})
        rows.append(r)
    return pd.DataFrame(rows).set_index("local_date")[FEATURES_A]


def _max_nan_run(a: np.ndarray) -> np.ndarray:
    """Longest run of NaN along axis 1."""
    best, run = np.zeros(len(a), int), np.zeros(len(a), int)
    for j in range(a.shape[1]):
        run = np.where(np.isnan(a[:, j]), run + 1, 0)
        best = np.maximum(best, run)
    return best


def hourly_profile(w: pd.DataFrame, tz: str, channels: list, fan_pct: float = 5.0, fan: str | None = "FAN"):
    """Representation B before scaling, one row per local date present in `w`.

    Returns (profile, fan_off, missing_run):
      profile      columns (channel, local hour 0..23): hourly means; a repeated hour (autumn DST) is averaged,
                   a missing hour interpolated linearly along the day (at the edges: nearest value)
      fan_off      local date x hour: True when the hour has fan data and every known bin is <= fan_pct;
                   all False when fan is None (water loops: no fan-off rule)
      missing_run  local date -> longest run of hours without data in any channel (before interpolation); the
                   caller keeps only days whose run is <= 3 h (AP2.3)
    """
    loc = w.index.tz_convert(tz)
    key = [np.asarray(loc.date), loc.hour]
    hours = range(24)
    g = w[channels].groupby(key)
    mean = g.mean()
    dates = sorted(set(key[0]))
    full = pd.MultiIndex.from_product([dates, hours])
    parts, runs = [], []
    for c in channels:
        m = mean[c].reindex(full).unstack()
        m = m.reindex(columns=hours)
        runs.append(_max_nan_run(m.to_numpy(dtype=float)))
        parts.append(m.interpolate(axis=1, limit_direction="both"))
    prof = pd.concat(parts, axis=1, keys=channels)
    if fan is None:
        fan_off = pd.DataFrame(False, index=prof.index, columns=list(hours))
    else:
        fmax = w[fan].groupby(key).max().reindex(full).unstack().reindex(columns=hours)
        fcnt = w[fan].groupby(key).count().reindex(full).unstack().reindex(columns=hours).fillna(0)
        fan_off = (fcnt > 0) & (fmax <= fan_pct)
    missing = pd.Series(np.max(runs, axis=0), index=prof.index)
    return prof, fan_off, missing


def flat_share(prof: pd.DataFrame, main: str, flat_K: float) -> float:
    """Q4: share of unit-days whose main channel varies by less than flat_K within the day (hourly means)."""
    x = prof[main]
    rng = x.max(axis=1) - x.min(axis=1)
    return float((rng < flat_K).mean())


DAY_HOURS = list(range(6, 22))                 # 06:00-22:00 local (H-2); the rest is night


def _stat(v: np.ndarray, f):
    v = v[~np.isnan(v)]
    return float(f(v)) if len(v) else np.nan


def _ramp(prof: np.ndarray) -> float:
    d = np.abs(np.diff(prof))
    return float(np.nanmax(d)) if np.isfinite(d).any() else np.nan


def loop_day_features(w: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Descriptors of representation A of a water loop, one row per local date present in `w` (columns F, R).

    Over the 15-min bins with a value (H-4): F_mean, F_std, F_p05, F_p95, R_mean, R_std, R_p05, R_p95 and, over bins
    with both F and R, D_std, D_p95 (D = F - R); std ddof 0, percentiles linear.
    Over the 24-hour local profile of AP2.3 (H-1, H-2): F_ramp, R_ramp = largest absolute step between consecutive
    hourly means (no step across midnight); F_daynight = mean of hours 06-21 minus mean of hours 22-05.
    D_low (H-3) = share of local hours with both F and R (before interpolation) whose hourly mean D is < 1 K.
    """
    w = w.reindex(columns=["F", "R"])
    loc = w.index.tz_convert(tz)
    dates = np.asarray(loc.date)
    f, r = w["F"].to_numpy(dtype=float), w["R"].to_numpy(dtype=float)
    d = f - r                                   # NaN unless both present
    prof, _, _ = hourly_profile(w, tz, ["F", "R"], fan=None)
    hd = pd.Series(d, index=w.index).groupby([dates, loc.hour]).mean()     # hourly mean D, hours with both
    night = [h for h in range(24) if h not in DAY_HOURS]
    rows = []
    for day, ix in pd.Series(np.arange(len(w))).groupby(dates).groups.items():
        ix = np.asarray(ix)
        pf, pr = prof.loc[day, "F"].to_numpy(dtype=float), prof.loc[day, "R"].to_numpy(dtype=float)
        dh = hd.loc[day].dropna() if day in hd.index.get_level_values(0) else pd.Series(dtype=float)
        rows.append({"local_date": day,
                     "F_mean": _stat(f[ix], np.mean), "F_std": _stat(f[ix], np.std),
                     "F_p05": _stat(f[ix], lambda v: np.percentile(v, 5)),
                     "F_p95": _stat(f[ix], lambda v: np.percentile(v, 95)),
                     "F_ramp": _ramp(pf), "F_daynight": float(np.mean(pf[DAY_HOURS]) - np.mean(pf[night])),
                     "R_mean": _stat(r[ix], np.mean), "R_std": _stat(r[ix], np.std),
                     "R_p05": _stat(r[ix], lambda v: np.percentile(v, 5)),
                     "R_p95": _stat(r[ix], lambda v: np.percentile(v, 95)),
                     "R_ramp": _ramp(pr),
                     "D_std": _stat(d[ix], np.std), "D_p95": _stat(d[ix], lambda v: np.percentile(v, 95)),
                     "D_low": float((dh < 1.0).mean()) if len(dh) else np.nan})
    return pd.DataFrame(rows).set_index("local_date")[LOOP_FEATURES_A]
