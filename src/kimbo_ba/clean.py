"""AP1.4-AP1.6: sentinel test, plausibility ranges, Hampel filter with spike confirmation.

Every function returns the cleaned series plus a dict of counts, so the data-quality report can say
exactly how many values each step changed.

RQ1 cleaning-off branch (AP2.8 item 5, prereg rq1.cleaning_off, C-13, D-70): `disable` skips the sentinel rule, the
plausible ranges and the Hampel filter for a series (counts 0); run_ap1.py --cleaning-off uses it for the unit series
only and writes to its own folders (ap1_paths); every other AP1 step is unchanged.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLEANING_OFF_STEPS = ("sentinel", "plausible_range", "hampel")   # = prereg rq1.cleaning_off.disable


def has_sentinel(zero_share: float, near_zero_share: float, cfg: dict) -> bool:
    """Exact 0.00 is an error code only if it is an isolated peak: many exact zeros, almost nothing near zero."""
    return zero_share >= cfg["min_zero_share"] and near_zero_share < cfg["max_near_zero_share"]


def sentinel_by_month(s: pd.Series, tz: str, cfg: dict) -> pd.DataFrame:
    """The sentinel test per local calendar month (the 5 % share depends on the window length: placeholder zeros
    that occur in one month only can be diluted below 5 % over a long window). s: raw values, UTC index."""
    if s.empty:
        return pd.DataFrame(columns=["month", "n", "zero_share", "near_zero_share", "flag"])
    near = cfg.get("near_zero_abs", 1.0)
    df = pd.DataFrame({"zero": (s == 0).to_numpy(), "near": ((s != 0) & (s.abs() < near)).to_numpy(),
                       "month": s.index.tz_convert(tz).strftime("%Y-%m")})
    m = df.groupby("month").agg(n=("zero", "size"), zero_share=("zero", "mean"), near_zero_share=("near", "mean"))
    m["flag"] = [has_sentinel(z, n, cfg) for z, n in zip(m.zero_share, m.near_zero_share)]
    return m.reset_index()


def range_for(role: str, medium: str, cfg: dict):
    p = cfg["plausible"]
    if role in ("F", "R"):
        return p["water_cooling_temp"] if medium == "cooling" else p["water_heating_temp"]
    if role in ("T_sup", "T_ext", "T_hr"):
        return p["air_temp"]
    if role == "T_out":
        return p["outdoor_temp"]
    return p["command_pct"]


def hampel_spikes(s: pd.Series, cfg: dict) -> pd.Series:
    """Boolean mask of isolated spikes. s: values indexed by UTC timestamp, sorted, unique."""
    if len(s) < 5:
        return pd.Series(False, index=s.index)
    win = pd.Timedelta(cfg["half_window"]) * 2
    med = s.rolling(win, center=True, min_periods=3).median()
    dev = (s - med).abs()
    mad = dev.rolling(win, center=True, min_periods=3).median()
    thresh = np.maximum(cfg["n_sigma"] * 1.4826 * mad, cfg["min_dev_K"])
    out = dev > thresh
    if cfg.get("require_spike", True):
        d_prev = s - s.shift(1)
        d_next = s - s.shift(-1)
        spike = (np.sign(d_prev) == np.sign(d_next)) & (d_prev.abs() > cfg["min_dev_K"]) & (d_next.abs() > cfg["min_dev_K"])
        out &= spike
    return out.fillna(False)


def clean_series(s: pd.Series, role: str, medium: str, is_temperature: bool, sentinel: bool, cfg: dict,
                 sentinel_months=None, tz: str = "Europe/Berlin", disable=()):
    """s: raw values indexed by UTC timestamp. Returns (cleaned series without NaN, counts).
    sentinel_months: if given (set of 'YYYY-MM'), exact zeros are removed only in those local months.
    disable: steps to skip (CLEANING_OFF_STEPS; the cleaning-off branch, C-13); a skipped step counts 0."""
    bad_steps = set(disable) - set(CLEANING_OFF_STEPS)
    if bad_steps:
        raise ValueError(f"only {CLEANING_OFF_STEPS} can be switched off, not {sorted(bad_steps)}")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    counts = {"raw": len(s), "sentinel": 0, "out_of_range": 0, "hampel": 0}
    if is_temperature and sentinel and "sentinel" not in disable:
        z = s == 0
        if sentinel_months is not None:
            z &= np.isin(s.index.tz_convert(tz).strftime("%Y-%m"), list(sentinel_months))
        counts["sentinel"] = int(z.sum())
        s = s[~z]
    if "plausible_range" not in disable:
        lo, hi = range_for(role, medium, cfg)
        bad = (s < lo) | (s > hi)
        counts["out_of_range"] = int(bad.sum())
        s = s[~bad]
    if is_temperature and "hampel" not in disable:
        h = hampel_spikes(s, cfg["hampel"])
        counts["hampel"] = int(h.sum())
        s = s[~h]
    counts["kept"] = len(s)
    return s, counts


def ap1_paths(work: Path, reports: Path, cleaning_off: bool) -> dict:
    """Where run_ap1.py writes. The cleaning-off run (C-13) writes its tables to <work>/ap1_cleaning_off and its
    run record to <reports>_cleaning_off; it never rewrites <work>/meta (same discovery tables) and never builds the
    main AP1 report, so the main AP1 output and report stay as they are."""
    work, reports = Path(work), Path(reports)
    if not cleaning_off:
        return {"meta": work / "meta", "out": work / "ap1", "reports": reports, "write_meta": True,
                "build_report": True, "disable": ()}
    return {"meta": work / "meta", "out": work / "ap1_cleaning_off", "reports": reports.with_name(reports.name + "_cleaning_off"),
            "write_meta": False, "build_report": False, "disable": CLEANING_OFF_STEPS}


def write_cleaning_off_marker(out: Path, disabled, run_name: str) -> Path:
    """cleaning_off.json in the AP1 folder of the cleaning-off run: run_ap2.py reads such a folder only with
    --cleaning-off, and refuses it otherwise."""
    path = Path(out) / "cleaning_off.json"
    path.write_text(json.dumps({"disabled": list(disabled), "run": run_name}, indent=2), encoding="utf-8")
    return path
