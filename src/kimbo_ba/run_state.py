"""Fan run state of AHUs (AP2.1, R-19): the supply-fan role is a command, not a feedback.

Two counts from the Research Review v2, section 13, computed on the AP1 output (no new cleaning):
  C-03  AHU-days with valid supply and extract air whose fan channel is not valid (days lost to the fan alone).
  C-05  AHU-days on which the fan is commanded on for at least 1 h, but the supply-air temperature during the
        on-cells stays within +/- 0.5 K of the median supply-air temperature of the same day's off-cells.
        Such a day gets the flag `run_state_unconfirmed`. It is reported separately and changes nothing else:
        the day stays valid, is scored, and is not removed from the review sample.

Definitions (fixed here, before the AHU lock):
  - unit-days in scope: valid days of units with cls 'ahu' and status 'ok' (the scored AHUs);
  - a cell is on when the fan command is above `activity.ahu_fan_pct` of config/cleaning.yaml (5 %) and off
    otherwise, counted only where the supply-air temperature has a value (D-34 counts time per cell);
  - active: at least `activity.ahu_min_on_hours` (1 h, i.e. 4 cells) on; evaluable: active and at least 1 h off,
    so that the off median is taken from the same day and follows the season;
  - flagged: evaluable and every on-cell within the band (inclusive). The report also shows the variant
    "median of the on-cells within the band" as a sensitivity count; it does not set the flag.
"""
import numpy as np
import pandas as pd

BAND_K = 0.5                 # C-05: +/- 0.5 K around the off-cell median
CELL_HOURS = 0.25


def unconfirmed(on: pd.Series, off_median: float, band_K: float = BAND_K) -> bool:
    """True when every on-cell supply-air value lies within off_median +/- band_K (inclusive)."""
    return bool(len(on)) and bool(((on - off_median).abs() <= band_K + 1e-9).all())


def days(unit_ts: pd.DataFrame, unit_day: pd.DataFrame, catalog: pd.DataFrame, tz: str, fan_pct: float = 5.0,
         min_on_hours: float = 1.0, min_off_hours: float = 1.0, band_K: float = BAND_K) -> pd.DataFrame:
    """One row per valid AHU-day in scope: cell counts, active, evaluable, run_state_unconfirmed and the
    median-variant flag. No measured value is kept in the output."""
    ids = set(catalog[(catalog.cls == "ahu") & (catalog.status == "ok")].unit_id)
    ud = unit_day[unit_day.unit_id.isin(ids) & unit_day.valid.astype(bool)][["unit_id", "local_date"]]
    ts = unit_ts[unit_ts.unit_id.isin(ids) & unit_ts.role.isin(["FAN", "T_sup"])]
    w = ts.pivot_table(index=["unit_id", "ts_utc"], columns="role", values="value").reindex(columns=["FAN", "T_sup"])
    w = w.dropna().reset_index()
    w["local_date"] = w.ts_utc.dt.tz_convert(tz).dt.date
    w["on"] = w.FAN > fan_pct
    min_on, min_off = int(round(min_on_hours / CELL_HOURS)), int(round(min_off_hours / CELL_HOURS))

    rows = []
    for (u, d), g in w.groupby(["unit_id", "local_date"], sort=True):
        on, off = g.T_sup[g.on], g.T_sup[~g.on]
        active, evaluable = len(on) >= min_on, len(on) >= min_on and len(off) >= min_off
        flag = med_flag = False
        if evaluable:
            m = float(off.median())
            flag = unconfirmed(on, m, band_K)
            med_flag = abs(float(on.median()) - m) <= band_K + 1e-9
        rows.append({"unit_id": u, "local_date": d, "fan_on_cells": len(on), "off_cells": len(off),
                     "active": active, "evaluable": evaluable, "run_state_unconfirmed": flag,
                     "unconfirmed_median_variant": med_flag})
    cols = ["unit_id", "local_date", "fan_on_cells", "off_cells", "active", "evaluable", "run_state_unconfirmed",
            "unconfirmed_median_variant"]
    per = pd.DataFrame(rows, columns=cols)
    out = ud.merge(per, on=["unit_id", "local_date"], how="left")
    for c in ("fan_on_cells", "off_cells"):
        out[c] = out[c].fillna(0).astype(int)
    for c in ("active", "evaluable", "run_state_unconfirmed", "unconfirmed_median_variant"):
        out[c] = out[c].fillna(False).astype(bool)
    out = out.merge(catalog[["unit_id", "site"]], on="unit_id", how="left")
    return out.sort_values(["unit_id", "local_date"]).reset_index(drop=True)[["site"] + cols]


def c03_days(role_validity: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """C-03: AHU-days (scored AHUs) with valid T_sup and T_ext but a fan channel that is not valid
    (fewer than 20 valid hours or a gap of more than 3 h)."""
    ids = set(catalog[(catalog.cls == "ahu") & (catalog.status == "ok")].unit_id)
    rv = role_validity[role_validity.unit_id.isin(ids) & role_validity.role.isin(["FAN", "T_sup", "T_ext"])]
    v = rv.pivot_table(index=["unit_id", "local_date"], columns="role", values="valid", aggfunc="max")
    v = v.reindex(columns=["FAN", "T_sup", "T_ext"]).fillna(False).astype(bool)
    hit = v.T_sup & v.T_ext & ~v.FAN
    out = v[hit].reset_index()[["unit_id", "local_date"]]
    return out.merge(catalog[["unit_id", "site"]], on="unit_id", how="left")[["site", "unit_id", "local_date"]]


def summary(d: pd.DataFrame, c03: pd.DataFrame, catalog: pd.DataFrame):
    """Counts per site and per unit (codes only, no dates, no values)."""
    def agg(by):
        g = d.groupby(by)
        t = pd.DataFrame({"valid_days": g.size(), "active_days": g.active.sum(), "evaluable_days": g.evaluable.sum(),
                          "flagged_days": g.run_state_unconfirmed.sum(),
                          "flagged_median_variant": g.unconfirmed_median_variant.sum()})
        c = c03.groupby(by).size()
        t = t.reindex(t.index.union(c.index))       # a unit may have C-03 days but no valid day
        t["c03_days"] = c.reindex(t.index)
        return t.fillna(0).astype(int).reset_index()

    site = agg("site")
    units = pd.concat([d[["site", "unit_id"]], c03[["site", "unit_id"]]]).drop_duplicates()
    site.insert(1, "ahus", units.groupby("site").unit_id.nunique().reindex(site.site).to_numpy())
    site["flagged_share"] = np.where(site.evaluable_days > 0, site.flagged_days / site.evaluable_days.clip(lower=1),
                                     np.nan)
    unit = agg(["site", "unit_id"])
    return site, unit
