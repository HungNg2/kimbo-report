"""AP6.1 equipment table (AP2.5 R-01, mandatory): AHUs that behave unusually over the whole window, such as an AHU
that runs 24 hours on almost every day. The day-level definition (a day differs from the unit's previous 28
days) cannot see them, so the rater gets one question per unit: is this mode intentional?

No scores are used. Source of every column:
  run hours (ON_hours) and the days counted  AP2 A_raw (<work>/ap2/A_raw.parquet, keyed by unit_id, local_date):
                     ON_hours = 15-min bins with FAN > 5 % x 0.25 h (AP2.1 / D-34); a bin without fan data counts
                     neither as on nor as off. A_raw holds the AHU days AP2 kept (valid in AP1, no hourly gap > 3 h).
                     NOT AP1 unit_day.fan_on_hours: that older rule counts an hour with a mean > 5 % as a full hour
                     and a missing hour as off.
  site, and optionally the AP1 valid flag    AP1 unit_day (unit_id -> site; rows with valid = False are dropped)
  weekend, public holiday                    AP1 context_day of the unit's site (without a row: weekday from the
                                             date, no holiday)
Rules and texts come from the `equipment_table` block of config/preregistration_review.yaml.

Per unit: days; median ON_hours on working days (not weekend, not a public holiday) and on weekends; share of
days with ON_hours >= long_run_h; schedule type = the first matching rule.
The rater file shows only the units of the registered types; table() returns all of them (the counts per type
go to the report).
"""
import operator
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}
RULE = re.compile(r"^\s*(share_long_run|median_working_h|median_weekend_h)\s*(>=|<=|>|<)\s*([0-9.]+)\s*$")


def _d(x):
    return pd.Timestamp(x).date()


def schedule_type(row: dict, rules: list) -> str:
    """The name of the first rule that matches (rule `if`: '<measure> <op> <number>' or 'otherwise')."""
    for r in rules:
        cond = str(r["if"]).strip()
        if cond == "otherwise":
            return r["name"]
        m = RULE.match(cond)
        if not m:
            raise ValueError(f"equipment_table rule {cond!r} is not '<measure> <op> <number>' or 'otherwise'")
        v = row[m.group(1)]
        if v is not None and not pd.isna(v) and OPS[m.group(2)](v, float(m.group(3))):
            return r["name"]
    return "unclassified"


def table(a_raw: pd.DataFrame, unit_day: pd.DataFrame, context_day: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """One row per AHU in A_raw: unit_id, site, valid_days, median_working_h, median_weekend_h, share_long_run,
    schedule_type. a_raw: AP2 A_raw (unit_id, local_date, ON_hours, ...); unit_day: AP1 unit_day (site, valid)."""
    E = cfg["equipment_table"]
    if E.get("run_hours") != "ON_hours":
        raise ValueError("equipment_table.run_hours must be ON_hours (AP2 A_raw, D-34)")
    ud = a_raw.reset_index() if "unit_id" not in a_raw else a_raw.copy()
    ud = ud[["unit_id", "local_date", "ON_hours"]].copy()
    ud["local_date"] = [_d(x) for x in ud.local_date]
    u1 = unit_day.copy()
    u1["local_date"] = [_d(x) for x in u1.local_date]
    site_of = u1.drop_duplicates("unit_id").set_index("unit_id").site.astype(str)
    if "valid" in u1:
        invalid = set(zip(u1.unit_id[~u1.valid.astype(bool)], u1.local_date[~u1.valid.astype(bool)]))
        ud = ud[[(u, d) not in invalid for u, d in zip(ud.unit_id, ud.local_date)]]
    missing = sorted(set(ud.unit_id) - set(site_of.index))
    if missing:
        raise ValueError(f"{len(missing)} units of A_raw are not in AP1 unit_day")
    ud["site"] = ud.unit_id.map(site_of)
    if context_day is not None and len(context_day):
        cd = context_day.copy()
        cd["local_date"] = [_d(x) for x in cd.local_date]
        cd["site"] = cd.site.astype(str)
        ud = ud.merge(cd[["site", "local_date", "is_weekend", "is_holiday"]], on=["site", "local_date"], how="left")
    else:
        ud["is_weekend"], ud["is_holiday"] = np.nan, np.nan
    own_weekend = pd.Series([d.weekday() >= 5 for d in ud.local_date], index=ud.index)
    ud["is_weekend"] = [bool(o) if pd.isna(w) else bool(w) for w, o in zip(ud.is_weekend, own_weekend)]
    ud["is_holiday"] = [False if pd.isna(h) else bool(h) for h in ud.is_holiday]   # no context row: no holiday
    rows = []
    for (u, site), g in ud.groupby(["unit_id", "site"], sort=True):
        h = g.ON_hours.astype(float)
        work = h[~g.is_weekend & ~g.is_holiday]
        wend = h[g.is_weekend]
        r = {"unit_id": u, "site": site, "valid_days": int(len(g)),
             "median_working_h": float(work.median()) if len(work) else np.nan,
             "median_weekend_h": float(wend.median()) if len(wend) else np.nan,
             "share_long_run": float((h >= float(E["long_run_h"])).mean())}
        r["schedule_type"] = schedule_type(r, E["schedule_types"])
        rows.append(r)
    return pd.DataFrame(rows, columns=["unit_id", "site", "valid_days", "median_working_h", "median_weekend_h",
                                       "share_long_run", "schedule_type"])


def counts(t: pd.DataFrame, cfg: dict) -> dict:
    """Aggregates for the report: units per schedule type and units shown to the rater."""
    inc = cfg["equipment_table"]["include"]
    return {"units": int(len(t)), "per_type": {k: int(v) for k, v in t.schedule_type.value_counts().sort_index().items()},
            "shown_to_rater": int(t.schedule_type.isin(inc).sum())}


def write_rater_table(path: Path, t: pd.DataFrame, cfg: dict) -> int:
    """The rater's equipment table (xlsx): the registered schedule types only, one question per unit.
    Returns the number of rows."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    E = cfg["equipment_table"]
    rows = t[t.schedule_type.isin(E["include"])].sort_values("unit_id")
    wb = Workbook()
    wb.properties.creator = "kimbo-ba"
    wb.properties.created = wb.properties.modified = datetime(2026, 1, 1)
    ws = wb.active
    ws.title = "Equipment"
    ws.cell(1, 1, "Units whose operating mode stands out over the whole period").font = Font(bold=True, size=13)
    ws.cell(2, 1, ("Each row is one unit over the whole review period, not one day. Run hours = time with the fan "
                   "command above 5 %, counted in quarter hours (periods without data are not counted); a long-run "
                   f"day has at least {E['long_run_h']} running hours. Please answer the "
                   "question for each unit; a comment is optional.")).alignment = Alignment(wrap_text=True)
    ws.merge_cells("A2:H2")
    ws.row_dimensions[2].height = 45
    head = ["Unit", "Schedule type", "Median run hours, working days", "Median run hours, weekends",
            "Share of long-run days", "Valid days", E["question"], "Comment"]
    widths = [22, 18, 16, 16, 14, 10, 22, 50]
    for j, (h, w) in enumerate(zip(head, widths), start=1):
        c = ws.cell(4, j, h)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True)
        ws.column_dimensions[chr(64 + j)].width = w
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for i, r in enumerate(rows.itertuples(), start=5):
        vals = [r.unit_id, r.schedule_type,
                None if pd.isna(r.median_working_h) else round(r.median_working_h, 1),
                None if pd.isna(r.median_weekend_h) else round(r.median_weekend_h, 1),
                f"{r.share_long_run:.0%}", r.valid_days]
        for j, v in enumerate(vals, start=1):
            ws.cell(i, j, v)
        ws.cell(i, 7).fill = yellow
        ws.cell(i, 8).fill = yellow
    if len(rows):
        dv = DataValidation(type="list", formula1='"' + ",".join(E["answers"]) + '"', allow_blank=True)
        dv.add(f"G5:G{4 + len(rows)}")
        ws.add_data_validation(dv)
    ws.freeze_panes = "A5"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return int(len(rows))
