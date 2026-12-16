"""AP1 - data preparation.

Usage:  python run_ap1.py [--run main|extended|student] [--force] [--cleaning-off]
    main      the six 30-day bundles, 22.07.-20.08.2026; fallback and appendix since D-25    (default)
    extended  appendix only: 30-day bundles + monthly API export, Nov 2025 - Aug 2026
    student   analysis data (D-25, agreed by the supervisor): Sciebo student datasets, stitched bundles
    --force   rebuild the Parquet cache from the raw CSV files. Without it the cache is rebuilt anyway when a
              source file changed (name, size or modification time) or the conversion format changed.
    --cleaning-off  RQ1 cleaning-off branch (AP2.8 item 5, prereg rq1.cleaning_off, C-13, D-70): sentinel, plausible
              ranges and Hampel are skipped for the unit series (the outdoor temperature context stays cleaned);
              writes to <work>/ap1_cleaning_off (+ cleaning_off.json) and <reports>_cleaning_off/run_record.json,
              never to <work>/ap1, <work>/meta or the main AP1 report. Then: run_ap2.py --cleaning-off.

Runs are defined in config/paths.yaml. Each run writes to <work>/meta and <work>/ap1:
    parts, bundles, datapoints, silent_hours, silence_runs
    unit_catalog, unit_roles, cleaning_counts, sentinel_months, role_validity
    unit_ts (15-min, long format), unit_day, context_ts, context_day, outdoor_sensors, events, event_channels
and the report <reports>/<run>/AP1_data_quality_report.md (built by report_ap1.py).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba.config import TZ, CLEANING as C, TEMPLATES, run_config      # noqa: E402
from kimbo_ba import discover, store, units, clean, grid, context, events  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="main")
ap.add_argument("--force", action="store_true")
ap.add_argument("--cleaning-off", action="store_true",
                help="RQ1 cleaning-off branch (C-13): own output folder, main AP1 output untouched")
args = ap.parse_args()
RUN = run_config(args.run)
WORK, WINDOW, LOCAL_DATES = RUN["work"], RUN["window"], RUN["local_dates"]
PATHS = clean.ap1_paths(WORK, RUN["reports"], args.cleaning_off)
META, OUT, DISABLE = PATHS["meta"], PATHS["out"], PATHS["disable"]
if args.cleaning_off:
    from kimbo_ba import prereg   # noqa: E402
    assert tuple(prereg.load()["rq1"]["cleaning_off"]["disable"]) == clean.CLEANING_OFF_STEPS, \
        "prereg rq1.cleaning_off.disable and clean.CLEANING_OFF_STEPS differ"
META.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
G = C["grid"]
LOOP_REQ, AHU_REQ = ["F", "R"], ["T_sup", "T_ext", "FAN"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def is_loop(cls: str) -> bool:
    return cls.endswith("loop") or cls == "transfer_station"


SENT_SCOPE = C["sentinel"].get("scope", "window")


def sentinel_decision(s: pd.Series, zero_share, near_zero_share):
    """(apply, months or None, whole-window decision, per-month table). See clean.sentinel_by_month."""
    whole = clean.has_sentinel(zero_share or 0, near_zero_share or 0, C["sentinel"])
    bym = clean.sentinel_by_month(s, TZ, C["sentinel"])
    months = set(bym.month[bym.flag.astype(bool)])
    if SENT_SCOPE == "month":
        return bool(months), months, whole, bym
    return whole, None, whole, bym


log(f"run '{RUN['name']}': local days {LOCAL_DATES[0]} .. {LOCAL_DATES[-1]} ({len(LOCAL_DATES)}), work = {WORK}")

# ---------------------------------------------------------------- 1. parts, bundles, Parquet, datapoints
parts = discover.find_parts(RUN["sources"], WORK / "extracted")
pq = store.build_parquet(parts, WORK, force=args.force)
bundles = (parts.groupby("bundle", sort=False)
           .agg(site=("site", "first"), trade=("trade", "first"), trade_short=("trade_short", "first"),
                export_start=("start_utc", "min"), export_end=("end_utc", "max"), series_count=("series_count", "max"))
           .reset_index().merge(pq, on="bundle"))
log(f"parts: {len(parts)} -> bundles: {len(bundles)}; {int(bundles.rows.sum()):,} rows, "
    f"{int(bundles.duplicates_dropped.sum()):,} duplicate samples dropped "
    f"({int(bundles.conflicting_duplicates.sum()):,} with different values)")
con = store.connect(WORK)
dp = discover.load_datapoints(parts, TEMPLATES.get("generic_plant_names", []), TEMPLATES.get("module_suffixes", []))
stats = store.datapoint_stats(con)
dp = discover.refine_configuration(dp, stats)
dp = dp.merge(stats.drop(columns="n_distinct"), on="datapoint_id", how="left")
if PATHS["write_meta"]:                  # the cleaning-off run never rewrites the discovery tables
    parts.to_parquet(META / "parts.parquet")
    bundles.to_parquet(META / "bundles.parquet")
    dp.to_parquet(META / "datapoints.parquet")
log(f"datapoints: {len(dp):,}; with data: {int(dp.has_data.sum()):,}")

# the provider's weather series (v2.0) keeps reporting during building outages: not part of the silence check
silence_ignored = store.silence_ignore_ids(dp, C["outage"].get("silence_ignore_property_types", []))
silent = store.silent_hours(WORK, bundles, WINDOW, ignore_ids=silence_ignored)
log(f"silent hours: {len(silent):,} ({len(silence_ignored)} weather series not counted; "
    f"{int(silent.silent_with_ignored.sum()):,} if they were)")
runs = store.silence_runs(silent)
if PATHS["write_meta"]:
    silent.to_parquet(META / "silent_hours.parquet")
    runs.to_parquet(META / "silence_runs.parquet")
silent_masks = {b: grid.silent_mask(WINDOW, g.hour_utc) for b, g in silent.groupby("bundle")}
silent_bin_masks = {b: grid.silent_bins(m, G["bin_minutes"]) for b, m in silent_masks.items()}

# ---------------------------------------------------------------- 2. units
lc, lr, l_incomplete = units.water_loops(dp, stats, TEMPLATES["water_loop"])
ac, ar, v_other = units.air_handling_units(dp, stats, TEMPLATES["ahu"])
catalog = pd.concat([lc, ac], ignore_index=True)
catalog["missing_required"] = catalog.get("missing_required", pd.Series("", index=catalog.index)).fillna("")
roles = pd.concat([lr, ar], ignore_index=True).merge(
    dp[["datapoint_id", "bundle", "zero_share", "near_zero_share", "median_gap_s"]], on="datapoint_id", how="left")
# v2.0 plant_type of each unit, for the report's cross-table only (never used for the classification)
catalog["plant_type"] = catalog.unit_id.map(units.unit_plant_types(roles, dp)).fillna("(none)")
log(f"units: {catalog.cls.value_counts().to_dict()}")

# ---------------------------------------------------------------- 3. clean + grid per (unit, role)
TEMP_ROLES = {"F", "R", "T_sup", "T_ext", "T_hr"}
med_of = catalog.set_index("unit_id").medium.to_dict()
ts_rows, counts_rows, val_rows, sent_rows = [], [], [], []


def clean_role(r, s):
    """AP1.4-AP1.10 for one (unit, role): clean, 15-min grid, day validity, short-gap interpolation."""
    is_temp = r.role in TEMP_ROLES
    if r.unit == "Binär":
        s = s * 100.0
    sentinel, months = False, None
    if is_temp:
        sentinel, months, whole, bym = sentinel_decision(s, r.zero_share, r.near_zero_share)
        sent_rows.append(bym.assign(unit_id=r.unit_id, role=r.role, datapoint_id=r.datapoint_id, window_rule=whole))
    cleaned, cnt = clean.clean_series(s, r.role, med_of[r.unit_id], is_temp, sentinel, C, months, TZ,
                                      disable=DISABLE)
    hold = int(G["hold_seconds"] / 60) if (r.median_gap_s or 1e9) <= G["heartbeat_max_median_gap_s"] \
        else int(G["hold_event_hours"] * 60)
    sil, sil_b = silent_masks.get(r.bundle), silent_bin_masks.get(r.bundle)
    b = grid.to_bins(cleaned, WINDOW, hold, G["bin_minutes"], G["min_bin_coverage"], sil)
    v = grid.day_validity(b, TZ, C["valid_day"])
    v["unit_id"], v["role"] = r.unit_id, r.role
    val_rows.append(v)
    method = "linear" if is_temp else "hold"
    bi = grid.interpolate_short_gaps(b, C["interpolate_max_bins"], method, blocked=sil_b)
    # impact of the silent-hour fix (02.12.2026, R-10): bins the old code filled that are now left empty
    if sil is not None:
        b_old = grid.to_bins(cleaned, WINDOW, hold, G["bin_minutes"], G["min_bin_coverage"], sil, silent_barrier=False)
        bi_old = grid.interpolate_short_gaps(b_old, C["interpolate_max_bins"], method)
        held_old, filled_old = int((b_old.notna() & b.isna()).sum()), int((bi_old.notna() & bi.isna()).sum())
        sil_hours_bins = int(sil_b.sum())
    else:
        held_old = filled_old = sil_hours_bins = 0
    df = pd.DataFrame({"ts_utc": bi.index, "value": bi.values, "interpolated": b.isna().values & bi.notna().values})
    df = df[df.value.notna()]
    df["unit_id"], df["role"] = r.unit_id, r.role
    ts_rows.append(df)
    counts_rows.append({"unit_id": r.unit_id, "role": r.role, "datapoint_id": r.datapoint_id, "sentinel_rule": sentinel,
                        "hold_minutes": hold, **cnt, "valid_bins": int(b.notna().sum()),
                        "interpolated_bins": int(df.interpolated.sum()), "silent_bins": sil_hours_bins,
                        "fix_old_held_bins": held_old, "fix_old_filled_bins": filled_old})


# read the raw series chunk by chunk (never all in memory: student data about 199 million samples)
roles_of = {k: g for k, g in roles.groupby("datapoint_id")}
for did, s_raw in store.iter_series(con, roles.datapoint_id):
    for r in roles_of[did].itertuples():
        clean_role(r, s_raw)
unit_ts = pd.concat(ts_rows, ignore_index=True)
counts = pd.DataFrame(counts_rows)
sent_months = pd.concat(sent_rows, ignore_index=True) if sent_rows else \
    pd.DataFrame(columns=["month", "n", "zero_share", "near_zero_share", "flag", "unit_id", "role", "datapoint_id",
                          "window_rule"])
role_val = pd.concat(val_rows, ignore_index=True)
role_val = role_val[role_val.local_date.isin(set(LOCAL_DATES))]
log(f"unit_ts rows: {len(unit_ts):,}")

# ---------------------------------------------------------------- 4. plausibility gates for water loops
W = C["water_loop_gate"]
catalog["status"] = np.where(catalog.cls.isin(["heating_loop", "cooling_loop", "ahu"]), "ok",
                             np.where(catalog.cls == "ahu_incomplete", "incomplete", "descriptive"))
catalog["gate_note"] = ""
loop_like = catalog.cls.map(is_loop)
loop_ids = set(catalog[loop_like].unit_id)
wide = (unit_ts[unit_ts.unit_id.isin(loop_ids) & unit_ts.role.isin(LOOP_REQ)]
        .pivot_table(index=["unit_id", "ts_utc"], columns="role", values="value")
        .reindex(columns=LOOP_REQ))


def gate(uid: str, note: str):
    """Flag a unit that would otherwise be used; descriptive units only get the note."""
    i = catalog.unit_id == uid
    if (catalog.loc[i, "status"] == "ok").any():
        catalog.loc[i, "status"] = "flagged"
    prev = catalog.loc[i, "gate_note"].iloc[0]
    catalog.loc[i, "gate_note"] = (prev + "; " if prev else "") + note


for u in catalog[loop_like].itertuples():
    c = counts[counts.unit_id == u.unit_id].set_index("role")
    mism = max(c.loc[x, "out_of_range"] / max(c.loc[x, "raw"], 1) for x in LOOP_REQ)
    if mism > W["medium_mismatch_share"]:
        gate(u.unit_id, f"{mism:.0%} of samples outside the {u.medium}-water range")
        continue
    if u.medium == "heating" and u.unit_id in wide.index.get_level_values(0):
        x = wide.loc[u.unit_id].dropna()
        hot = x[x.F > W["hot_flow_degC"]]
        if len(hot) >= 96:
            share = float(((hot.R - hot.F) > W["inverted_dT_K"]).mean())
            if share > W["max_inverted_share"]:
                gate(u.unit_id, f"return > flow + {W['inverted_dT_K']:.0f} K in {share:.0%} of bins with flow > "
                                f"{W['hot_flow_degC']:.0f} degC")
for uid, g in counts.groupby("unit_id"):
    dead = g[g.valid_bins == 0].role.tolist()
    req = LOOP_REQ if uid in loop_ids else AHU_REQ
    if any(d in req for d in dead):
        gate(uid, f"no valid data: {','.join(d for d in dead if d in req)}")

# ---------------------------------------------------------------- 5. unit_day
A = C["activity"]
req = pd.DataFrame([(u.unit_id, rl) for u in catalog.itertuples() for rl in (LOOP_REQ if is_loop(u.cls) else AHU_REQ)],
                   columns=["unit_id", "role"])
n_req = req.groupby("unit_id").size()
agg = (role_val.merge(req, on=["unit_id", "role"])
       .groupby(["unit_id", "local_date"])
       .agg(n_roles=("role", "nunique"), all_valid=("valid", "all"), valid_hours=("valid_hours", "min"),
            max_gap_hours=("max_gap_hours", "max"), hours_in_day=("hours_in_day", "max")).reset_index())
ud = (pd.MultiIndex.from_product([catalog.unit_id, LOCAL_DATES], names=["unit_id", "local_date"])
      .to_frame(index=False).merge(agg, on=["unit_id", "local_date"], how="left"))
complete = ud.n_roles.eq(ud.unit_id.map(n_req))
ud["valid"] = complete & ud.all_valid.eq(True)
ud["valid_hours"] = np.where(complete, ud.valid_hours, 0).astype(int)
ud["max_gap_hours"] = np.where(complete, ud.max_gap_hours, 24).astype(int)
ud["partial"] = ud.valid & (ud.valid_hours < ud.hours_in_day)

# gap_adjacent: a gap of >= adjacent_min_hours in ANY required channel of the unit touches the day or a neighbour
# day. Per unit, not per bundle: 8 AHUs of 10018 miss 13.-18.08 although the ventilation bundle keeps reporting.
bins_all = pd.date_range(WINDOW[0], WINDOW[1], freq=f"{G['bin_minutes']}min", inclusive="left")
bin_date = np.array(bins_all.tz_convert(TZ).date)
min_run = int(C["outage"]["adjacent_min_hours"] * 60 / G["bin_minutes"])
pres = unit_ts[unit_ts.role.isin(LOOP_REQ + AHU_REQ)][["unit_id", "role", "ts_utc"]].copy()
pres["i"] = ((pres.ts_utc - bins_all[0]) // pd.Timedelta(minutes=G["bin_minutes"])).astype(int)
present = {k: g.i.to_numpy() for k, g in pres.groupby(["unit_id", "role"])}
adj = set()
one_day = pd.Timedelta(days=1)
for uid, rl in req.itertuples(index=False):
    have = np.zeros(len(bins_all), dtype=bool)
    if (uid, rl) in present:
        have[present[(uid, rl)]] = True
    edge = np.diff(np.concatenate([[0], (~have).astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
        if b - a >= min_run:
            for d in pd.date_range(bin_date[a] - one_day, bin_date[b - 1] + one_day, freq="D").date:
                adj.add((uid, d))
ud["gap_adjacent"] = [(u, d) in adj for u, d in zip(ud.unit_id, ud.local_date)]

# activity (AP2.1): water loops by daily mean dT, AHUs by hours with supply fan > threshold
sign = catalog.set_index("unit_id").dT_sign.replace(0, 1).fillna(1)
w = wide.reset_index()
w["dT"] = (w.F - w.R) * w.unit_id.map(sign)
w["local_date"] = w.ts_utc.dt.tz_convert(TZ).dt.date
dT = w.groupby(["unit_id", "local_date"]).dT.mean().rename("dT_mean")
fan = unit_ts[(unit_ts.role == "FAN") & ~unit_ts.unit_id.isin(loop_ids)].copy()
loc = fan.ts_utc.dt.tz_convert(TZ)
fan["local_date"], fan["hour"] = loc.dt.date, loc.dt.hour
on_h = ((fan.groupby(["unit_id", "local_date", "hour"]).value.mean() > A["ahu_fan_pct"])
        .groupby(["unit_id", "local_date"]).sum().rename("fan_on_hours"))
ud = ud.merge(dT.reset_index(), on=["unit_id", "local_date"], how="left") \
       .merge(on_h.reset_index(), on=["unit_id", "local_date"], how="left")
loop_row = ud.unit_id.isin(loop_ids)
ud.loc[~loop_row, "dT_mean"] = np.nan
ud.loc[~loop_row, "fan_on_hours"] = ud.loc[~loop_row, "fan_on_hours"].fillna(0)
ud.loc[loop_row, "fan_on_hours"] = np.nan
ud["active"] = np.where(loop_row, ud.valid & (ud.dT_mean >= A["water_loop_dT_K"]),
                        ud.valid & (ud.fan_on_hours >= A["ahu_min_on_hours"]))
unit_day = (ud.merge(catalog[["unit_id", "site", "cls", "status"]], on="unit_id")
            [["unit_id", "site", "cls", "local_date", "valid", "valid_hours", "max_gap_hours", "hours_in_day",
              "partial", "gap_adjacent", "dT_mean", "active", "fan_on_hours", "status"]])
log(f"unit_day: {len(unit_day):,} rows, valid {int(unit_day.valid.sum()):,}")

# ---------------------------------------------------------------- 6. context: outdoor temperature + calendar
od = dp[(dp.role == "context") & (dp.property_type == "MeasuredValueOutdoorTemperature") & dp.has_data]
obins, osite = {}, {}
for i, raw_out in store.iter_series(con, od.datapoint_id):
    if raw_out.empty:
        continue
    row = od[od.datapoint_id == i].iloc[0]
    sent, months, _, _ = sentinel_decision(raw_out, row.zero_share, row.near_zero_share)
    cl, _ = clean.clean_series(raw_out, "T_out", "air", True, sent, C, months, TZ)
    hold = int(G["hold_seconds"] / 60) if (row.median_gap_s or 1e9) <= G["heartbeat_max_median_gap_s"] \
        else int(G["hold_event_hours"] * 60)
    obins[i] = grid.to_bins(cl, WINDOW, hold, G["bin_minutes"], G["min_bin_coverage"], silent_masks.get(row.bundle))
    osite[i] = row.site
site_series, sensors = context.site_outdoor(obins, osite, TZ, C["context"]["outdoor_min_corr"],
                                            C["context"].get("detrend_days", 0),
                                            C["context"].get("min_diurnal_ratio", 0.0))
if len(sensors):
    sensors = sensors.merge(od[["datapoint_id", "bundle", "plant_code"]], on="datapoint_id")
ctx_day = context.context_day(site_series, TZ, C["holidays"], LOCAL_DATES, sites=sorted(bundles.site.unique()),
                              nationwide=C.get("holidays_nationwide", []),
                              possible_regional=C.get("possible_regional_holidays", []))
ctx_ts = pd.concat([pd.DataFrame({"site": s, "ts_utc": v.index, "T_out": v.values}) for s, v in site_series.items()]) \
    if site_series else pd.DataFrame(columns=["site", "ts_utc", "T_out"])
if len(sensors):
    log(f"context: {sensors.groupby('site').in_group.agg(['sum', 'size']).to_dict('index')}")

# ---------------------------------------------------------------- 7. events
E = C["events"]
ed = dp[(dp.role == "event") & dp.has_data]
ev_rows, ch_rows = [], []
ahu_ids = set(catalog[catalog.cls.str.startswith("ahu")].unit_id)
ed_idx = ed.set_index("datapoint_id")
for i, s in store.iter_series(con, ed.datapoint_id):
    if s.empty:
        continue
    row = ed_idx.loc[i]
    raw_edges = int(((s > 0.5).astype(int).diff() == 1).sum())          # true 0->1 transitions only
    initially_on = bool(len(s) and s.iloc[0] > 0.5)
    e = events.events_for_channel(s, TZ, E["merge_gap_minutes"], E["chattering_events_per_day"])
    cat = events.category_of(row.aggregate_name, row.property_type)
    uid = f"{row.site}_{row.plant_code}"
    ch_rows.append({"datapoint_id": i, "bundle": row.bundle, "site": row.site, "plant_code": row.plant_code,
                    "property_type": row.property_type, "category": cat, "raw_edges": raw_edges,
                    "initially_on": initially_on,
                    "events": len(e), "chattering_days": int(e.chattering.sum()) if len(e) else 0,
                    "always_on": bool(len(s) and s.mean() > 0.99 and raw_edges == 0)})
    if len(e):
        e = e.assign(datapoint_id=i, bundle=row.bundle, site=row.site, plant_code=row.plant_code,
                     unit_id=uid if uid in ahu_ids else None, property_type=row.property_type, category=cat)
        ev_rows.append(e)
ev = pd.concat(ev_rows, ignore_index=True) if ev_rows else pd.DataFrame()
channels = pd.DataFrame(ch_rows)
log(f"events: {len(ev):,}; channels with at least one 0->1 transition: {int((channels.raw_edges > 0).sum())}")

# ---------------------------------------------------------------- 8. save
for name, df in {"unit_catalog": catalog, "unit_roles": roles, "cleaning_counts": counts,
                 "sentinel_months": sent_months, "role_validity": role_val,
                 "unit_ts": unit_ts, "unit_day": unit_day, "context_ts": ctx_ts, "context_day": ctx_day,
                 "outdoor_sensors": sensors, "events": ev, "event_channels": channels,
                 "loops_incomplete": l_incomplete, "ventilation_other": v_other}.items():
    df.to_parquet(OUT / f"{name}.parquet", index=False)
from kimbo_ba import runrecord   # noqa: E402
rec = runrecord.build(RUN["name"], sys.argv[1:], list(parts.get("fingerprint", parts.dir.astype(str))),
                      {"seconds": round(time.time() - T0), "unit_ts_rows": len(unit_ts),
                       "valid_unit_days": int(unit_day.valid.sum())})
rec.update({"cleaning": "off" if args.cleaning_off else "on", "disabled": list(DISABLE)})   # C-13, next to config_sha256
if PATHS["write_meta"]:
    runrecord.write(rec, META / "run_record.json", RUN["reports"] / "run_record.json")
else:                                    # cleaning-off branch: own folders only (C-13)
    PATHS["reports"].mkdir(parents=True, exist_ok=True)
    runrecord.write(rec, OUT / "run_record.json", PATHS["reports"] / "run_record.json")
    clean.write_cleaning_off_marker(OUT, DISABLE, RUN["name"])
log(f"saved to {OUT}; commit {rec['git_commit'][:7]}"
    f"{' + uncommitted changes' if rec['uncommitted_changes'] else ''}")
if PATHS["build_report"]:
    import report_ap1   # noqa: E402
    report_ap1.build(RUN)
else:
    log("cleaning-off branch: no AP1 report (the main AP1 report stays as it is); next: "
        "python run_ap2.py --run " + RUN["name"] + " --cleaning-off")
log("done")
