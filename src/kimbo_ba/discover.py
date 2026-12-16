"""AP1.1-AP1.2: find bundles, read datapoint metadata, build semantic keys and assign roles.

A *part* is one export folder with a manifest.json (an unpacked bundle, or one monthly zip after extraction).
A *bundle* is one site x trade; it can consist of several parts (e.g. monthly files plus the 30-day export).
"""
import fnmatch
import glob
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd

LEVELS = ["site", "building", "trade", "plant", "module", "medium", "aggregate"]
TRADE_SHORT = {"Wärmeversorgungsanlagen": "heating", "Kälteanlagen": "cooling", "Lufttechnische Anlagen": "ventilation"}
TRADE_LONG = {v: k for k, v in TRADE_SHORT.items()}
# trade word in part names such as 10018_air_20260501_20261030_stitched (student datasets: 'heating' and 'air')
TRADE_FROM_NAME = {"heating": "heating", "air": "ventilation", "ventilation": "ventilation", "cooling": "cooling"}


def resolve_trade(target_name, src: str):
    """(trade, trade_short) of a part. The manifest's target_name decides when it is a known trade; otherwise
    (missing or another spelling, as in the stitched student bundles) the trade word in the part name decides.
    trade_short is None if neither is known."""
    if target_name in TRADE_SHORT:
        return target_name, TRADE_SHORT[target_name]
    if isinstance(target_name, str) and target_name.strip().lower() in TRADE_FROM_NAME:
        short = TRADE_FROM_NAME[target_name.strip().lower()]
        return TRADE_LONG[short], short
    hit = re.search(r"(?:^|_)(heating|air|ventilation|cooling)(?:_|$)", Path(src).stem.lower())
    if hit:
        short = TRADE_FROM_NAME[hit.group(1)]
        return TRADE_LONG[short], short
    return target_name, None


SERIES_COLS = ["datapoint_id", "n_points", "first_ms", "last_ms", "nlp_label", "property_type", "unit",
               "semantic_id", "assigned_twin_id"]
REQUIRED_DP_COLS = ["datapoint_id", "n_points", "property_type", "unit"]
# Student Datasets v2.0: optional type columns of datapoints.csv, kept as they are in the datapoint catalog
TYPE_COLS = ["plant_type", "module_type", "medium_type", "aggregate_type",
             "plant_type_id", "module_type_id", "medium_type_id", "aggregate_type_id"]


def series_from_datapoints(csv: pd.DataFrame) -> list:
    """Series list built from datapoints.csv, for manifests without a 'series' list (stitched student bundles:
    the manifest only holds start_ts, end_ts, n_series, stitched_from)."""
    missing = [c for c in REQUIRED_DP_COLS if c not in csv.columns]
    if missing:
        raise ValueError(f"datapoints.csv lacks the columns {missing}")
    out = []
    for r in csv.to_dict("records"):
        s = {c: (None if pd.isna(r.get(c)) else r.get(c)) for c in SERIES_COLS if c in csv.columns}
        s["n_points"] = int(float(s.get("n_points") or 0))
        for c in ("first_ms", "last_ms"):
            if s.get(c) is not None:
                s[c] = int(float(s[c]))
        out.append(s)
    return out


def manifest_series(m: dict, read_datapoints) -> list:
    """The manifest's series list, or the one from datapoints.csv (read_datapoints() -> DataFrame) if empty."""
    return m.get("series") or series_from_datapoints(read_datapoints())


def _ts(v):
    """A manifest timestamp: epoch seconds, epoch milliseconds or an ISO string."""
    if v is None or v == "":
        return pd.NaT
    if isinstance(v, (int, float)):
        return pd.to_datetime(v, unit="ms" if v > 1e11 else "s", utc=True)
    return pd.to_datetime(v, utc=True)


def _manifest_head(m: dict, src: str, d: str, series=None) -> dict:
    """Bundle header from a manifest. Stitched bundles may lack some header fields: the customer then comes
    from the leading digits of the part name, the window from the first and last sample of the series, the
    trade from the part name (resolve_trade), and the series from datapoints.csv (pass them as `series`)."""
    series = m.get("series") if series is None else series
    trade, short = resolve_trade(m.get("target_name"), src)
    if short is None:
        raise ValueError(f"{src}: unknown trade (target_name {m.get('target_name')!r}); add it to TRADE_SHORT")
    pts = sum(s.get("n_points") or 0 for s in series)
    site = str(m.get("customer_id") or re.match(r"\D*(\d+)", src).group(1))
    firsts = [s["first_ms"] for s in series if s.get("first_ms")]
    lasts = [s["last_ms"] for s in series if s.get("last_ms")]
    start = _ts(m.get("start_ts")) if m.get("start_ts") else \
        (pd.to_datetime(min(firsts), unit="ms", utc=True) if firsts else pd.NaT)
    end = _ts(m.get("end_ts")) if m.get("end_ts") else \
        (pd.to_datetime(max(lasts), unit="ms", utc=True) if lasts else pd.NaT)
    return {"bundle": f"{site}_{short}",
            "site": site, "trade": trade, "trade_short": short,
            "target_aas_id": m.get("target_aas_id"), "generated_at": m.get("generated_at"),
            "start_utc": start, "end_utc": end,
            "series_count": m.get("series_count", m.get("n_series", len(series))), "points": pts,
            "source": src, "dir": d}


def find_parts(sources: list, extract_dir: Path | None = None) -> pd.DataFrame:
    """One row per export part. `dir` sources are searched recursively for manifest.json; `zips` sources are
    globbed, and only zips whose manifest lists at least one sample are extracted (once) to extract_dir."""
    rows = []
    for src in sources:
        if "dir" in src:
            skip = src.get("skip", [])
            for m in sorted(Path(src["dir"]).rglob("manifest.json")):
                rel = m.relative_to(src["dir"]).parts
                if ".ipynb_checkpoints" in m.parts or any(fnmatch.fnmatch(p, pat) for p in rel for pat in skip):
                    continue
                head = json.loads(m.read_text(encoding="utf-8"))
                ser = manifest_series(head, lambda p=m.parent: pd.read_csv(p / "datapoints.csv", dtype=str))
                rows.append({**_manifest_head(head, m.parent.name, str(m.parent), ser),
                             "fingerprint": dir_fingerprint(m.parent)})
        if "zips" in src:
            found = sorted(glob.glob(src["zips"]))
            if not found:                  # a silently missing site would cost a whole (overnight) run
                raise SystemExit(f"No file matches the zips pattern {src['zips']}")
            for z in found:
                with zipfile.ZipFile(z) as zf:
                    names = zf.namelist()
                    mname = [n for n in names if n.endswith("manifest.json")][0]
                    head = json.loads(zf.read(mname))
                    dname = [n for n in names if n.endswith("datapoints.csv")]
                    ser = manifest_series(head, lambda: pd.read_csv(zf.open(dname[0]), dtype=str))
                    if sum(s.get("n_points") or 0 for s in ser) == 0:
                        continue                                  # listed series, but no sample in this month
                    target = Path(extract_dir) / Path(z).stem
                    fp = file_fingerprint(z)
                    stamp = target / ".source_fingerprint"
                    if not (target / mname).exists() or not stamp.exists() or stamp.read_text() != fp:
                        if target.exists():
                            shutil.rmtree(target)          # stale extraction of an older zip
                        zf.extractall(target)
                        stamp.write_text(fp)
                rows.append({**_manifest_head(head, Path(z).name, str((target / mname).parent), ser),
                             "fingerprint": fp})
    return pd.DataFrame(rows)


def file_fingerprint(path) -> str:
    """Name, size and modification time of a source file: changes when the file is replaced."""
    st = os.stat(path)
    return json.dumps([Path(path).name, st.st_size, st.st_mtime_ns])


def dir_fingerprint(part_dir) -> str:
    """Number, total size and latest modification time of the series files of an unpacked part."""
    n = size = latest = 0
    sdir = Path(part_dir) / "series"
    if sdir.is_dir():
        for e in os.scandir(sdir):
            if e.is_file():
                st = e.stat()
                n, size, latest = n + 1, size + st.st_size, max(latest, st.st_mtime_ns)
    return json.dumps([Path(part_dir).name, n, size, latest])


def find_bundles(raw: Path) -> pd.DataFrame:
    """Backwards-compatible helper: every unpacked bundle below `raw`, one part per bundle."""
    return find_parts([{"dir": str(raw)}])


def _strip_number(s: pd.Series) -> pd.Series:
    return s.fillna("").str.replace(r"\s*\d+$", "", regex=True)


def normalise_module(names: pd.Series, suffixes=()) -> pd.Series:
    """Module part of the semantic key: trailing number removed ("Luftkanal 5" -> "Luftkanal"), then a trailing
    air-direction word ("Luftkanal Zuluft" -> "Luftkanal"), because the medium level already carries it."""
    mod = _strip_number(names)
    if suffixes:
        mod = mod.str.replace(r"\s+(?:" + "|".join(map(re.escape, suffixes)) + r")$", "", regex=True)
        mod = _strip_number(mod)
    return mod


def plant_label(name, path_id, generic=()) -> str:
    """Equipment code of a plant: the code in brackets, a whitelisted generic name, or 'P' + hash of the asset id.
    Never returns a free-text plant name (confidentiality)."""
    name = name or ""
    m = re.search(r"\(([^)]+)\)", name)
    if m:
        return m.group(1).strip()
    if name in generic:
        return name
    return "P" + hashlib.sha1(str(path_id or name).encode("utf-8")).hexdigest()[:6]


def _cell(csv, datapoint_id, col):
    """One value of datapoints.csv (indexed by datapoint_id), or None if the file, row, column or value is missing."""
    if csv is None or col not in csv.columns or datapoint_id not in csv.index:
        return None
    v = csv.at[datapoint_id, col]
    return None if pd.isna(v) else v


def load_datapoints(parts: pd.DataFrame, generic_plants=(), module_suffixes=()) -> pd.DataFrame:
    """One row per datapoint. A datapoint that appears in several parts gets its metadata from the most recent
    part, n_points summed and first/last sample over all parts."""
    rows = []
    for b in parts.itertuples():
        m = json.loads((Path(b.dir) / "manifest.json").read_text(encoding="utf-8"))
        gen = getattr(b, "generated_at", None) or ""
        csv = None
        series = m.get("series") or []
        if not series or any("path" not in s for s in series):   # hierarchy (or everything) only in datapoints.csv
            raw = pd.read_csv(Path(b.dir) / "datapoints.csv", dtype=str)
            if not series:
                series = series_from_datapoints(raw)
            csv = raw.set_index("datapoint_id")
        for s in series:
            if "path" not in s:
                row = csv.loc[s["datapoint_id"]] if s["datapoint_id"] in csv.index else pd.Series(dtype=str)
                get = lambda c: None if pd.isna(row.get(c)) else row.get(c)   # noqa: E731
                s = {**s, "path": {lvl: get(f"{lvl}_name") for lvl in LEVELS},
                     "path_ids": {lvl: get(f"{lvl}_id") for lvl in LEVELS}}
            r = {"bundle": b.bundle, "site": b.site, "trade_short": b.trade_short, "generated_at": gen,
                 "datapoint_id": s["datapoint_id"], "n_points": s["n_points"],
                 "first_ms": s.get("first_ms"), "last_ms": s.get("last_ms"),
                 "nlp_label": s.get("nlp_label"), "property_type": s.get("property_type"),
                 "unit": s.get("unit"), "semantic_id": s.get("semantic_id"),
                 "assigned_twin_id": s.get("assigned_twin_id"),
                 # v2.0 type columns (kind of plant/module/medium/aggregate and their vocabulary ids); None for v1
                 # and other exports without them. AP1 only carries them (meta/datapoints.parquet) for the report's
                 # cross-table and later stages; the classification never uses them (decisions 11.12.2026)
                 **{c: _cell(csv, s["datapoint_id"], c) for c in TYPE_COLS}}
            for lvl in LEVELS:
                r[f"{lvl}_name"] = s["path"].get(lvl)
                r[f"{lvl}_id"] = s["path_ids"].get(lvl)
            rows.append(r)
    dp = pd.DataFrame(rows)
    if dp.datapoint_id.duplicated().any():
        agg = dp.groupby("datapoint_id").agg(n_points=("n_points", "sum"), first_ms=("first_ms", "min"),
                                             last_ms=("last_ms", "max"), n_parts=("bundle", "size"))
        dp = (dp.sort_values("generated_at").drop_duplicates("datapoint_id", keep="last")
              .drop(columns=["n_points", "first_ms", "last_ms"]).merge(agg, on="datapoint_id"))
    else:
        dp["n_parts"] = 1
    dp = dp.drop(columns="generated_at").reset_index(drop=True)
    dp["plant_code"] = [plant_label(n, i, generic_plants) for n, i in zip(dp.plant_name, dp.plant_id)]
    dp["mod_t"] = normalise_module(dp.module_name, module_suffixes)
    dp["med_t"] = dp.medium_name.fillna("")
    dp["agg_t"] = _strip_number(dp.aggregate_name)
    dp["key"] = dp.mod_t + " | " + dp.med_t + " | " + dp.agg_t + " | " + dp.property_type.fillna("")
    dp["has_data"] = dp.n_points > 0
    dp["role"] = [assign_role(p, u) for p, u in zip(dp.property_type.fillna(""), dp.unit)]
    return dp


EVENT_RE = re.compile(r"Fault|Alarm|Maintenance|Warning|Danger|FrostProtection")
COMMANDS = {"ControlCommand", "ReturnControlCommand", "SetpointDriveSignal", "SetpointSpeed", "ControlCommandCalculated"}
SETPOINT_RE = re.compile(r"Setpoint|SetPoint|Limit|^OutdoorTemperatureX|^SetpointY|ControlValueTemperature|"
                         r"SwitchingHysteresis|^Request")
STATE_LIKE = {"OperatingModeFeedbackSignal"}
MEASUREMENT_LIKE = {"Eficiency"}


def assign_role(prop: str, unit) -> str:
    """AP1.2 default role rules, applied in order. 'unknown' keys stay excluded until reviewed."""
    if prop == "DatapointNotDefined" or prop.startswith("Bacnet"):
        return "excluded"
    if unit == "Binär":
        return "event" if EVENT_RE.search(prop) else "state"
    if prop.startswith("MeasuredValueOutdoor"):
        return "context"
    if unit == "kWh" or "Quantity" in prop or "EnergyConsumption" in prop:
        return "counter"
    if prop.startswith("MeasuredValue") or prop in MEASUREMENT_LIKE:
        return "measurement"
    if prop in COMMANDS:
        return "command"
    if prop in STATE_LIKE:
        return "state"
    if SETPOINT_RE.search(prop):
        return "setpoint"
    return "unknown"


def refine_configuration(dp: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Setpoints with at most 3 distinct values over the window are configuration (AP1.2)."""
    dp = dp.merge(stats[["datapoint_id", "n_distinct"]], on="datapoint_id", how="left")
    cfg = (dp.role == "setpoint") & (dp.n_distinct.fillna(0) <= 3)
    dp.loc[cfg, "role"] = "configuration"
    return dp
