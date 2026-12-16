"""Pre-flight check of the student datasets before `run_ap1.py --run student`.

Reads only the manifest and the header line of datapoints.csv inside each stitched zip: key names, counts,
timestamps and sizes. It reads no series file and prints no reading, so its output may be shared.

Usage: python check_student_data.py
"""
import io
import json
import shutil
import sys
import zipfile
from glob import glob
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba.config import PATHS, WORK, require_vault       # noqa: E402
from kimbo_ba.discover import resolve_trade, manifest_series  # noqa: E402

require_vault()

src = [s["zips"] for s in PATHS["runs"]["student"]["sources"] if "zips" in s][0]
zips = sorted(glob(src))
print(f"zips found: {len(zips)}")
if not zips:
    sys.exit("No stitched zip found. Put the folder 'Student_Datasets' into the raw-data folder (see paths.yaml).")

need, problems, seen = 0, [], {}
for z in zips:
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        man = [n for n in names if n.endswith("manifest.json")]
        dps = [n for n in names if n.endswith("datapoints.csv")]
        n_series_files = sum("/series/" in n.replace("\\", "/") or n.startswith("series/") for n in names)
        unpacked = sum(i.file_size for i in zf.infolist())
        need += unpacked
        if not man:
            problems.append(f"{Path(z).name}: no manifest.json")
            continue
        m = json.loads(zf.read(man[0]))
        cols = list(pd.read_csv(io.BytesIO(zf.read(dps[0])), nrows=0).columns) if dps else []
        listed = len(m.get("series") or [])
        try:                     # same logic as the pipeline: manifest series, else the rows of datapoints.csv
            s = manifest_series(m, lambda: pd.read_csv(io.BytesIO(zf.read(dps[0])), dtype=str))
        except (ValueError, IndexError) as e:
            s = []
            problems.append(f"{Path(z).name}: series list not readable: {e}")
        first = [x["first_ms"] for x in s if x.get("first_ms")]
        last = [x["last_ms"] for x in s if x.get("last_ms")]
        _, short = resolve_trade(m.get("target_name"), Path(z).name)
        print(f"\n== {Path(z).name}  ({Path(z).stat().st_size / 1e6:.0f} MB zipped, {unpacked / 1e9:.1f} GB unpacked)")
        print(f"   manifest keys : {sorted(k for k in m if k != 'series')} | n_series: {m.get('n_series')}")
        print(f"   customer_id   : {m.get('customer_id')} | target_name: {m.get('target_name')!r} -> trade: {short}")
        print(f"   series        : {listed} listed in manifest; used: {len(s)} "
              f"({'manifest' if listed else 'datapoints.csv'}), {sum((x.get('n_points') or 0) > 0 for x in s)} "
              f"with readings, {n_series_files} series files, {sum(x.get('n_points') or 0 for x in s):,} readings")
        if first:
            print(f"   first / last  : {pd.to_datetime(min(first), unit='ms', utc=True):%Y-%m-%d %H:%M} / "
                  f"{pd.to_datetime(max(last), unit='ms', utc=True):%Y-%m-%d %H:%M} UTC")
        print(f"   series keys   : {sorted(s[0]) if s else []}")
        print(f"   datapoints.csv: all columns: {cols}")
        if s and not (s[0].get("property_type") and "n_points" in s[0]):
            problems.append(f"{Path(z).name}: series without property_type or n_points")
        if s and sum((x.get("n_points") or 0) > 0 for x in s) == 0:
            problems.append(f"{Path(z).name}: no series with readings (the pipeline would skip this zip)")
        if short is None:
            problems.append(f"{Path(z).name}: unknown trade -> add its target_name to TRADE_SHORT in discover.py")
        else:
            seen.setdefault(f"{m.get('customer_id') or Path(z).name.split('_')[0]}_{short}", []).append(Path(z).name)
        if not (s and "path" in s[0]) and not any(c.endswith("_name") for c in cols):
            problems.append(f"{Path(z).name}: no hierarchy in manifest or datapoints.csv")

for bundle, files in seen.items():
    if len(files) > 1:
        problems.append(f"{bundle}: {len(files)} zips map to the same site x trade: {files}")
print(f"\nbundles (site_trade): {sorted(seen)}")

free = shutil.disk_usage(WORK.anchor).free
print(f"\nunpacked size of all zips: {need / 1e9:.1f} GB | free on {WORK.anchor} {free / 1e9:.0f} GB "
      f"(Parquet and temporary files need roughly as much again)")
if need * 2 > free:
    problems.append("probably not enough free disk space")
print("\nproblems:", problems or "none — ready for `python run_ap1.py --run student`")
