"""Load the YAML configuration in ../../config."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def _load(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


PATHS = _load("paths.yaml")
CLEANING = _load("cleaning.yaml")
TEMPLATES = _load("unit_templates.yaml")

RAW = Path(PATHS["raw_data"])
WORK = Path(PATHS["work_data"])
REPORTS = Path(PATHS["reports"])
TZ = PATHS["timezone"]


def require_vault() -> None:
    """Stop with a clear message when the encrypted container holding RAW and WORK is not mounted."""
    missing = [p for p in (RAW, WORK) if not p.exists()]
    if missing:
        raise SystemExit(
            "Data not found: " + ", ".join(str(p) for p in missing) + ".\n"
            "Mount the vault first: & 'D:\\Programming\\BA works\\vault\\mount_vault.ps1'")


def run_config(name: str = "main") -> dict:
    """Resolved settings of one AP1 run: sources, UTC window, local dates, work and report folders."""
    require_vault()
    r = PATHS["runs"][name]
    d0, d1 = (pd.Timestamp(x) for x in r["local_dates"])
    if r.get("window_utc"):
        window = tuple(pd.Timestamp(x) for x in r["window_utc"])
    else:
        window = (d0.tz_localize(TZ).tz_convert("UTC"),
                  (d1 + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC"))
    return {"name": name, "sources": r["sources"], "window": window,
            "local_dates": pd.date_range(d0, d1, freq="D").date,
            "work": WORK / r["work_subdir"] if r.get("work_subdir") else WORK,
            "reports": REPORTS / r["report_subdir"]}
