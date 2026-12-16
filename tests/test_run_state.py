"""Tests of the fan run-state check (R-19: counts C-03 and C-05, day flag run_state_unconfirmed) on synthetic data.
Run with `python tests/test_run_state.py`."""
import re
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from kimbo_ba import run_state                 # noqa: E402
import report_run_state                         # noqa: E402

TZ = "Europe/Berlin"
FIRST = date(2026, 6, 1)                        # Monday
N_DAYS = 7
GHOST_DAY = FIRST + timedelta(days=2)           # u2: fan commanded on, supply air stays at the off level
NIGHT_DAY = FIRST + timedelta(days=3)           # u1: runs all 24 h, so the day has no off cells
SHORT_DAY = FIRST + timedelta(days=4)           # u1: fan on for 30 minutes only
INVALID_DAY = FIRST + timedelta(days=1)         # u2: not a valid day
DATE = re.compile(r"20\d\d-\d\d-\d\d")


def fake(seed=0):
    """unit_ts / unit_day / unit_catalog as AP1 writes them: two AHUs of site s1 that run 06-18 h, plus one
    incomplete AHU and one heating loop that must be ignored."""
    rng = np.random.default_rng(seed)
    a = pd.Timestamp(FIRST).tz_localize(TZ)
    b = (pd.Timestamp(FIRST) + pd.Timedelta(days=N_DAYS)).tz_localize(TZ)
    idx = pd.date_range(a, b, freq="15min", inclusive="left").tz_convert("UTC")
    loc = idx.tz_convert(TZ)
    day = np.asarray(loc.date)
    rows = []
    for u in ("s1_Ahu01", "s1_Ahu02", "s1_Ahu03"):
        run = (loc.hour >= 6) & (loc.hour < 18)
        if u == "s1_Ahu01":
            run = run | (day == NIGHT_DAY)
            run = np.where(day == SHORT_DAY, (loc.hour == 6) & (loc.minute < 30), run)
        fan = np.where(run, 80.0, 0.0)
        sup = np.where(run, 18.0, 25.0) + rng.normal(0, 0.1, len(idx))
        if u == "s1_Ahu02":
            sup = np.where(day == GHOST_DAY, 25.0 + rng.normal(0, 0.1, len(idx)), sup)
        for role, v in (("FAN", fan), ("T_sup", sup), ("T_ext", sup + 2.0)):
            rows.append(pd.DataFrame({"ts_utc": idx, "value": v, "interpolated": False, "unit_id": u, "role": role}))
    rows.append(pd.DataFrame({"ts_utc": idx, "value": 45.0, "interpolated": False, "unit_id": "s1_HK1", "role": "F"}))
    unit_ts = pd.concat(rows, ignore_index=True)
    days = [FIRST + timedelta(days=i) for i in range(N_DAYS)]
    ud = pd.DataFrame([(u, d) for u in ("s1_Ahu01", "s1_Ahu02", "s1_Ahu03", "s1_HK1") for d in days],
                      columns=["unit_id", "local_date"])
    ud["valid"] = ~((ud.unit_id == "s1_Ahu02") & (ud.local_date == INVALID_DAY))
    cat = pd.DataFrame({"unit_id": ["s1_Ahu01", "s1_Ahu02", "s1_Ahu03", "s1_HK1"],
                        "cls": ["ahu", "ahu", "ahu_incomplete", "heating_loop"],
                        "status": ["ok", "ok", "incomplete", "ok"], "site": "s1"})
    rv = pd.DataFrame([(u, r, d) for u in ("s1_Ahu01", "s1_Ahu02") for r in ("FAN", "T_sup", "T_ext") for d in days],
                      columns=["unit_id", "role", "local_date"])
    rv["valid"] = True
    lost = (rv.unit_id == "s1_Ahu01") & (rv.role == "FAN") & (rv.local_date == FIRST + timedelta(days=5))
    rv.loc[lost, "valid"] = False                                   # C-03: supply and extract valid, fan not
    both = (rv.unit_id == "s1_Ahu01") & (rv.local_date == FIRST + timedelta(days=6)) & rv.role.isin(["FAN", "T_sup"])
    rv.loc[both, "valid"] = False                                   # not C-03: supply air is invalid too
    return unit_ts, ud, cat, rv


def _row(d, u, day):
    return d[(d.unit_id == u) & (d.local_date == day)].iloc[0]


def test_ghost_running_day_is_flagged_and_normal_days_are_not():
    ts, ud, cat, _ = fake()
    d = run_state.days(ts, ud, cat, TZ)
    assert bool(_row(d, "s1_Ahu02", GHOST_DAY).run_state_unconfirmed)
    flagged = d[d.run_state_unconfirmed]
    assert list(zip(flagged.unit_id, flagged.local_date)) == [("s1_Ahu02", GHOST_DAY)]


def test_only_valid_days_of_complete_ahus_are_checked():
    ts, ud, cat, _ = fake()
    d = run_state.days(ts, ud, cat, TZ)
    assert set(d.unit_id) == {"s1_Ahu01", "s1_Ahu02"}
    assert INVALID_DAY not in set(d[d.unit_id == "s1_Ahu02"].local_date)
    assert len(d) == 2 * N_DAYS - 1


def test_day_without_off_cells_is_not_evaluable_and_short_run_is_not_active():
    ts, ud, cat, _ = fake()
    d = run_state.days(ts, ud, cat, TZ)
    night = _row(d, "s1_Ahu01", NIGHT_DAY)
    assert night.fan_on_cells == 96 and night.off_cells == 0
    assert bool(night.active) and not bool(night.evaluable) and not bool(night.run_state_unconfirmed)
    short = _row(d, "s1_Ahu01", SHORT_DAY)
    assert short.fan_on_cells == 2 and not bool(short.active) and not bool(short.run_state_unconfirmed)


def test_band_is_inclusive_and_uses_every_on_cell():
    on = pd.Series([25.5, 24.5, 25.0])
    assert run_state.unconfirmed(on, off_median=25.0, band_K=0.5)
    assert not run_state.unconfirmed(pd.concat([on, pd.Series([26.0])]), off_median=25.0, band_K=0.5)


def test_c03_counts_days_lost_to_the_fan_channel_alone():
    _, _, cat, rv = fake()
    c = run_state.c03_days(rv, cat)
    assert list(zip(c.unit_id, c.local_date)) == [("s1_Ahu01", FIRST + timedelta(days=5))]


def test_summary_per_site_and_unit_has_counts_only():
    ts, ud, cat, rv = fake()
    d = run_state.days(ts, ud, cat, TZ)
    site, unit = run_state.summary(d, run_state.c03_days(rv, cat), cat)
    s = site.set_index("site").loc["s1"]
    assert s.valid_days == 2 * N_DAYS - 1 and s.flagged_days == 1 and s.c03_days == 1
    assert s.active_days == s.evaluable_days + 1                    # the 24-hour day of u1
    assert unit.set_index("unit_id").loc["s1_Ahu02", "flagged_days"] == 1


def test_script_writes_day_table_and_report_without_dates_or_values():
    ts, ud, cat, rv = fake()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = tmp / "ap1"
        ap1.mkdir()
        ts.to_parquet(ap1 / "unit_ts.parquet", index=False)
        ud.to_parquet(ap1 / "unit_day.parquet", index=False)
        cat.to_parquet(ap1 / "unit_catalog.parquet", index=False)
        rv.to_parquet(ap1 / "role_validity.parquet", index=False)
        report_run_state.main(ap1, tmp / "rep", "fake")
        out = pd.read_parquet(ap1 / "run_state.parquet")
        assert int(out.run_state_unconfirmed.sum()) == 1
        rep = (tmp / "rep" / "RUN_STATE_report.md").read_text(encoding="utf-8")
        assert "C-05" in rep and "C-03" in rep
        assert not DATE.search(rep), "report must not list unit-days"
        assert "25." not in rep and "18." not in rep, "report must not show temperatures"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                           # report every failure, not only the first
            failed += 1
            print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
