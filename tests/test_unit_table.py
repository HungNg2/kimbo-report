"""AP6.1 equipment table (unit_table.py), on synthetic AP1 data only. Run with `python tests/test_unit_table.py`."""
import copy
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kimbo_ba import package, unit_table   # noqa: E402

D0 = date(2026, 6, 1)                      # a Monday


def fake_inputs(n_days=56):
    """AP2 A_raw (AHU days kept by AP2, with ON_hours) and AP1 unit_day of five units at site s1: a 24/7 AHU, an
    AHU that is almost always off, a working-day AHU, an every-day AHU, and a heating loop (only in unit_day).
    Day 5 is invalid in AP1 and missing from A_raw. AP1's old fan_on_hours is set to a WRONG value (24) on purpose:
    the table must not read it."""
    ud, ar = [], []
    for k in range(n_days):
        d = D0 + timedelta(days=k)
        wend = d.weekday() >= 5
        for u, h in (("s1_Ahu24", 23.75), ("s1_AhuOff", 0.0 if k % 10 else 3.0),
                     ("s1_AhuWork", 0.0 if wend else 11.0), ("s1_AhuDaily", 8.0)):
            ud.append({"unit_id": u, "site": "s1", "cls": "ahu", "local_date": d, "valid": k != 5,
                       "fan_on_hours": 24.0, "status": "ok"})
            if k != 5:
                ar.append({"unit_id": u, "local_date": d, "ON_hours": h, "ON_first": np.nan})
        ud.append({"unit_id": "s1_Loop", "site": "s1", "cls": "heating_loop", "local_date": d, "valid": True,
                   "fan_on_hours": np.nan, "status": "ok"})
    return pd.DataFrame(ar), pd.DataFrame(ud)


def fake_unit_day(n_days=56) -> pd.DataFrame:
    return fake_inputs(n_days)[1]


def fake_a_raw(n_days=56) -> pd.DataFrame:
    return fake_inputs(n_days)[0]


def fake_context(n_days=56, holiday=2) -> pd.DataFrame:
    rows = [{"site": "s1", "local_date": D0 + timedelta(days=k), "is_weekend": (D0 + timedelta(days=k)).weekday() >= 5,
             "is_holiday": k == holiday} for k in range(n_days)]
    return pd.DataFrame(rows)


def cfg():
    return copy.deepcopy(package.load_review())


def test_schedule_types_and_measures():
    a, ud = fake_inputs()
    t = unit_table.table(a, ud, fake_context(), cfg()).set_index("unit_id")
    assert "s1_Loop" not in t.index and len(t) == 4
    assert t.loc["s1_Ahu24", "schedule_type"] == "24/7" and t.loc["s1_Ahu24", "share_long_run"] == 1.0
    assert t.loc["s1_AhuOff", "schedule_type"] == "mostly off"       # AP1 fan_on_hours (24) is NOT read
    assert t.loc["s1_AhuWork", "schedule_type"] == "working days only"
    assert t.loc["s1_AhuWork", "median_working_h"] == 11.0 and t.loc["s1_AhuWork", "median_weekend_h"] == 0.0
    assert t.loc["s1_AhuDaily", "schedule_type"] == "every day"
    assert t.loc["s1_Ahu24", "valid_days"] == 55                       # the invalid day is left out
    ud.loc[(ud.unit_id == "s1_Ahu24") & (ud.local_date == D0 + timedelta(days=9)), "valid"] = False
    t2 = unit_table.table(a, ud, fake_context(), cfg()).set_index("unit_id")
    assert t2.loc["s1_Ahu24", "valid_days"] == 54                      # AP1 valid = False also drops an A_raw day
    try:
        unit_table.table(a, ud[ud.unit_id != "s1_Ahu24"], fake_context(), cfg())
        raise AssertionError("unit without a site accepted")
    except ValueError:
        pass


def test_run_hours_are_d34_quarter_hours_not_ap1_hours():
    """AP2.1 / D-34: a single 15-min bin at 100 % is 0.25 h (the old AP1 hourly rule made it 1 h), and a bin
    without fan data is neither on nor off: it adds no run time and does not split a run into two starts."""
    from kimbo_ba.features import ahu_day_features
    tz = "Europe/Berlin"
    idx = pd.date_range(pd.Timestamp("2026-06-02").tz_localize(tz), periods=96 * 2, freq="15min").tz_convert("UTC")
    fan = np.zeros(len(idx))
    fan[40] = 100.0                                                    # day 1: one bin at 100 % (10:00-10:15)
    fan[96 + 24: 96 + 72] = 80.0                                       # day 2: runs 06:00-18:00 ...
    fan[96 + 40: 96 + 44] = np.nan                                     # ... with one hour of missing fan data
    w = pd.DataFrame({"FAN": fan, "T_sup": 20.0, "T_ext": 21.0}, index=idx)
    A = ahu_day_features(w, tz)
    d1, d2 = A.index[0], A.index[1]
    assert A.loc[d1, "ON_hours"] == 0.25                               # not 1 h
    assert A.loc[d2, "ON_hours"] == 11.0                               # 12 h minus the unknown hour, not "off"
    assert A.loc[d2, "FAN_starts"] == 1                                # the gap does not create a stop
    hourly_old = (pd.Series(fan[:96]).groupby(np.arange(96) // 4).mean() > 5).sum()
    assert hourly_old == 1                                             # the replaced AP1 rule: a full hour
    a = A.reset_index().assign(unit_id="s1_AhuX")
    ud = pd.DataFrame({"unit_id": "s1_AhuX", "site": "s1", "local_date": A.index, "valid": True,
                       "fan_on_hours": [1.0, 12.0]})
    t = unit_table.table(a, ud, None, cfg()).set_index("unit_id")
    assert t.loc["s1_AhuX", "median_working_h"] == (0.25 + 11.0) / 2  # ON_hours, not fan_on_hours
    c = cfg()
    c["equipment_table"]["run_hours"] = "fan_on_hours"
    try:
        unit_table.table(a, ud, None, c)
        raise AssertionError("AP1 fan_on_hours accepted as source")
    except ValueError:
        pass


def test_holidays_are_not_working_days():
    a, ud = fake_inputs()
    a.loc[(a.unit_id == "s1_AhuWork") & (a.local_date == D0 + timedelta(days=2)), "ON_hours"] = 0.0
    with_h = unit_table.table(a, ud, fake_context(holiday=2), cfg()).set_index("unit_id")
    assert with_h.loc["s1_AhuWork", "median_working_h"] == 11.0
    no_ctx = unit_table.table(a, ud, None, cfg()).set_index("unit_id")   # weekday from the date when no context
    assert no_ctx.loc["s1_AhuWork", "median_weekend_h"] == 0.0


def test_rules_come_from_the_review_file():
    c = cfg()
    a, ud = fake_inputs()
    c["equipment_table"]["long_run_h"] = 24
    t = unit_table.table(a, ud, fake_context(), c).set_index("unit_id")
    assert t.loc["s1_Ahu24", "share_long_run"] == 0.0 and t.loc["s1_Ahu24", "schedule_type"] == "every day"
    c["equipment_table"]["schedule_types"][0]["if"] = "share_long_run >= 0.5; import os"
    try:
        unit_table.table(a, ud, fake_context(), c)
        raise AssertionError("free-form rule accepted")
    except ValueError:
        pass


def test_rater_file_shows_registered_types_with_the_question_and_no_scores():
    c = cfg()
    t = unit_table.table(*fake_inputs(), fake_context(), c)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "equipment_table_ahu.xlsx"
        n = unit_table.write_rater_table(p, t, c)
        assert n == 2
        ws = load_workbook(p)["Equipment"]
        head = [x.value for x in ws[4]]
        assert head[0] == "Unit" and head[6] == c["equipment_table"]["question"] and head[7] == "Comment"
        units = [ws.cell(r, 1).value for r in range(5, 5 + n)]
        assert units == ["s1_Ahu24", "s1_AhuOff"]
        assert ['"Yes,No,Don\'t know"'] == [v.formula1 for v in ws.data_validations.dataValidation]
        text = " ".join(str(x.value) for row in ws.iter_rows() for x in row if x.value is not None).lower()
        assert not any(w in text for w in ("score", "rank", "kmeans", "forest", "hbos", "lof ", "candidate"))
    k = unit_table.counts(t, c)
    assert k == {"units": 4, "per_type": {"24/7": 1, "every day": 1, "mostly off": 1, "working days only": 1},
                 "shown_to_rater": 2}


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
