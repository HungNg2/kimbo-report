"""RQ1 cleaning-off branch (AP2.8 item 5, prereg rq1.cleaning_off, C-13, D-70) on synthetic data only: the AP1
switch in clean.clean_series, the separate AP1 folder, AP2 / Isolation-Forest-only scoring on it, the RQ1 table of
run_ap5.py and the refusals (never the main lists, never the package, never the main AP1 folder).
Run with `python tests/test_cleaning_off.py`."""
import json
import re
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kimbo_ba import clean, compare as C                              # noqa: E402
from kimbo_ba.config import CLEANING                                  # noqa: E402
from kimbo_ba.select import episodes                                  # noqa: E402
from test_pipeline import P, FIRST, fake_ap1, fast                    # noqa: E402

OFF = tuple(P["rq1"]["cleaning_off"]["disable"])


def _series():
    """A 1-min supply temperature with an exact-0 placeholder, an out-of-range value and an isolated spike."""
    idx = pd.date_range("2026-06-01 06:00", periods=240, freq="1min", tz="UTC")
    s = pd.Series(20.0 + 0.01 * np.arange(240), index=idx)
    s.iloc[50] = 0.0
    s.iloc[100] = 500.0
    s.iloc[150] = 35.0
    return s


# ---------------------------------------------------------------- AP1 switch
def test_registered_cleaning_off_steps_are_the_three_ap1_cleaning_steps():
    assert OFF == clean.CLEANING_OFF_STEPS == ("sentinel", "plausible_range", "hampel")


def test_cleaning_on_removes_the_placeholder_the_out_of_range_value_and_the_spike():
    out, cnt = clean.clean_series(_series(), "T_sup", "air", True, True, CLEANING)
    assert cnt["sentinel"] == 1 and cnt["out_of_range"] == 1 and cnt["hampel"] == 1 and len(out) == 237


def test_cleaning_off_keeps_every_raw_value_and_counts_nothing():
    s = _series()
    out, cnt = clean.clean_series(s, "T_sup", "air", True, True, CLEANING, disable=OFF)
    pd.testing.assert_series_equal(out, s)
    assert cnt["sentinel"] == cnt["out_of_range"] == cnt["hampel"] == 0 and cnt["kept"] == cnt["raw"] == 240


def test_each_step_can_be_switched_off_alone_and_unknown_steps_are_refused():
    _, cnt = clean.clean_series(_series(), "T_sup", "air", True, True, CLEANING, disable=("hampel",))
    assert cnt["sentinel"] == 1 and cnt["out_of_range"] == 1 and cnt["hampel"] == 0
    try:
        clean.clean_series(_series(), "T_sup", "air", True, True, CLEANING, disable=("grid",))
        raise AssertionError("only the three registered steps can be switched off")
    except ValueError:
        pass


def test_cleaning_off_run_writes_to_its_own_folders_and_never_the_main_ap1_report():
    on = clean.ap1_paths(Path("/w"), Path("/r/student"), False)
    off = clean.ap1_paths(Path("/w"), Path("/r/student"), True)
    assert on == {"meta": Path("/w/meta"), "out": Path("/w/ap1"), "reports": Path("/r/student"),
                  "write_meta": True, "build_report": True, "disable": ()}
    assert off == {"meta": Path("/w/meta"), "out": Path("/w/ap1_cleaning_off"),
                   "reports": Path("/r/student_cleaning_off"), "write_meta": False, "build_report": False,
                   "disable": OFF}


def test_run_ap1_uses_the_switch_for_unit_series_only():
    """run_ap1.py runs only on the real data; this checks its source for the wiring the tests cannot run."""
    src = (ROOT / "run_ap1.py").read_text(encoding="utf-8")
    assert '"--cleaning-off"' in src and "clean.ap1_paths(" in src
    assert src.count("disable=DISABLE") == 1, "the switch reaches clean_role only (context stays cleaned)"
    assert "clean.write_cleaning_off_marker(" in src
    assert re.search(r'if PATHS\["build_report"\]:\s*\n\s*import report_ap1', src)


# ---------------------------------------------------------------- AP2 / scores on the cleaning-off AP1 output
def _write_ap1(folder: Path, off: bool) -> Path:
    """The synthetic AP1 output; the cleaning-off copy has one more valid day of u2 (day 20) and a hot hour on
    u1's day 40 that cleaning would have removed, plus the marker."""
    folder.mkdir()
    ts, ud, cat = fake_ap1()
    if off:
        ud.loc[(ud.unit_id == "s1_Ahu02") & (ud.local_date == FIRST + timedelta(days=20)), "valid"] = True
        day40 = pd.Timestamp(FIRST + timedelta(days=40)).tz_localize("Europe/Berlin").tz_convert("UTC")
        hot = (ts.unit_id == "s1_Ahu01") & (ts.role == "T_sup") & (ts.ts_utc >= day40 + pd.Timedelta(hours=9)) & \
              (ts.ts_utc < day40 + pd.Timedelta(hours=10))
        ts.loc[hot, "value"] = 95.0
        clean.write_cleaning_off_marker(folder, OFF, "fake")
    ts.to_parquet(folder / "unit_ts.parquet", index=False)
    ud.to_parquet(folder / "unit_day.parquet", index=False)
    cat.to_parquet(folder / "unit_catalog.parquet", index=False)
    dates = sorted({pd.Timestamp(x).date() for x in ud.local_date})
    rng = np.random.default_rng(0)
    ctx = pd.DataFrame({"site": "s1", "local_date": dates, "T_out_mean": 15 + rng.normal(size=len(dates))})
    ctx["T_out_min"] = ctx.T_out_mean - 5
    ctx["is_weekend"] = [x.weekday() >= 5 for x in dates]
    ctx["is_holiday"] = False
    ctx["possible_regional_holiday"] = False
    ctx.to_parquet(folder / "context_day.parquet", index=False)
    return folder


def _runs(tmp: Path):
    import run_ap2
    import run_scores
    ap1, off = _write_ap1(tmp / "ap1", False), _write_ap1(tmp / "ap1_cleaning_off", True)
    run_ap2.main(ap1, tmp / "ap2", tmp / "rep_ap2", P, 28, "fake")
    run_scores.main(tmp / "ap2", tmp / "scores", tmp / "rep_scores", fast(P), "fake", "0" * 40)
    run_ap2.main(off, tmp / "ap2_cleanoff", tmp / "rep_ap2_cleanoff", P, 28, "fake", cleaning_off=True)
    s, e, meta = run_scores.main(tmp / "ap2_cleanoff", tmp / "scores_cleanoff", tmp / "rep_scores_cleanoff", fast(P),
                                 "fake", "0" * 40)
    return ap1, off, meta


def test_cleaning_off_ap2_needs_the_marker_and_the_main_run_refuses_a_cleaning_off_folder():
    import run_ap2
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1, off = _write_ap1(tmp / "ap1", False), _write_ap1(tmp / "ap1_cleaning_off", True)
        for folder, flag, word in ((ap1, True, "cleaning_off"), (off, False, "cleaning-off")):
            try:
                run_ap2.main(folder, tmp / "x", tmp / "rx", P, 28, "fake", cleaning_off=flag)
                raise AssertionError(f"{folder.name} with cleaning_off={flag} must be refused")
            except SystemExit as e:
                assert word in str(e), e
        R = run_ap2.main(off, tmp / "ap2_cleanoff", tmp / "rep", P, 28, "fake", cleaning_off=True)
        assert R["meta"]["cleaning"] == "off" and R["meta"]["cleaning_disabled"] == list(OFF)
        assert "cleaning-off" in (tmp / "rep" / "AP2_report.md").read_text(encoding="utf-8")
        try:
            run_ap2.main(off, tmp / "y", tmp / "ry", P, 28, "fake", cleaning_off=True, reference="whole_window_per_unit")
            raise AssertionError("the cleaning-off branch runs with D-29 only")
        except SystemExit:
            pass


def test_cleaning_off_is_scored_with_isolation_forest_only_and_reported_by_run_ap5():
    import run_ap5
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1, off, meta = _runs(tmp)
        assert meta["sensitivity_run"] and meta["cleaning"] == "off"
        assert meta["methods"] == ["iforest", "iforest_other"]
        rs = (tmp / "rep_scores_cleanoff" / "SCORES_report.md").read_text(encoding="utf-8")
        assert "cleaning-off" in rs and "appendix only" in rs
        out = run_ap5.main(tmp / "scores", tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep_ap5", fast(P), "fake",
                           cleaning_off_dirs=(tmp / "scores_cleanoff", tmp / "ap2_cleanoff"))
        t = out["cleaning_off"]
        assert list(t.index) == ["iforest", "iforest_other"]
        assert (t.unit_days_off == t.unit_days_main + 1).all()        # u2's day 20 is valid without cleaning
        assert (t.eligible_in_both <= t[["eligible_main", "eligible_off"]].min(axis=1)).all()
        for c in ("jaccard_day_on_eligible_in_both", "jaccard_episode", "off_share_on_main_partial",
                  "off_share_on_main_gap_adjacent", "off_share_not_eligible_in_main", "weekend_share", "floor_share",
                  "valid_unit_days_main", "valid_unit_days_off"):
            assert c in t.columns, c
        rep = (tmp / "rep_ap5" / "AP5_report.md").read_text(encoding="utf-8")
        assert "Cleaning-off branch" in rep
        assert not re.search(r"20\d\d-\d\d-\d\d", rep) and "s1_Ahu" not in rep
        try:
            run_ap5.main(tmp / "scores_cleanoff", tmp / "ap2_cleanoff", ap1 / "context_day.parquet", tmp / "rx",
                         fast(P), "fake")
            raise AssertionError("cleaning-off scores must never be the main AP5 input")
        except SystemExit as e:
            assert "cleaning" in str(e)
        none = run_ap5.main(tmp / "scores", tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep_n", fast(P), "fake")
        assert none["cleaning_off"] is None
        assert "--cleaning-off" in (tmp / "rep_n" / "AP5_report.md").read_text(encoding="utf-8")


def test_cleaning_off_table_counts_off_candidates_on_days_the_main_run_flags_or_excludes():
    d = lambda i: FIRST + timedelta(days=i)                                          # noqa: E731
    idx = pd.MultiIndex.from_tuples([("s1_u1", d(i)) for i in range(10)], names=["unit_id", "local_date"])
    main = pd.DataFrame({"site": "s1", "eligible": True, "partial": False, "gap_adjacent": False,
                         "iforest": np.arange(10.0), "iforest_other": np.arange(10.0)}, index=idx)
    main.loc[("s1_u1", d(3)), "partial"] = True
    main.loc[("s1_u1", d(4)), "eligible"] = False
    off_idx = idx.append(pd.MultiIndex.from_tuples([("s1_u1", d(10))], names=["unit_id", "local_date"]))
    off = pd.DataFrame({"site": "s1", "eligible": True, "gap_adjacent": False, "floor_any_A": False,
                        "floor_any_B": False, "iforest": np.arange(11.0), "iforest_other": np.arange(11.0)},
                       index=off_idx)
    for s, days in ((main, [8, 9]), (off, [3, 4, 9, 10])):
        for m in ("iforest", "iforest_other"):
            s[f"cand_{m}"] = s.index.isin([("s1_u1", d(i)) for i in days])

    def eps(s):
        out = []
        for m in ("iforest", "iforest_other"):
            c = s[s[f"cand_{m}"]].reset_index()[["unit_id", "local_date", m]].rename(columns={m: "score"})
            out.append(episodes(c).assign(method=m))
        return pd.concat(out, ignore_index=True)

    t = C.cleaning_off_table(main, eps(main), off, eps(off), counts_main={"valid_unit_days": 10},
                             counts_off={"valid_unit_days": 11})
    r = t.loc["iforest"]
    assert r.eligible_in_both == 9 and r.candidates_main == 2 and r.candidates_off == 4
    assert r.jaccard_day_on_eligible_in_both == 1 / 3          # common eligible: main {8, 9}, off {3, 9}
    assert r.off_share_on_main_partial == 0.25                 # day 3
    assert r.off_share_not_eligible_in_main == 0.5             # day 4 (not eligible), day 10 (not in main)
    assert r.valid_unit_days_main == 10 and r.valid_unit_days_off == 11


def test_run_package_refuses_the_cleaning_off_folders():
    import run_package
    try:
        run_package.load_inputs(Path("/nonexistent/scores_cleanoff"), Path("/nonexistent/ap2_cleanoff"))
        raise AssertionError("the cleaning-off branch must be refused")
    except SystemExit as e:
        assert "package" in str(e)


def test_package_check_refuses_cleaning_off_and_branch_scores_even_if_sensitivity_run_is_false():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_package import HASHES, meta_for
    from kimbo_ba import package
    H = HASHES
    args = (H["scoring_commit"], H["scoring_sha256"], H["review_sha256"], "ahu", H["review_commit"], H["scoring_file"])
    package.check_scores_meta(meta_for(cleaning="on", reference="d29"), *args)
    for kw in ({"cleaning": "off"}, {"reference": "daytype_centre"}, {"reference": "whole_window_per_unit"}):
        try:
            package.check_scores_meta(meta_for(**kw), *args)
            raise AssertionError(f"accepted {kw}")
        except SystemExit as e:
            assert "package" in str(e)


def test_cleaning_off_rows_are_matched_by_representation_not_by_default_or_other():
    """C-13 (advisor 14.12, concern 1): if Q4 picks another default representation without cleaning, the cleaning-off
    iforest scored the main run's iforest_other representation; the rows must compare A with A and B with B."""
    d = lambda i: FIRST + timedelta(days=i)                                          # noqa: E731
    idx = pd.MultiIndex.from_tuples([("s1_u1", d(i)) for i in range(6)], names=["unit_id", "local_date"])
    s = pd.DataFrame({"eligible": True, "iforest": np.arange(6.0), "iforest_other": -np.arange(6.0)}, index=idx)
    s["cand_iforest"] = s.index.isin([("s1_u1", d(5))])
    s["cand_iforest_other"] = s.index.isin([("s1_u1", d(0))])
    eps = pd.DataFrame({"method": ["iforest", "iforest_other"], "start": [d(5), d(0)]})
    same_s, same_e = C.align_by_representation(s, eps, off_default="B", main_default="B")
    assert same_s is s and same_e is eps
    a, e = C.align_by_representation(s, eps, off_default="A", main_default="B")
    assert a.cand_iforest.tolist() == s.cand_iforest_other.tolist()
    assert a.iforest_other.tolist() == s.iforest.tolist()
    assert list(e.method) == ["iforest_other", "iforest"]


def test_ap1_run_record_says_whether_cleaning_was_on():
    src = (ROOT / "run_ap1.py").read_text(encoding="utf-8")
    assert '"cleaning": "off" if args.cleaning_off else "on"' in src


def test_marker_records_the_disabled_steps():
    with tempfile.TemporaryDirectory() as tmp:
        clean.write_cleaning_off_marker(Path(tmp), OFF, "fake")
        m = json.loads((Path(tmp) / "cleaning_off.json").read_text(encoding="utf-8"))
        assert m["disabled"] == list(OFF) and m["run"] == "fake"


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
