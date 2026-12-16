"""RQ1 reference branches (AP2.8 item 2, prereg rq1.reference_branches, C-12, D-69) on synthetic data only:
day-type centre and whole-window per-unit scaling, the AP2 build with a branch reference, Isolation-Forest-only
scoring, the RQ1 branch table of run_ap5.py, and the refusals (never main lists, never the package).
Run with `python tests/test_reference_branches.py`."""
import sys
import tempfile
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kimbo_ba import ap2, compare as C, scores                     # noqa: E402
from kimbo_ba.scaling import trailing_scale, REFERENCES, REFERENCE_SUFFIX   # noqa: E402
from kimbo_ba.select import episodes, top_n_size                    # noqa: E402
from test_pipeline import P, TZ, FIRST, N_DAYS, fake_ap1, fast      # noqa: E402

D0 = date(2026, 6, 1)                                               # a Monday


def _days(n):
    return [D0 + timedelta(days=i) for i in range(n)]


def _weekend(dates):
    return np.array([d.weekday() >= 5 for d in dates])


# ---------------------------------------------------------------- the reference itself
def test_registered_references_and_their_output_suffixes():
    assert REFERENCES == ("d29", "daytype_centre", "whole_window_per_unit")
    assert set(P["rq1"]["reference_branches"]) == set(REFERENCES[1:])
    assert REFERENCE_SUFFIX == {"d29": "", "daytype_centre": "_daytype", "whole_window_per_unit": "_wholewin"}


def test_daytype_centre_uses_the_same_type_median_and_keeps_the_pooled_scale():
    dates = _days(42)
    wk = _weekend(dates)
    x = np.where(wk, 2.0, 10.0) + np.linspace(0, 0.5, len(dates))  # weekends low, weekdays high
    base = trailing_scale(dates, x, 0.1, 28, 14)
    r = trailing_scale(dates, x, 0.1, 28, 14, reference="daytype_centre", day_type=wk, min_same_type=4)
    np.testing.assert_array_equal(r["n_days"], base["n_days"])
    np.testing.assert_array_equal(r["n_values"], base["n_values"])
    np.testing.assert_allclose(r["scale"], base["scale"])            # pooled D-29 scale
    np.testing.assert_array_equal(r["floor_hit"], base["floor_hit"])
    i = 40                                                           # a weekend day with 8 weekend days before it
    assert wk[i]
    lo = [j for j in range(len(dates)) if (dates[i] - dates[j]).days in range(1, 29)]
    same = [x[j] for j in lo if wk[j]]
    assert len(same) >= 4 and r["own_type_centre"][i]
    assert r["med"][i] == np.median(same) != base["med"][i]
    j = next(k for k in range(len(dates)) if wk[k])                  # first Saturday: < 4 weekend days before
    assert not r["own_type_centre"][j] and r["med"][j] == base["med"][j]   # fallback: pooled centre
    assert not base["own_type_centre"].any()


def test_daytype_centre_counts_only_same_type_days_that_have_a_value():
    dates = _days(42)
    wk = _weekend(dates)
    x = np.where(wk, np.nan, 10.0)                                   # no value on any weekend day (fan off)
    r = trailing_scale(dates, x, 0.1, 28, 14, reference="daytype_centre", day_type=wk, min_same_type=4)
    base = trailing_scale(dates, x, 0.1, 28, 14)
    assert not r["own_type_centre"][wk].any()
    np.testing.assert_allclose(r["med"], base["med"])


def test_whole_window_reference_is_one_centre_and_scale_from_every_valid_day_of_the_unit():
    dates = _days(30)
    X = np.column_stack([np.arange(30, dtype=float), np.arange(30, dtype=float) + 1])
    X[3, 1] = np.nan
    base = trailing_scale(dates, X, 0.1, 28, 14)
    r = trailing_scale(dates, X, 0.1, 28, 14, reference="whole_window_per_unit")
    v = X[~np.isnan(X)]
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    np.testing.assert_allclose(r["med"], q50)                       # the first day too (it has no earlier day)
    np.testing.assert_allclose(r["scale"], max((q75 - q25) / 1.349, 0.1))
    np.testing.assert_array_equal(r["n_days"], base["n_days"])        # flags stay trailing (D-29)
    np.testing.assert_array_equal(r["n_values"], base["n_values"])
    big = trailing_scale(dates, X, 100.0, 28, 14, reference="whole_window_per_unit")
    assert big["floor_hit"].all() and (big["scale"] == 100.0).all()   # same floors as D-29


def test_unknown_reference_or_daytype_without_day_types_is_refused():
    dates = _days(5)
    for kw in ({"reference": "global_z"}, {"reference": "daytype_centre"}):
        try:
            trailing_scale(dates, np.ones(5), 0.1, 28, 14, **kw)
            raise AssertionError(f"{kw} must be refused")
        except ValueError:
            pass


# ---------------------------------------------------------------- day types from AP1 context_day
def test_day_type_is_weekend_or_nationwide_holiday_and_regional_holidays_are_working_days():
    days = _days(9)
    idx = pd.MultiIndex.from_tuples([("s1_u1", d) for d in days] + [("s2_u1", days[0])],
                                    names=["unit_id", "local_date"])
    site_of = pd.Series({"s1_u1": "s1", "s2_u1": "s2"})
    ctx = pd.DataFrame({"site": "s1", "local_date": days, "is_weekend": _weekend(days),
                        "is_holiday": [d == days[3] for d in days],                  # a Thursday holiday
                        "possible_regional_holiday": [d == days[2] for d in days]})  # Wednesday, regional only
    t = ap2.day_types(idx, site_of, ctx)
    assert list(t.loc["s1_u1"]) == [False, False, False, True, False, True, True, False, False]
    assert t.loc[("s2_u1", days[0])] == False                         # no context row: weekday from the date  # noqa: E712


# ---------------------------------------------------------------- AP2 build with a branch reference
def _ctx(ud: pd.DataFrame) -> pd.DataFrame:
    dates = sorted({pd.Timestamp(x).date() for x in ud.local_date})
    return pd.DataFrame({"site": "s1", "local_date": dates, "is_weekend": _weekend(dates), "is_holiday": False,
                         "possible_regional_holiday": False})


@lru_cache(maxsize=None)
def built(reference: str):
    ts, ud, cat = fake_ap1()
    return ap2.build(ts, ud, cat, TZ, P, reference=reference, context_day=_ctx(ud))


def test_branch_ap2_keeps_the_d29_flags_rows_and_fit_rows():
    main = built("d29")
    for ref in REFERENCES[1:]:
        b = built(ref)
        assert b["meta"]["reference"] == ref and main["meta"]["reference"] == "d29"
        pd.testing.assert_frame_equal(b["flags"], main["flags"])
        assert b["B_pca"].index.equals(main["B_pca"].index)
        assert b["meta"]["pca_fit_rows"] == main["meta"]["pca_fit_rows"]
        assert not np.allclose(b["A_scaled"].fillna(0).to_numpy(), main["A_scaled"].fillna(0).to_numpy()), ref


def test_daytype_branch_scales_a_late_weekend_day_from_the_weekend_centre():
    main, b = built("d29"), built("daytype_centre")
    day = next(FIRST + timedelta(days=i) for i in range(N_DAYS - 1, 0, -1)
               if (FIRST + timedelta(days=i)).weekday() == 6)               # the last Sunday (fan off all day)
    key = ("s1_Ahu01", day)
    assert main["A_scaled"].loc[key, "ON_hours"] < -1                         # pooled centre: weekday hours
    assert b["A_scaled"].loc[key, "ON_hours"] == 0                            # weekend centre: 0 h
    st = b["meta"]["reference_stats"]
    assert 0 < st["A"]["own_type_centre"] < st["A"]["with_reference"]


def test_branch_build_refusals():
    ts, ud, cat = fake_ap1()
    for kw, word in (({"reference": "daytype_centre"}, "context_day"),
                     ({"reference": "nope", "context_day": _ctx(ud)}, "reference"),
                     ({"reference": "whole_window_per_unit", "window_days": 56}, "56")):
        try:
            ap2.build(ts, ud, cat, TZ, P, **kw)
            raise AssertionError(f"{kw} must be refused")
        except ValueError as e:
            assert word in str(e), (kw, e)
    ts, ud, cat = fake_ap1(heating=True)
    try:
        ap2.build(ts, ud, cat, TZ, P, cls="heating_loop", reference="whole_window_per_unit")
        raise AssertionError("the branches are registered for the AHU class only")
    except ValueError as e:
        assert "AHU" in str(e)


def test_branch_output_is_scored_with_isolation_forest_only_and_main_sized_lists():
    s, meta = scores.run(built("whole_window_per_unit"), fast(P))
    assert meta["sensitivity_run"] and meta["methods"] == ["iforest", "iforest_other"]
    assert meta["reference"] == "whole_window_per_unit"
    n = int(built("d29")["flags"].eligible.sum())
    assert int(s.cand_iforest.sum()) == int(s.cand_iforest_other.sum()) == top_n_size(n)
    _, m0 = scores.run(built("d29"), fast(P))
    assert m0["reference"] == "d29" and not m0["sensitivity_run"]


# ---------------------------------------------------------------- RQ1 branch table
def _frame(n_days=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_tuples([(u, D0 + timedelta(days=i)) for u in ("s1_u1", "s1_u2") for i in range(n_days)],
                                    names=["unit_id", "local_date"])
    s = pd.DataFrame({"site": "s1", "eligible": True}, index=idx)
    for m in ("iforest", "iforest_other"):
        s[m] = rng.normal(size=len(s))
    s["gap_adjacent"] = False
    s["floor_any_A"], s["floor_any_B"] = False, False
    return s


def _mark(s, method, days):
    s = s.copy()
    s[f"cand_{method}"] = s.index.isin(list(days))
    return s


def _eps(s):
    out = []
    for m in ("iforest", "iforest_other"):
        c = s[s[f"cand_{m}"]].reset_index()[["unit_id", "local_date", m]].rename(columns={m: "score"})
        out.append(episodes(c).assign(method=m))
    return pd.concat(out, ignore_index=True)


def test_reference_branch_table_compares_each_branch_with_the_main_list():
    d = lambda i: D0 + timedelta(days=i)                                         # noqa: E731
    main = _mark(_mark(_frame(), "iforest", [("s1_u1", d(1)), ("s1_u1", d(2))]), "iforest_other", [("s1_u2", d(3))])
    dt = _mark(_mark(_frame(), "iforest", [("s1_u1", d(2)), ("s1_u1", d(5))]), "iforest_other", [("s1_u2", d(3))])
    dt.loc[("s1_u1", d(5)), "floor_any_A"] = True
    dt.loc[("s1_u1", d(5)), "floor_any_B"] = True
    t = C.reference_branch_table(main, _eps(main), {"daytype_centre": (dt, _eps(dt))},
                                 representations={"iforest": "B", "iforest_other": "A"})
    assert list(t.index) == [("d29", "iforest"), ("d29", "iforest_other"),
                             ("daytype_centre", "iforest"), ("daytype_centre", "iforest_other")]
    assert t.loc[("d29", "iforest"), "jaccard_day_vs_main"] == 1.0
    assert t.loc[("daytype_centre", "iforest"), "jaccard_day_vs_main"] == 1 / 3
    assert t.loc[("daytype_centre", "iforest_other"), "jaccard_day_vs_main"] == 1.0
    assert t.loc[("daytype_centre", "iforest"), "weekend_share"] == 0.5          # d(5) is a Saturday
    assert t.loc[("daytype_centre", "iforest"), "floor_share"] == 0.5            # floor_any_B of the branch
    for c in ("candidates", "jaccard_episode_vs_main", "gap_adjacent_share", "share_14d_after_regime_switch"):
        assert c in t.columns, c


# ---------------------------------------------------------------- scripts: run_ap2 -> run_scores -> run_ap5
def _pipeline(tmp: Path, with_ctx=True):
    import run_ap2
    import run_scores
    from test_scripts import write_fake_ap1
    ap1 = write_fake_ap1(tmp)
    ud = pd.read_parquet(ap1 / "unit_day.parquet")
    if with_ctx:
        ctx = _ctx(ud)
        rng = np.random.default_rng(0)
        ctx["T_out_mean"] = 15 + rng.normal(size=len(ctx))
        ctx["T_out_min"] = ctx.T_out_mean - 5
        ctx.to_parquet(ap1 / "context_day.parquet", index=False)
    run_ap2.main(ap1, tmp / "ap2", tmp / "rep_ap2", P, 28, "fake")
    run_scores.main(tmp / "ap2", tmp / "scores", tmp / "rep_scores", fast(P), "fake", "0" * 40)
    return ap1


def test_run_ap2_branch_needs_context_day_and_labels_its_report():
    import run_ap2
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = _pipeline(tmp, with_ctx=False)
        try:
            run_ap2.main(ap1, tmp / "ap2_daytype", tmp / "rep", P, 28, "fake", reference="daytype_centre")
            raise AssertionError("the day-type branch must stop without AP1 context_day.parquet")
        except SystemExit as e:
            assert "context_day" in str(e)
        R = run_ap2.main(ap1, tmp / "ap2_wholewin", tmp / "rep_w", P, 28, "fake", reference="whole_window_per_unit")
        assert R["meta"]["reference"] == "whole_window_per_unit"
        rep = (tmp / "rep_w" / "AP2_report.md").read_text(encoding="utf-8")
        assert "whole_window_per_unit" in rep and "RQ1" in rep


def test_run_ap5_reports_the_branches_and_refuses_branch_scores_as_main_input():
    import re
    import run_ap2
    import run_ap5
    import run_scores
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = _pipeline(tmp)
        for ref, suf in (("daytype_centre", "_daytype"), ("whole_window_per_unit", "_wholewin")):
            run_ap2.main(ap1, tmp / f"ap2{suf}", tmp / f"rep_ap2{suf}", P, 28, "fake", reference=ref)
            s, _, meta = run_scores.main(tmp / f"ap2{suf}", tmp / f"scores{suf}", tmp / f"rep_scores{suf}", fast(P),
                                         "fake", "0" * 40)
            assert meta["sensitivity_run"] and meta["reference"] == ref
            rs = (tmp / f"rep_scores{suf}" / "SCORES_report.md").read_text(encoding="utf-8")
            assert "appendix only" in rs and ref in rs
        branches = {"daytype_centre": (tmp / "scores_daytype", tmp / "ap2_daytype"),
                    "whole_window_per_unit": (tmp / "scores_wholewin", tmp / "ap2_wholewin")}
        out = run_ap5.main(tmp / "scores", tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep_ap5", fast(P),
                           "fake", branch_dirs=branches)
        t = out["reference_branches"]
        assert set(t.index.get_level_values(0)) == {"d29", "daytype_centre", "whole_window_per_unit"}
        assert t.floor_share.notna().all()
        rep = (tmp / "rep_ap5" / "AP5_report.md").read_text(encoding="utf-8")
        assert "Reference branches" in rep
        assert not re.search(r"20\d\d-\d\d-\d\d", rep) and "s1_Ahu" not in rep
        try:
            run_ap5.main(tmp / "scores_daytype", tmp / "ap2_daytype", ap1 / "context_day.parquet", tmp / "rep_x",
                         fast(P), "fake")
            raise AssertionError("branch scores must never be the main AP5 input")
        except SystemExit as e:
            assert "branch" in str(e)
        none = run_ap5.main(tmp / "scores", tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep_n", fast(P), "fake")
        assert none["reference_branches"] is None
        assert "run_ap2.py --reference" in (tmp / "rep_n" / "AP5_report.md").read_text(encoding="utf-8")


def test_run_ap5_refuses_a_branch_with_another_eligible_set():
    import json
    import run_ap2
    import run_ap5
    import run_scores
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = _pipeline(tmp)
        run_ap2.main(ap1, tmp / "ap2_wholewin", tmp / "r", P, 28, "fake", reference="whole_window_per_unit")
        run_scores.main(tmp / "ap2_wholewin", tmp / "scores_wholewin", tmp / "rs", fast(P), "fake", "0" * 40)
        s = pd.read_parquet(tmp / "scores_wholewin" / "scores.parquet")
        s.loc[s.eligible.idxmax(), "eligible"] = False                # one eligible day less
        s.to_parquet(tmp / "scores_wholewin" / "scores.parquet", index=False)
        try:
            run_ap5.main(tmp / "scores", tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep", fast(P), "fake",
                         branch_dirs={"whole_window_per_unit": (tmp / "scores_wholewin", tmp / "ap2_wholewin")})
            raise AssertionError("a branch with another eligible set must be refused")
        except SystemExit as e:
            assert "eligible" in str(e)


def test_run_package_refuses_branch_folders():
    import run_package
    for name in ("scores_daytype", "scores_wholewin"):
        try:
            run_package.load_inputs(Path("/nonexistent") / name, Path("/nonexistent") / "ap2")
            raise AssertionError(f"{name} must be refused")
        except SystemExit as e:
            assert "package" in str(e)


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
