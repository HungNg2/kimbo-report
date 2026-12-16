"""D-71 / C-14 (15.12.2026, Tithi's mail of 15.12, author's decision): a unit-day that AP1 flags gap_adjacent (D-16:
a gap of >= 6 h in a required channel of the unit touches the day or a neighbour day) is never eligible, so it is
never a candidate, never a control and never a calibration example. It stays in A, B, every trailing window and
every fit, and it is scored; N_stat follows the smaller eligible set. Both classes (the heating file inherits
`selection`). Synthetic data only. Run with `python tests/test_gap_adjacent.py`."""
import sys
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from kimbo_ba import ap2, compare, package, prereg, scores   # noqa: E402
from kimbo_ba.select import top_n_size                   # noqa: E402
from test_pipeline import FIRST, P, TZ, fake_ap1, fast   # noqa: E402

UNIT, ODD = "s1_Ahu01", 30                    # fake_ap1: s1_Ahu01 runs all night on day 30 (a clear outlier)
GAP_DAYS = [FIRST + timedelta(days=k) for k in (29, 30, 31)]
GAP = [(UNIT, d) for d in GAP_DAYS]
HEAT_UNIT = "s1_HK1"


def with_gap(ud: pd.DataFrame, unit: str = UNIT) -> pd.DataFrame:
    ud = ud.copy()
    ud.loc[(ud.unit_id == unit) & ud.local_date.isin(GAP_DAYS), "gap_adjacent"] = True
    return ud


@lru_cache(maxsize=None)
def ahu(gap: bool):
    ts, ud, cat = fake_ap1()
    R = ap2.build(ts, with_gap(ud) if gap else ud, cat, TZ, P)
    s, meta = scores.run(R, fast(P))
    return R, s, meta


# ---------------------------------------------------------------- the registered rule
def test_the_scoring_file_registers_gap_adjacent_as_not_eligible():
    assert P["selection"]["not_eligible_if"] == ["gap_adjacent"]
    assert "D-71" in P["clarifications"]["C-14"] and "gap_adjacent" in P["clarifications"]["C-14"]


def test_the_heating_class_inherits_the_rule():
    H = prereg.load(prereg.PATH_HEATING)
    assert "selection" in H["inherits"] and "selection" not in H
    assert prereg.load_class("heating_loop")["selection"]["not_eligible_if"] == ["gap_adjacent"]


# ---------------------------------------------------------------- AP2: eligibility only
def test_gap_adjacent_days_are_scored_but_never_eligible():
    R, R0 = ahu(True)[0], ahu(False)[0]
    f, f0 = R["flags"], R0["flags"]
    assert set(GAP) <= set(f.index)                                    # still unit-days of the matrices
    assert not f.loc[GAP, "eligible"].any() and f0.loc[GAP, "eligible"].all()
    rest = ~f.index.isin(GAP)
    assert (f.eligible[rest] == f0.eligible[rest]).all()               # nothing else changes
    for c in ("warmup", "warmup_feature", "no_reference", "n_ref_days"):
        pd.testing.assert_series_equal(f[c], f0[c])


def test_gap_adjacent_days_stay_in_the_windows_and_the_fits():
    R, R0 = ahu(True)[0], ahu(False)[0]
    for k in ("A_final", "B_final", "B_pca", "B_ref"):
        pd.testing.assert_frame_equal(R[k], R0[k], obj=k)              # same values, same PCA fit rows
    assert R["meta"]["pca_fit_rows"] == R0["meta"]["pca_fit_rows"]


def test_ap2_counts_the_removed_days_overall_and_per_site():
    R, R0 = ahu(True)[0], ahu(False)[0]
    n = R["meta"]["not_eligible_if"]
    assert n["rule"] == ["gap_adjacent"] and n["flagged"] == {"gap_adjacent": 3}
    assert n["removed"] == {"gap_adjacent": 3}
    assert n["eligible_without_rule"] == R0["meta"]["flags"]["eligible"] == R["meta"]["flags"]["eligible"] + 3
    ps = R["per_site"]
    assert int(ps.loc["s1", "gap_adjacent"]) == 3 and int(ps.loc["s1", "removed_gap_adjacent"]) == 3
    assert int(ps.loc["s1", "eligible"]) == R["meta"]["flags"]["eligible"]


def test_a_gap_adjacent_warmup_day_is_not_counted_as_removed():
    ts, ud, cat = fake_ap1()
    ud = ud.copy()
    ud.loc[(ud.unit_id == UNIT) & (ud.local_date == FIRST + timedelta(days=3)), "gap_adjacent"] = True
    R = ap2.build(ts, ud, cat, TZ, P)
    assert R["meta"]["not_eligible_if"] == {"rule": ["gap_adjacent"], "flagged": {"gap_adjacent": 1},
                                           "removed": {"gap_adjacent": 0},
                                           "eligible_without_rule": R["meta"]["flags"]["eligible"]}


def test_the_rule_needs_the_ap1_flag():
    ts, ud, cat = fake_ap1()
    try:
        ap2.build(ts, ud.drop(columns="gap_adjacent"), cat, TZ, P)
        raise AssertionError("an AP1 table without gap_adjacent was accepted")
    except ValueError as e:
        assert "gap_adjacent" in str(e)


def test_without_a_registered_rule_nothing_changes():
    ts, ud, cat = fake_ap1()
    Q = {**P, "selection": {k: v for k, v in P["selection"].items() if k != "not_eligible_if"}}
    R = ap2.build(ts, with_gap(ud), cat, TZ, Q)
    assert R["flags"].loc[GAP, "eligible"].all() and R["meta"]["not_eligible_if"]["rule"] == []


def test_an_rq1_reference_branch_keeps_the_same_eligible_set():
    ts, ud, cat = fake_ap1()
    R = ap2.build(ts, with_gap(ud), cat, TZ, P, reference="whole_window_per_unit")
    pd.testing.assert_series_equal(R["flags"].eligible, ahu(True)[0]["flags"].eligible)


def test_heating_loop_days_next_to_an_outage_are_not_eligible():
    Q = prereg.load_class("heating_loop")
    ts, ud, cat = fake_ap1(heating=True)
    R = ap2.build(ts, with_gap(ud, HEAT_UNIT), cat, TZ, Q, cls="heating_loop")
    R0 = ap2.build(ts, ud, cat, TZ, Q, cls="heating_loop")
    g = [(HEAT_UNIT, d) for d in GAP_DAYS]
    assert not R["flags"].loc[g, "eligible"].any() and R0["flags"].loc[g, "eligible"].all()
    assert R["meta"]["not_eligible_if"]["removed"] == {"gap_adjacent": 3}
    pd.testing.assert_frame_equal(R["B_pca"], R0["B_pca"])


# ---------------------------------------------------------------- scores: candidates and N_stat
def test_no_candidate_falls_on_a_gap_adjacent_day_and_n_stat_follows():
    _, s, meta = ahu(True)
    _, s0, meta0 = ahu(False)
    assert s0.loc[(UNIT, GAP_DAYS[1]), "cand_iforest"], "the night-running day should be a candidate without the rule"
    assert meta["n_eligible"] == meta0["n_eligible"] - 3
    for m in meta["methods"]:
        assert not s.loc[GAP, f"cand_{m}"].any(), m
        assert int(s[f"cand_{m}"].sum()) == top_n_size(meta["n_eligible"]), m
        assert s.loc[GAP, m].notna().all(), m                            # still scored


def test_the_gap_adjacent_days_keep_their_scores():
    _, s, _ = ahu(True)
    _, s0, _ = ahu(False)
    for m in ("iforest", "iforest_other", "hbos"):                     # same fit rows, same seeds
        np.testing.assert_allclose(s[m].to_numpy(), s0[m].to_numpy(), rtol=0, atol=1e-12, err_msg=m)


def test_scores_meta_counts_removed_days_above_each_cut():
    _, s, meta = ahu(True)
    n = meta["not_eligible_if"]["gap_adjacent"]
    assert n["removed"] == 3
    for m in meta["methods"]:
        cut = s.loc[s[f"cand_{m}"], m].min()
        assert n["at_or_above_cut"][m] == int((s.loc[GAP, m] >= cut).sum()), m
    assert n["at_or_above_cut"]["iforest"] >= 1                        # the night-running day


def test_scoring_stops_when_the_ap2_eligible_set_ignores_the_rule():
    ts, ud, cat = fake_ap1()
    Q = {**P, "selection": {k: v for k, v in P["selection"].items() if k != "not_eligible_if"}}
    R = ap2.build(ts, with_gap(ud), cat, TZ, Q)                        # AP2 built without the rule
    try:
        scores.run(R, fast(P))
        raise AssertionError("scores were built on an eligible set that ignores selection.not_eligible_if")
    except ValueError as e:
        assert "not_eligible_if" in str(e)


# ---------------------------------------------------------------- AP5: candidates shortly after an outage
def _ud_with_runs():
    """AP1 unit_day of two units over 30 days. u1: gap_adjacent on days 10-12 (a gap touching day 11, so day 12 is
    the day after it); u2: gap_adjacent on days 0-1 (data not exported yet at the window start: not an outage)."""
    days = [FIRST + timedelta(days=k) for k in range(30)]
    ud = pd.DataFrame([(u, x) for u in ("u1", "u2") for x in days], columns=["unit_id", "local_date"])
    ud["gap_adjacent"] = False
    k = ud.local_date.map(lambda x: (x - FIRST).days)
    ud.loc[(ud.unit_id == "u1") & k.between(10, 12), "gap_adjacent"] = True
    ud.loc[(ud.unit_id == "u2") & k.between(0, 1), "gap_adjacent"] = True
    return ud


def test_days_after_outage_count_from_the_last_day_the_gap_touches():
    lag = compare.days_after_outage(_ud_with_runs())
    day = lambda u, k: lag.loc[(u, FIRST + timedelta(days=k))]          # noqa: E731
    assert day("u1", 12) == 1 and day("u1", 13) == 2 and day("u1", 18) == 7 and day("u1", 19) == 8
    assert np.isnan(day("u1", 9)) and np.isnan(day("u1", 5))            # before any outage of the unit
    assert day("u1", 11) == 0 and day("u1", 10) == 0                    # inside the flagged run
    assert lag.xs("u2", level=0).isna().all(), "a run at the window start is the export start, not an outage"


def test_after_outage_table_counts_candidates_2_to_7_days_after_against_the_base_rate():
    ud = _ud_with_runs()
    idx = pd.MultiIndex.from_frame(ud[["unit_id", "local_date"]])
    s = pd.DataFrame({"eligible": ~ud.gap_adjacent.to_numpy() & (ud.local_date >= FIRST + timedelta(days=5)).to_numpy(),
                      "cand_iforest": False}, index=idx)
    for k in (13, 18, 19):                                              # 2, 7 and 8 days after the outage
        s.loc[("u1", FIRST + timedelta(days=k)), "cand_iforest"] = True
    s.loc[("u2", FIRST + timedelta(days=6)), "cand_iforest"] = True      # u2 day 6: no outage
    t = compare.after_outage_table(s, ud, ["iforest"])
    r = t.loc["iforest"]
    assert r.candidates == 4 and r.candidates_2_7_days_after == 2 and r.share == 0.5
    n_el = int(s.eligible.sum())
    assert r.eligible_2_7_days_after == 6 and abs(r.base_rate - 6 / n_el) < 1e-12
    assert [r[f"day_{k}"] for k in range(2, 8)] == [1, 0, 0, 0, 0, 1]


# ---------------------------------------------------------------- package pools
def test_controls_and_calibration_pools_hold_no_gap_adjacent_day():
    _, s, _ = ahu(True)
    t = s.reset_index()
    for rule in ("lower_half_mean_rank", "not_in_any_top_n", "top_mean_rank"):
        pool = package.control_pool(t, scores.METHODS, rule, 0.5)
        assert not set(zip(pool.unit_id, pool.local_date)) & set(GAP), rule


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
