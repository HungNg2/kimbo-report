"""AP5.2-AP5.6 comparison tables and the RQ1 global-z ARI (Methodology Plan v2, AP5, AP2.8 strategy A), on
synthetic data only. Run with `python tests/test_ap5.py`."""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kimbo_ba import compare as C                     # noqa: E402
from kimbo_ba.select import episodes, top_n_size       # noqa: E402

D0 = date(2026, 6, 1)                                  # a Monday


def d(i: int) -> date:
    return D0 + timedelta(days=i)


def frame(units=("s1_u1", "s1_u2"), n_days=56, site=None, seed=0) -> pd.DataFrame:
    """A scores-like frame: index (unit_id, local_date), site, eligible, one random score column per method."""
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_tuples([(u, d(i)) for u in units for i in range(n_days)],
                                    names=["unit_id", "local_date"])
    s = pd.DataFrame(index=idx)
    s["site"] = [site or u.split("_")[0] for u, _ in idx]
    s["eligible"] = True
    for m in ("kmeans", "iforest", "lof", "hbos", "iforest_other"):
        s[m] = rng.normal(size=len(s))
    return s


def mark(s: pd.DataFrame, method: str, days) -> pd.DataFrame:
    s = s.copy()
    s[f"cand_{method}"] = s.index.isin(list(days))
    return s


def eps_of(s: pd.DataFrame, method: str) -> pd.DataFrame:
    c = s[s[f"cand_{method}"]].reset_index()[["unit_id", "local_date", method]].rename(columns={method: "score"})
    return episodes(c).assign(method=method)


# ---------------------------------------------------------------- AP5.2 agreement
def test_jaccard_of_two_masks():
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([1, 0, 1, 0], bool)
    assert C.jaccard(a, b) == 1 / 3
    assert np.isnan(C.jaccard(np.zeros(3, bool), np.zeros(3, bool)))


def test_spearman_overall_and_mean_within_unit():
    s = frame()
    s["hbos"] = s["iforest"] * 2 + 1                  # monotone: rho 1 overall and within every unit
    s["lof"] = -s["iforest"]
    r = C.spearman_pair(s, "iforest", "hbos")
    assert abs(r["rho_overall"] - 1) < 1e-12 and abs(r["rho_within_unit_mean"] - 1) < 1e-12
    assert r["units_within"] == 2
    assert abs(C.spearman_pair(s, "iforest", "lof")["rho_overall"] + 1) < 1e-12


def test_spearman_uses_eligible_days_only():
    s = frame()
    s.loc[s.index[:10], "eligible"] = False
    s.loc[s.index[:10], "hbos"] = 1e9                 # would break rho 1 if counted
    s.loc[s.index[10:], "hbos"] = s.loc[s.index[10:], "iforest"]
    assert abs(C.spearman_pair(s, "iforest", "hbos")["rho_overall"] - 1) < 1e-12


def test_episode_jaccard_counts_one_to_one_matches_with_iou_at_least_half():
    a = pd.DataFrame({"unit_id": ["u", "u", "v"], "start": [d(0), d(10), d(3)], "end": [d(3), d(10), d(3)],
                      "score": [1.0, 2.0, 3.0], "peak_date": [d(1), d(10), d(3)]})
    b = pd.DataFrame({"unit_id": ["u", "u", "w"], "start": [d(1), d(20), d(3)], "end": [d(3), d(20), d(3)],
                      "score": [1.0, 2.0, 3.0], "peak_date": [d(1), d(20), d(3)]})
    r = C.episode_jaccard(a, b, 0.5)
    # only u d0-d3 vs u d1-d3 match (IoU 3/4); v and w are different units
    assert r["matched"] == 1 and r["episodes_a"] == 3 and r["episodes_b"] == 3
    assert r["jaccard_episode"] == 1 / (3 + 3 - 1)


def test_episode_jaccard_rejects_overlap_below_half():
    a = pd.DataFrame({"unit_id": ["u"], "start": [d(0)], "end": [d(3)], "score": [1.0], "peak_date": [d(0)]})
    b = pd.DataFrame({"unit_id": ["u"], "start": [d(3)], "end": [d(6)], "score": [1.0], "peak_date": [d(3)]})
    assert C.episode_jaccard(a, b, 0.5)["matched"] == 0      # IoU 1/7


def test_expected_overlap_is_sum_over_units_of_a_u_b_u_over_n_u():
    s = frame(n_days=10)
    s = mark(s, "iforest", [("s1_u1", d(0)), ("s1_u1", d(1)), ("s1_u2", d(0))])
    s = mark(s, "hbos", [("s1_u1", d(5)), ("s1_u2", d(5)), ("s1_u2", d(6))])
    # u1: 2*1/10, u2: 1*2/10
    assert abs(C.expected_overlap(s, "iforest", "hbos") - 0.4) < 1e-12


def test_expected_overlap_counts_eligible_days_only():
    s = frame(n_days=10)
    s.loc[("s1_u1", d(9)), "eligible"] = False
    s = mark(s, "iforest", [("s1_u1", d(0))])
    s = mark(s, "hbos", [("s1_u1", d(1))])
    assert abs(C.expected_overlap(s, "iforest", "hbos") - 1 / 9) < 1e-12


def test_shift_keeps_weekday_and_moves_scores_by_whole_weeks():
    s = frame(units=("s1_u1",), n_days=28)
    s["iforest"] = np.arange(28, dtype=float)
    out = C.shift_scores(s, "iforest", 1)            # one week
    v = pd.Series(out, index=s.index)
    assert v[("s1_u1", d(7))] == 0.0 and v[("s1_u1", d(0))] == 21.0   # circular
    src = {val: i for i, val in enumerate(s["iforest"])}
    assert all((src[x] - i) % 7 == 0 for i, x in enumerate(out))


def test_shift_pads_the_calendar_to_whole_weeks_and_skips_gaps():
    s = frame(units=("s1_u1",), n_days=10)            # 10 days -> padded to 14
    s = s.drop(("s1_u1", d(4)))                         # an invalid day is not in the table
    s["iforest"] = np.arange(len(s), dtype=float)
    out = pd.Series(C.shift_scores(s, "iforest", 1), index=s.index)
    # calendar d0..d13 (d10..d13 padding): d7 receives d0, d1 receives d8 (circular), d3 receives padding d10
    assert out[("s1_u1", d(7))] == s.loc[("s1_u1", d(0)), "iforest"]
    assert out[("s1_u1", d(1))] == s.loc[("s1_u1", d(8)), "iforest"]
    assert np.isnan(out[("s1_u1", d(3))])


def test_shift_never_leaves_a_unit_with_two_or_more_weeks_unshifted():
    s = frame(units=("s1_u1",), n_days=21)            # three weeks: shifts of 1 and 2 weeks only
    s["iforest"] = np.arange(21, dtype=float)
    for k in range(1, 6):
        out = C.shift_scores(s, "iforest", k)
        assert not np.array_equal(out, s["iforest"].to_numpy()), k


def test_circular_shift_reference_reports_the_jaccard_distribution():
    s = frame(n_days=56)
    s["hbos"] = s["iforest"]                           # identical lists: J = 1, the shifted lists far less
    for m in ("iforest", "hbos"):
        s[f"cand_{m}"] = C.select_top_frame(s, m)
    r = C.circular_shift_reference(s, "iforest", "hbos")
    assert r["shifts"] == 7 and r["units_unshifted"] == 0
    assert r["null_jaccard_day_max"] < 1.0 and r["null_jaccard_day_median"] < 0.5


def test_agreement_table_has_one_row_per_method_pair():
    s = frame(n_days=56)
    for m in C.METHODS:
        s[f"cand_{m}"] = C.select_top_frame(s, m)
    eps = pd.concat([eps_of(s, m) for m in C.METHODS], ignore_index=True)
    t = C.agreement_table(s, eps, C.METHODS)
    assert len(t) == 6
    assert {"rho_overall", "rho_within_unit_mean", "jaccard_day", "jaccard_episode", "expected_overlap_days",
            "expected_jaccard_day", "null_jaccard_day_median"} <= set(t.columns)


# ---------------------------------------------------------------- AP5.3 stability
def test_pairwise_jaccard_summary_over_every_pair_of_lists():
    a = np.array([1, 1, 0, 0], bool)
    r = C.pairwise_jaccard_summary([a, a, np.array([1, 0, 1, 0], bool)])
    assert r["lists"] == 3 and r["pairs"] == 3
    assert r["median"] == 1 / 3 and r["max"] == 1.0 and r["stable"] is False
    assert C.pairwise_jaccard_summary([a, a, a])["stable"] is True


def test_stability_reruns_each_seed_and_checks_the_median_against_the_stored_score():
    from kimbo_ba.detectors import iforest
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 3))
    X[:4] += 6
    idx = pd.MultiIndex.from_tuples([("s1_u1", d(i)) for i in range(120)], names=["unit_id", "local_date"])
    fit = np.ones(120, bool)
    el = np.ones(120, bool)
    P = {"detectors": {"iforest": {"n_estimators": 50, "max_samples": 256, "seeds": 4},
                       "lof": {"min_pts": [10, 20]}},
         "clustering": {"seeds": 3, "n_init": 3, "alpha": 0.95, "beta": 5, "split_rule": "pyod"}}
    stored = iforest(X, 50, 256, range(4))
    r = C.stability(X, idx, fit, el, "iforest", P, stored=stored)
    assert r["lists"] == 4 and r["pairs"] == 6 and r["max_abs_diff_to_stored"] < 1e-12
    lofr = C.stability(X, idx, fit, el, "lof", P)
    assert lofr["lists"] == 2 and lofr["over"] == "min_pts"
    km = C.stability(X, idx, fit, el, "kmeans", P, k=2)
    assert km["lists"] == 3 and km["over"] == "seeds"
    assert C.stability(X, idx, fit, el, "hbos", P)["over"] == "deterministic"


# ---------------------------------------------------------------- AP5.4 consensus
def test_consensus_counts_days_flagged_by_at_least_three_of_four_methods():
    s = frame(n_days=20)
    day1, day2, day3 = ("s1_u1", d(1)), ("s1_u1", d(2)), ("s1_u2", d(3))
    s = mark(s, "kmeans", [day1, day2, day3])
    s = mark(s, "iforest", [day1, day2])
    s = mark(s, "lof", [day1, day2])
    s = mark(s, "hbos", [day1])
    r = C.consensus(s, C.METHODS, 3)
    assert r["consensus_days"] == 2 and r["consensus_units"] == 1
    assert r["days_by_methods"] == {1: 1, 2: 0, 3: 1, 4: 1}


def test_consensus_tie_bounds_include_days_tied_at_the_cut():
    s = frame(units=("s1_u1",), n_days=40)
    for m in C.METHODS:
        s[m] = np.arange(40, dtype=float)
        s[f"cand_{m}"] = C.select_top_frame(s, m)
    s.loc[("s1_u1", d(34)), "hbos"] = s.loc[("s1_u1", d(35)), "hbos"]      # two days tied at the cut
    n = top_n_size(40)
    s["cand_hbos"] = C.select_top_frame(s, "hbos")
    lo, hi, tied = C.tie_bounds(s, "hbos")
    assert tied >= 1 and lo.sum() <= n <= hi.sum()
    r = C.consensus(s, C.METHODS, 3)
    assert r["consensus_days_lower"] <= r["consensus_days"] <= r["consensus_days_upper"]
    assert set(r["tied_at_cut"]) == set(C.METHODS)


# ---------------------------------------------------------------- AP5.5 kinds
def test_kinds_single_run_and_site_wide():
    s = frame(units=("s1_u1", "s1_u2", "s2_u3"), n_days=10)
    flagged = [("s1_u1", d(1)), ("s1_u1", d(2)),        # run
               ("s1_u1", d(5)), ("s1_u2", d(5)),        # site-wide (2 of 2 units at s1)
               ("s2_u3", d(8))]                          # single (s2 has one unit: never site-wide)
    s = mark(s, "iforest", flagged)
    k = C.day_kinds(s, "iforest")
    assert k[("s1_u1", d(1))] == "run" and k[("s1_u1", d(2))] == "run"
    assert k[("s1_u1", d(5))] == "site_wide" and k[("s1_u2", d(5))] == "site_wide"
    assert k[("s2_u3", d(8))] == "single"
    t = C.kinds_table(s, eps_of(s, "iforest").assign(method="iforest"), ["iforest"])
    row = t.loc["iforest"]
    assert (row.days_single, row.days_run, row.days_site_wide) == (1, 2, 2)
    assert (row.episodes_single, row.episodes_run, row.episodes_site_wide) == (1, 1, 2)


def test_site_wide_needs_half_of_the_units_eligible_that_day_and_two_flagged_units():
    s = frame(units=("s1_u1", "s1_u2", "s1_u3", "s1_u4", "s1_u5"), n_days=5)
    s.loc[("s1_u5", d(2)), "eligible"] = False          # 2 flagged of 4 eligible units = 50 %
    s = mark(s, "iforest", [("s1_u1", d(2)), ("s1_u2", d(2))])
    assert C.day_kinds(s, "iforest")[("s1_u1", d(2))] == "site_wide"
    s.loc[("s1_u5", d(2)), "eligible"] = True           # 2 of 5 < 50 %
    assert C.day_kinds(s, "iforest")[("s1_u1", d(2))] == "single"
    two = mark(frame(units=("s1_u1", "s1_u2"), n_days=5), "iforest", [("s1_u1", d(2))])
    assert C.day_kinds(two, "iforest")[("s1_u1", d(2))] == "single"      # 1 of 2 is 50 %, but one unit is no site


# ---------------------------------------------------------------- AP5.6 weather and calendar
def test_cliffs_delta():
    assert C.cliffs_delta([3, 4], [1, 2]) == 1.0
    assert C.cliffs_delta([1, 2], [3, 4]) == -1.0
    assert C.cliffs_delta([1, 2], [1, 2]) == 0.0
    assert C.cliffs_delta([2], [1, 2, 3]) == 0.0
    assert np.isnan(C.cliffs_delta([], [1.0]))


def context(sites=("s1",), n_days=70, start=-14, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for st in sites:
        for i in range(start, n_days):
            t = 15 + rng.normal()
            rows.append({"site": st, "local_date": d(i), "T_out_mean": t, "T_out_min": t - 5,
                         "is_weekend": d(i).weekday() >= 5, "is_holiday": d(i) == d(3),
                         "possible_regional_holiday": d(i) == d(10)})
    return pd.DataFrame(rows)


def test_trailing_anomaly_is_today_minus_the_mean_of_the_28_days_before():
    ctx = context(n_days=40, start=0)
    ctx["T_out_mean"] = np.arange(40, dtype=float)
    a = C.trailing_anomaly(ctx, "T_out_mean", 28, 14)
    assert np.isnan(a.iloc[13]) and a.iloc[14] == 14 - np.mean(range(14))
    assert a.iloc[30] == 30 - np.mean(range(2, 30))


def test_site_days_flag_a_calendar_day_with_any_candidate_unit_day():
    s = frame(units=("s1_u1", "s1_u2"), n_days=20)
    s = mark(s, "iforest", [("s1_u1", d(4)), ("s1_u2", d(4)), ("s1_u2", d(9))])
    sd = C.site_days(s, context(), "iforest")
    assert len(sd) == 20 and int(sd.flagged.sum()) == 2
    assert {"T_out_mean", "T_out_min", "dT_out_mean_28", "dT_out_min_28", "month"} <= set(sd.columns)


def test_context_table_labels_site_months_that_track_temperature():
    s = frame(units=("s1_u1",), n_days=28)
    ctx = context(n_days=28, start=-28)
    hot = [d(i) for i in (2, 9, 16, 23)]
    ctx.loc[ctx.local_date.isin(hot), ["T_out_mean", "T_out_min"]] += 20
    s = mark(s, "iforest", [("s1_u1", x) for x in hot])
    t = C.context_table(C.site_days(s, ctx, "iforest"), 0.474)
    june = t.loc[("s1", "2026-06")]
    assert june.delta_T_out_mean == 1.0 and bool(june.tracks_context)
    assert june.flagged == 4 and june.other == 24


def test_calendar_shares_of_flagged_and_other_days():
    s = frame(units=("s1_u1",), n_days=14)
    s = mark(s, "iforest", [("s1_u1", d(5)), ("s1_u1", d(3))])          # Saturday, holiday
    c = C.calendar_shares(C.site_days(s, context(), "iforest"))
    assert c["flagged_weekend"] == 0.5 and c["flagged_holiday"] == 0.5
    assert abs(c["other_weekend"] - 3 / 12) < 1e-12 and abs(c["other_possible_regional_holiday"] - 1 / 12) < 1e-12


def test_monthly_counts_of_flagged_site_days():
    s = frame(units=("s1_u1",), n_days=40)
    s = mark(s, "iforest", [("s1_u1", d(1)), ("s1_u1", d(35))])
    m = C.monthly_counts({"iforest": C.site_days(s, context(), "iforest")})
    assert m.loc["2026-06", "site_days"] == 30 and m.loc["2026-06", "iforest"] == 1
    assert m.loc["2026-07", "iforest"] == 1


def test_rq1_share_after_regime_switch_counts_candidates_0_to_13_days_after_the_first_heating_day():
    s = frame(units=("s1_u1", "s2_u2"), n_days=40)
    first = {"s1": str(d(20)), "s2": str(d(30))}
    s = mark(s, "iforest", [("s1_u1", d(19)), ("s1_u1", d(20)), ("s1_u1", d(33)), ("s1_u1", d(34))])
    s = mark(s, "iforest_other", [("s2_u2", d(30)), ("s2_u2", d(5))])
    eps = pd.concat([eps_of(s, "iforest"), eps_of(s, "iforest_other")], ignore_index=True)
    t = C.rq1_table(s, eps, first_heating_day=first, regime_days=14)
    # lag 0 and 13 count, lag -1 and 14 do not
    assert t.loc["iforest", "share_14d_after_regime_switch"] == 0.5
    assert t.loc["iforest_other", "share_14d_after_regime_switch"] == 0.5
    # base rate: eligible days in the span / all eligible days (s1: d20..d33 = 14 of 40; s2: d30..d39 = 10 of 40)
    assert abs(t.loc["iforest", "base_rate_14d_after_regime_switch"] - 24 / 80) < 1e-12


def test_rq1_share_after_regime_switch_stays_nan_without_first_heating_days():
    s = mark(mark(frame(n_days=20), "iforest", [("s1_u1", d(1))]), "iforest_other", [("s1_u1", d(2))])
    eps = pd.concat([eps_of(s, "iforest"), eps_of(s, "iforest_other")], ignore_index=True)
    assert np.isnan(C.rq1_table(s, eps).loc["iforest", "share_14d_after_regime_switch"])


# ---------------------------------------------------------------- AP5.7 events
def ev(unit, start, end, category="fan"):
    """An AP1 event (UTC times as AP1 writes them)."""
    return {"unit_id": unit, "start_utc": pd.Timestamp(start, tz="UTC"),
            "end_utc": pd.NaT if end is None else pd.Timestamp(end, tz="UTC"), "category": category}


def test_event_days_cover_every_local_day_an_event_touches():
    e = pd.DataFrame([ev("s1_u1", "2026-06-01 21:30", "2026-06-01 22:30"),   # 23:30-00:30 local: two days
                      ev("s1_u2", "2026-06-03 08:00", "2026-06-03 09:00", "filter"),
                      ev(None, "2026-06-03 08:00", "2026-06-03 09:00")])     # not an AHU: no unit
    t = C.event_days(e, "Europe/Berlin", last_date=d(20))
    assert set(map(tuple, t[["unit_id", "local_date", "category"]].to_numpy())) == {
        ("s1_u1", d(0), "fan"), ("s1_u1", d(1), "fan"), ("s1_u2", d(2), "filter")}


def test_event_days_run_an_open_event_to_the_last_date():
    e = pd.DataFrame([ev("s1_u1", "2026-06-05 10:00", None)])
    t = C.event_days(e, "Europe/Berlin", last_date=d(6))
    assert sorted(t.local_date) == [d(4), d(5), d(6)]


def test_events_table_compares_candidate_days_with_the_other_eligible_days_per_category():
    s = frame(units=("s1_u1",), n_days=10)
    s = mark(s, "iforest", [("s1_u1", d(1)), ("s1_u1", d(2))])
    days = pd.DataFrame({"unit_id": "s1_u1", "local_date": [d(1), d(5), d(5), d(6)],
                         "category": ["fan", "fan", "filter", "filter"]})
    t = C.events_table(s, days, ["iforest"])
    any_ = t.loc[("iforest", "any")]
    assert (any_.candidate_days, any_.candidates_with_event, any_.other_days, any_.other_with_event) == (2, 1, 8, 2)
    assert any_.candidate_share == 0.5 and any_.other_share == 0.25
    assert t.loc[("iforest", "filter"), "candidates_with_event"] == 0
    assert t.loc[("iforest", "filter"), "other_with_event"] == 2


def test_events_table_without_events_is_empty_but_well_formed():
    s = mark(frame(units=("s1_u1",), n_days=5), "iforest", [("s1_u1", d(1))])
    t = C.events_table(s, pd.DataFrame(columns=["unit_id", "local_date", "category"]), ["iforest"])
    assert t.loc[("iforest", "any"), "candidates_with_event"] == 0


# ---------------------------------------------------------------- RQ1: global z ARI, A vs B
def test_global_z_scales_each_column_over_all_unit_days():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [10.0, 10.0, 10.0, 10.0]})
    z = C.global_z(df)
    assert abs(np.nanmean(z.a)) < 1e-12 and abs(np.nanstd(z.a) - 1) < 1e-12
    assert (z.b == 0).all() and np.isnan(z.a.iloc[3])


def identity_case(seed=0):
    """Three units with the same day pattern but a different level: per-unit scaling removes the level, global z
    keeps it, so k-means with k = 3 finds the units again only after global z."""
    rng = np.random.default_rng(seed)
    rows, idx = [], []
    for j, u in enumerate(("s1_u1", "s1_u2", "s2_u3")):
        for i in range(60):
            rows.append([10 * j + rng.normal(), 5 * j + rng.normal()])
            idx.append((u, d(i)))
    raw = pd.DataFrame(rows, columns=["f1", "f2"],
                       index=pd.MultiIndex.from_tuples(idx, names=["unit_id", "local_date"]))
    per_unit = raw.groupby(level=0).transform(lambda c: (c - c.median()) / c.std())
    return raw, per_unit


def test_unit_identity_ari_is_high_after_global_z_and_low_after_per_unit_scaling():
    raw, per_unit = identity_case()
    units = raw.index.get_level_values(0).to_numpy()
    g = C.global_z(raw).to_numpy()
    assert C.unit_identity_ari(g, units, n_init=5) > 0.9
    assert C.unit_identity_ari(per_unit.to_numpy(), units, n_init=5) < 0.2


def test_global_z_shape_pools_the_24_hours_and_zeroes_fan_off_temperatures():
    idx = pd.MultiIndex.from_tuples([("u", d(i)) for i in range(4)], names=["unit_id", "local_date"])
    cols = pd.MultiIndex.from_tuples([(c, h) for c in ("T_sup", "FAN") for h in range(24)])
    B = pd.DataFrame(np.arange(4 * 48, dtype=float).reshape(4, 48), index=idx, columns=cols)
    off = pd.DataFrame(False, index=idx, columns=range(24))
    off.iloc[0, 0] = True
    Z = C.global_z_shape(B, off, ["T_sup"], clip=8.0)
    t = B["T_sup"].to_numpy().copy()
    t[0, 0] = np.nan
    expect = (B["T_sup"].iloc[1, 0] - np.nanmean(t)) / np.nanstd(t)
    assert abs(Z[("T_sup", 0)].iloc[1] - expect) < 1e-12        # one centre and scale over the 24 hours
    assert Z[("T_sup", 0)].iloc[0] == 0.0                        # fan off -> 0 after scaling
    assert Z[("FAN", 0)].iloc[0] != 0.0                          # the fan channel is kept


def test_ari_table_reports_both_representations():
    raw, per_unit = identity_case()
    cols = pd.MultiIndex.from_tuples([(c, h) for c in ("T_sup", "FAN") for h in range(24)])
    rng = np.random.default_rng(3)
    lvl = np.repeat([0.0, 10.0, 20.0], 60)[:, None]
    B_raw = pd.DataFrame(lvl + rng.normal(size=(180, 48)), index=raw.index, columns=cols)
    fan_off = pd.DataFrame(False, index=raw.index, columns=range(24))
    B_pca = pd.DataFrame(rng.normal(size=(180, 3)), index=raw.index, columns=["PC1", "PC2", "PC3"])
    ap2 = {"A_raw": raw, "A_final": per_unit, "B_raw": B_raw, "B_pca": B_pca, "fan_off": fan_off,
           "flags": pd.DataFrame({"no_reference": False}, index=raw.index), "meta": {"A_kept": ["f1", "f2"]}}
    P = {"scaling": {"clip": 8.0}, "features": {"B_temperature_channels": ["T_sup"]},
         "pca": {"variance_target": 0.9, "max_components": 10, "random_state": 0}, "clustering": {"n_init": 5}}
    t = C.ari_table(ap2, P)
    assert list(t.index) == ["A", "B"]
    assert (t.ari_global_z > 0.9).all() and (t.ari_per_unit < 0.2).all() and (t.units == 3).all()


def test_rq1_table_compares_isolation_forest_on_a_and_b():
    s = frame(n_days=56)
    s["gap_adjacent"] = False
    s.loc[("s1_u1", d(5)), "gap_adjacent"] = True
    s = mark(s, "iforest", [("s1_u1", d(5)), ("s1_u1", d(6))])            # Sat, Sun
    s = mark(s, "iforest_other", [("s1_u1", d(6)), ("s1_u2", d(1))])
    eps = pd.concat([eps_of(s, "iforest"), eps_of(s, "iforest_other")], ignore_index=True)
    t = C.rq1_table(s, eps)
    assert t.loc["iforest", "weekend_share"] == 1.0 and t.loc["iforest_other", "weekend_share"] == 0.5
    assert t.loc["iforest", "gap_adjacent_share"] == 0.5 and t.loc["iforest_other", "gap_adjacent_share"] == 0.0
    assert t.loc["iforest", "jaccard_day_vs_other"] == 1 / 3
    assert t.loc["iforest", "jaccard_episode_vs_other"] == 0.5            # d5-d6 vs d6: IoU 1/2 matches; 1/(1+2-1)
    assert np.isnan(t.loc["iforest", "floor_share"]) and np.isnan(t.loc["iforest", "share_14d_after_regime_switch"])


def test_rq1_floor_share_uses_the_floor_column_of_each_methods_representation():
    s = frame(n_days=20)
    s["floor_any_A"], s["floor_any_B"] = False, False
    s.loc[("s1_u1", d(1)), "floor_any_B"] = True
    s.loc[("s1_u1", d(2)), "floor_any_A"] = True
    s = mark(s, "iforest", [("s1_u1", d(1)), ("s1_u1", d(2))])            # default B
    s = mark(s, "iforest_other", [("s1_u1", d(2)), ("s1_u2", d(1))])      # other A
    eps = pd.concat([eps_of(s, "iforest"), eps_of(s, "iforest_other")], ignore_index=True)
    t = C.rq1_table(s, eps, representations={"iforest": "B", "iforest_other": "A"})
    assert t.loc["iforest", "floor_share"] == 0.5 and t.loc["iforest_other", "floor_share"] == 0.5
    assert t.loc["iforest", "representation"] == "B"



def test_window_jaccard_compares_the_main_and_the_56_day_lists_per_method():
    s = frame(n_days=30)
    s = mark(mark(s, "iforest", [("s1_u1", d(1)), ("s1_u1", d(2))]), "iforest_other", [("s1_u2", d(3))])
    w = frame(n_days=40)                                   # longer window: more eligible days, other rows
    w = mark(mark(w, "iforest", [("s1_u1", d(2)), ("s1_u1", d(35))]), "iforest_other", [("s1_u2", d(3))])
    t = C.window_jaccard(s, pd.concat([eps_of(s, "iforest"), eps_of(s, "iforest_other")]),
                         w, pd.concat([eps_of(w, "iforest"), eps_of(w, "iforest_other")]))
    assert t.loc["iforest", "jaccard_day"] == 1 / 3 and t.loc["iforest_other", "jaccard_day"] == 1.0
    assert t.loc["iforest", "jaccard_episode"] == 1 / 2      # d1-d2 vs d2 matches (IoU 1/2); d35 does not


# ---------------------------------------------------------------- run_ap5.py on the synthetic pipeline
def _pipeline(tmp: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_ap2
    import run_scores
    from test_pipeline import P, fast
    from test_scripts import write_fake_ap1
    ap1 = write_fake_ap1(tmp)
    run_ap2.main(ap1, tmp / "ap2", tmp / "rep_ap2", P, 28, "fake")
    run_scores.main(tmp / "ap2", tmp / "scores", tmp / "rep_scores", fast(P), "fake", "0" * 40)
    ud = pd.read_parquet(ap1 / "unit_day.parquet")
    dates = sorted({pd.Timestamp(x).date() for x in ud.local_date})
    rng = np.random.default_rng(0)
    ctx = pd.DataFrame({"site": "s1", "local_date": dates, "T_out_mean": 15 + rng.normal(size=len(dates))})
    ctx["T_out_min"] = ctx.T_out_mean - 5
    ctx["is_weekend"] = [x.weekday() >= 5 for x in dates]
    ctx["is_holiday"] = False
    ctx["possible_regional_holiday"] = False
    ctx.to_parquet(ap1 / "context_day.parquet", index=False)
    pd.DataFrame([ev("s1_Ahu01", f"{dates[30]} 10:00", f"{dates[30]} 11:00", "fan"),
                  ev(None, f"{dates[31]} 10:00", f"{dates[31]} 11:00", "pump")]).to_parquet(ap1 / "events.parquet",
                                                                                          index=False)
    return ap1, fast(P)


def test_run_ap5_writes_an_aggregate_report_without_any_unit_day():
    import re
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_ap5
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1, P = _pipeline(tmp)
        out = run_ap5.main(tmp / "scores", tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep_ap5", P, "fake")
        rep = (tmp / "rep_ap5" / "AP5_report.md").read_text(encoding="utf-8")
        for h in ("AP5.2", "AP5.3", "AP5.4", "AP5.5", "AP5.6", "AP5.7", "RQ1", "ARI"):
            assert h in rep, h
        assert not re.search(r"20\d\d-\d\d-\d\d", rep), "the AP5 report must not list unit-days"
        assert "s1_Ahu" not in rep, "no unit id in the AP5 report"
        assert (tmp / "rep_ap5" / "ap5_tables.json").exists() and (tmp / "rep_ap5" / "run_record.json").exists()
        assert set(out["stability"].index) >= {"kmeans", "iforest", "lof", "hbos", "iforest_other"}
        assert (out["stability"].loc[["iforest", "iforest_other"], "max_abs_diff_to_stored"] < 1e-9).all()
        assert list(out["ari"].index) == ["A", "B"]
        assert out["rq1"].floor_share.notna().all(), "floor_share from the AP2 floor_hits output"
        assert out["rq1"].share_14d_after_regime_switch.notna().all(), "C-11 from the heating file's first days"
        assert out["events"].loc[("iforest", "any"), "candidates_with_event"] + \
            out["events"].loc[("iforest", "any"), "other_with_event"] == 1      # the one AHU event day
        assert "operating schedule" not in rep or "D-64" in rep
        assert "after a data outage" in rep and set(out["after_outage"].index) == set(run_ap5.ALL)
        assert (out["after_outage"].candidates_2_7_days_after == 0).all()   # the fake AP1 has no outage


def test_run_ap5_refuses_the_appendix_window_and_another_ap2_output():
    import json
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_ap5
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1, P = _pipeline(tmp)
        w56 = tmp / "scores_w56"
        w56.mkdir()
        for f in (tmp / "scores").iterdir():
            (w56 / f.name).write_bytes(f.read_bytes())
        try:
            run_ap5.main(w56, tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep", P, "fake")
            raise AssertionError("the 56-day scores must be refused as main input")
        except SystemExit as e:
            assert "56" in str(e)
        m = json.loads((tmp / "ap2" / "ap2_meta.json").read_text(encoding="utf-8"))
        m["prereg_sha256"] = "f" * 64
        (tmp / "ap2" / "ap2_meta.json").write_text(json.dumps(m), encoding="utf-8")
        try:
            run_ap5.main(tmp / "scores", tmp / "ap2", ap1 / "context_day.parquet", tmp / "rep", P, "fake")
            raise AssertionError("an AP2 output from another prereg file must be refused")
        except SystemExit as e:
            assert "AP2" in str(e)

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
