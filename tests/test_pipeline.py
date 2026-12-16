"""End-to-end tests of the AP2 assembly and the scoring step on a synthetic AP1 output (two fake AHUs).
They use the real parameters in config/preregistration.yaml (seeds reduced for speed).
Run with `python tests/test_pipeline.py`."""
import copy
from functools import lru_cache
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kimbo_ba import ap2, scores, prereg                  # noqa: E402
from kimbo_ba.select import top_n_size                     # noqa: E402

TZ = "Europe/Berlin"
P = prereg.load()
FIRST, N_DAYS = date(2026, 6, 1), 45


def fake_ap1(seed=0, heating=False):
    """unit_ts / unit_day / unit_catalog as AP1 writes them, for two AHUs at one site: weekdays 06-18 h, weekends
    off, one night-running day per unit, one invalid day of u2."""
    rng = np.random.default_rng(seed)
    a = pd.Timestamp(FIRST).tz_localize(TZ)
    b = (pd.Timestamp(FIRST) + pd.Timedelta(days=N_DAYS)).tz_localize(TZ)
    idx = pd.date_range(a, b, freq="15min", inclusive="left").tz_convert("UTC")
    loc = idx.tz_convert(TZ)
    rows = []
    for u, odd_day in (("s1_Ahu01", 30), ("s1_Ahu02", 35)):
        run = (loc.hour >= 6) & (loc.hour < 18) & (loc.dayofweek < 5)
        run = run | (np.asarray(loc.date) == FIRST + timedelta(days=odd_day))
        fan = np.where(run, 80.0, 0.0)
        sup = np.where(run, 18.0, 25.0) + rng.normal(0, 0.3, len(idx))
        ext = sup + 2.0 + rng.normal(0, 0.3, len(idx))
        for role, v in (("FAN", fan), ("T_sup", sup), ("T_ext", ext)):
            rows.append(pd.DataFrame({"ts_utc": idx, "value": v, "interpolated": False, "unit_id": u, "role": role}))
    unit_ts = pd.concat(rows, ignore_index=True)
    days = [FIRST + timedelta(days=i) for i in range(N_DAYS)]
    ud = pd.DataFrame([(u, d) for u in ("s1_Ahu01", "s1_Ahu02") for d in days], columns=["unit_id", "local_date"])
    ud["valid"] = ~((ud.unit_id == "s1_Ahu02") & (ud.local_date == FIRST + timedelta(days=20)))
    ud["partial"], ud["gap_adjacent"] = False, False
    cat = pd.DataFrame({"unit_id": ["s1_Ahu01", "s1_Ahu02"], "cls": "ahu", "status": "ok", "site": "s1",
                        "fan_kind": "command"})
    if heating:
        unit_ts, ud, cat = add_heating(unit_ts, ud, cat, rng, loc, idx, days)
    return unit_ts, ud, cat


HEAT_ODD_DAY = 33                                       # the circuit runs 15 K hotter all day


def add_heating(unit_ts, ud, cat, rng, loc, idx, days):
    """A heating circuit s1_HK1 (flow F about 45 degC with a day cycle, return R 8 K lower) and the heat meter of
    the same circuit s1_HK1_WMZ1 (same plant and module; AP1 sets `meter`). One hot day of the circuit."""
    hour = loc.hour.to_numpy() + loc.minute.to_numpy() / 60.0
    rows = []
    for u, noise in (("s1_HK1", 0.3), ("s1_HK1_WMZ1", 0.4)):
        f = 45.0 + 5.0 * np.sin(2 * np.pi * (hour - 6) / 24) + rng.normal(0, noise, len(idx))
        f = f + 15.0 * (np.asarray(loc.date) == FIRST + timedelta(days=HEAT_ODD_DAY))
        r = f - 8.0 + rng.normal(0, noise, len(idx))
        for role, v in (("F", f), ("R", r)):
            rows.append(pd.DataFrame({"ts_utc": idx, "value": v, "interpolated": False, "unit_id": u, "role": role}))
    hd = pd.DataFrame([(u, d) for u in ("s1_HK1", "s1_HK1_WMZ1") for d in days], columns=["unit_id", "local_date"])
    hd["valid"], hd["partial"], hd["gap_adjacent"] = True, False, False
    hc = pd.DataFrame({"unit_id": ["s1_HK1", "s1_HK1_WMZ1"], "cls": "heating_loop", "status": "ok", "site": "s1",
                       "fan_kind": "", "plant_code": "HK1", "module": "Heizkreis", "side": "single",
                       "meter": ["", "Wärmemengenzähler 1"]})
    return (pd.concat([unit_ts, *rows], ignore_index=True), pd.concat([ud, hd], ignore_index=True),
            pd.concat([cat, hc], ignore_index=True))


@lru_cache(maxsize=None)
def out():
    return ap2.build(*fake_ap1(), TZ, P)


def test_ap2_rows_are_the_valid_unit_days():
    assert len(out()["A_final"]) == 2 * N_DAYS - 1 == len(out()["B_final"]) == len(out()["flags"])
    assert out()["A_final"].index.equals(out()["B_pca"].index)


def test_ap2_warmup_is_the_first_14_valid_days_of_each_unit():
    f = out()["flags"]
    assert int(f.warmup.sum()) == 28 and not f.loc[("s1_Ahu01", FIRST + timedelta(days=14)), "warmup"]


def test_ap2_values_are_clipped_and_defined():
    for k in ("A_final", "B_final"):
        v = out()[k].to_numpy()
        assert not np.isnan(v).any() and np.abs(v).max() <= P["scaling"]["clip"]


def test_ap2_q4_picks_shape_for_non_flat_supply_air():
    assert out()["meta"]["default_representation"] == "B" and out()["meta"]["flat_share"] < 0.5


def test_ap2_report_tables_have_floor_and_clip_shares():
    rA, rB = out()["report_A"], out()["report_B"]
    assert {"floor_share", "clip_share", "p99_abs_uncapped"} <= set(rA.columns)
    assert list(rB.index) == ["T_sup", "T_ext", "FAN"]


def test_ap2_night_running_day_stands_out_in_A():
    z = out()["A_final"].loc[("s1_Ahu01", FIRST + timedelta(days=30))]
    assert abs(z.get("ON_night", 0)) > 3 or abs(z.get("ON_hours", 0)) > 3


def fast(p):
    q = copy.deepcopy(p)
    q["clustering"]["seeds"], q["clustering"]["n_init"] = 2, 5
    q["detectors"]["iforest"]["seeds"] = 2
    return q


def test_scores_select_n_stat_candidates_per_method():
    s, meta = scores.run(out(), fast(P))
    n = int(out()["flags"].eligible.sum())
    for m in scores.METHODS:
        assert int(s[f"cand_{m}"].sum()) == top_n_size(n), m
        assert not (s[f"cand_{m}"] & ~s.eligible).any()
    assert "iforest_other" in s.columns and meta["representation"] == "B"
    assert meta["hbos_vs_pyod_spearman"] > 0.8


def test_scores_flag_the_night_running_day():
    s, _ = scores.run(out(), fast(P))
    day = ("s1_Ahu01", FIRST + timedelta(days=30))
    assert s.loc[day, "cand_iforest"], "the one night-running weekday must be an IF candidate"


def test_ap2_pca_is_fitted_without_no_reference_rows():
    from sklearn.decomposition import PCA
    o = out()
    ref = ~o["flags"].no_reference.to_numpy()
    assert (~ref).sum() == 2, "one no_reference day per unit"
    k = o["meta"]["pca_components"]
    Z = PCA(svd_solver="full").fit(o["B_final"].to_numpy()[ref]).transform(o["B_final"].to_numpy())[:, :k]
    assert np.allclose(np.abs(Z), np.abs(o["B_pca"].to_numpy())), "PCA must be fitted on rows with a reference"
    assert o["meta"]["pca_fit_rows"] == int(ref.sum())


def test_ap2_meta_counts_warmup_feature_days_after_the_first_window():
    t = out()["meta"]["warmup_feature_after_first_window"]
    assert set(t) == {"units", "unit_days_after_first_window", "warmup_feature_days_after_first_window",
                      "units_over_half"}
    assert t["units"] == 2 and t["unit_days_after_first_window"] == 2 * (N_DAYS - 28), "u2's invalid day 20 is in the first window"


def synthetic_ap2_out(n_units=3, n_days=220, n_noref=40, seed=0):
    """A scoring input without features: per unit, rows N(0,1) in 2 dimensions; three planted outliers; n_noref
    rows without reference (all 0, like a no_reference day after filling). Both representations get the same
    matrix shape."""
    rng = np.random.default_rng(seed)
    units = np.repeat([f"s1_Ahu{i:02d}" for i in range(n_units)], n_days)
    dates = np.tile([FIRST + timedelta(days=i) for i in range(n_days)], n_units)
    idx = pd.MultiIndex.from_arrays([units, dates], names=["unit_id", "local_date"])
    X = rng.normal(size=(len(idx), 2))
    out_rows = [50, 300, 500]
    X[out_rows] = [[7, 7], [-7, 7], [7, -7]]
    noref = np.zeros(len(idx), bool)
    noref[rng.choice(np.setdiff1d(np.arange(len(idx)), out_rows), n_noref, replace=False)] = True
    X[noref] = 0.0
    flags = pd.DataFrame({"site": "s1", "no_reference": noref, "warmup": noref, "warmup_feature": False,
                          "gap_adjacent": False, "eligible": ~noref}, index=idx)   # AP2 carries gap_adjacent (D-71)
    df = pd.DataFrame(X, index=idx, columns=["PC1", "PC2"])
    return {"A_final": df.rename(columns={"PC1": "ON_hours", "PC2": "ON_last"}), "B_pca": df, "flags": flags,
            "meta": {"default_representation": "B", "window_days": 28}}, out_rows, noref


def test_scores_leave_no_reference_rows_out_of_every_fit_and_score():
    R, out_rows, noref = synthetic_ap2_out()
    s, meta = scores.run(R, fast(P))
    assert meta["n_no_reference_excluded"] == int(noref.sum()) == 40
    for m in scores.METHODS + ["iforest_other", "lof_per_row"]:
        assert s.loc[noref, m].isna().all() and s.loc[~noref, m].notna().all(), m
    X = R["B_pca"].to_numpy()
    r = np.linalg.norm(X, axis=1)
    cand = s.cand_lof.to_numpy()
    assert (r[cand] < 1).sum() == 0 and cand[out_rows].all(), "LOF top-N: planted outliers, no central rows"


def test_scores_primary_lof_is_on_unique_rows_with_per_row_lof_as_sensitivity():
    R, _, noref = synthetic_ap2_out(n_noref=0)
    X = R["B_pca"].to_numpy().copy()
    X[100:140] = X[100]                              # 40 identical rows among the eligible days
    R["B_pca"] = pd.DataFrame(X, index=R["B_pca"].index, columns=R["B_pca"].columns)
    s, meta = scores.run(R, fast(P))
    assert meta["lof"]["duplicate_rows"] == 39 and meta["lof"]["primary"] == "unique_rows"
    assert np.allclose(s.lof.iloc[100:140], s.lof.iloc[100]) and "lof_per_row" in s.columns
    assert "lof_unique_rows" not in s.columns


def test_scores_window_56_scores_isolation_forest_only():
    R, _, _ = synthetic_ap2_out(n_noref=0)
    R["meta"]["window_days"] = 56
    s, meta = scores.run(R, fast(P))
    assert meta["sensitivity_run"] and meta["methods"] == ["iforest", "iforest_other"]
    assert {"cand_iforest", "cand_iforest_other"} <= set(s.columns)
    assert not {"kmeans", "lof", "hbos", "cand_kmeans", "cand_lof", "cand_hbos"} & set(s.columns)


def test_ap2_meta_must_carry_the_locked_prereg_hash():
    prereg.check_ap2_prereg({"prereg_sha256": "ab" * 32}, "ab" * 32)
    for meta in ({"prereg_sha256": "cd" * 32}, {}):
        try:
            prereg.check_ap2_prereg(meta, "ab" * 32)
        except SystemExit as e:
            assert "run_ap2.py" in str(e) and "lock" in str(e)
        else:
            raise AssertionError("a differing or missing hash must stop run_scores.py")


def test_prereg_records_the_review_decisions_of_11_12():
    assert P["clustering"]["split_rule"] == "pyod"
    assert "share_14d_after_regime_switch" in P["rq1"]["measures"]
    S = P["scaling"]
    assert S["on_only_features"]["below_min"] == "warmup_feature" and "fan_off_temperature_hours" in S["shape_B"]
    c = P["review"]["controls"]
    assert c == {"from": "lower_half_mean_rank", "n": 5, "stratify": "unit"}
    assert len(P["deviations_from_P3"]) >= 4 and len(P["p4_lines_to_add"]) >= 4
    assert P["detectors"]["lof"]["primary"] == "unique_rows"
    assert P["rules"]["primary_class"]["class"] == "ahu" and P["rules"]["primary_class"]["fixed_by"] == "content"
    assert any("primary class" in x.lower() and "numeric Q3" in x for x in P["p4_lines_to_add"])
    d = P["data"]
    assert d["dataset"].startswith("Student Datasets v2.0") and d["sites"] == ["10018", "10022", "10026", "10028"]
    assert d["local_dates"] == ["2026-05-21", "2026-10-30"]
    assert any("v2.0" in x for x in P["p4_lines_to_add"]) and any("v2.0" in x for x in P["deviations_from_P3"])


def test_lock_check_lists_every_problem():
    p = prereg.lock_problems({"status": "draft", "parameters_locked_at": None}, " M config/preregistration.yaml",
                             tracked=False)
    assert len(p) == 4
    assert prereg.lock_problems({"status": "locked", "parameters_locked_at": "2026-12-15"}, "", tracked=True) == []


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
