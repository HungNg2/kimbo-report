"""Heating stage tests (decision D-44): heating loops as a second scored class with its own lock. Synthetic data only.
Run with `python tests/test_heating.py`."""
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(HERE)]
from kimbo_ba import ap2, prereg, scores                                    # noqa: E402
from kimbo_ba.features import loop_day_features, LOOP_FEATURES_A            # noqa: E402
from kimbo_ba.units import one_unit_per_circuit                             # noqa: E402
from kimbo_ba.select import top_n_size                                      # noqa: E402
from test_pipeline import fake_ap1, fast, P as P_AHU, TZ, FIRST, N_DAYS, HEAT_ODD_DAY   # noqa: E402

PH = prereg.load_class("heating_loop")


# ---------------------------------------------------------------- parameters of the class
def test_heating_parameters_merge_the_heating_file_into_the_ahu_file():
    assert PH["features"]["A"] == LOOP_FEATURES_A and PH["features"]["B_channels"] == ["F", "R"]
    assert PH["rules"]["default_representation"]["main_channel"] == "F"
    assert PH["scaling"]["floors"]["D_low"] == 0.05 and "SUP_mean_on" not in PH["scaling"]["floors"]
    for k in ("pca", "clustering", "detectors", "selection"):
        assert PH[k] == P_AHU[k], f"{k} is inherited from the AHU file"
    assert PH["scaling"]["window"] == P_AHU["scaling"]["window"] and PH["scaling"]["clip"] == P_AHU["scaling"]["clip"]
    assert PH["class"] == "heating_loop" and PH["status"] == prereg.load(prereg.PATH_HEATING)["status"]
    assert prereg.load_class("ahu") == P_AHU


def test_heating_file_holds_only_heating_keys():
    assert prereg.heating_key_problems(prereg.load(prereg.PATH_HEATING)) == []
    assert prereg.heating_key_problems({"clustering": {"k_range": [2, 3]}}) != [], "shared keys come from the AHU file"


def test_ahu_file_points_to_the_heating_file():
    h = P_AHU["unit_classes"]["heating_loop"]
    assert h["scored"] and h["prereg_file"] == "config/preregistration_heating.yaml"
    assert P_AHU["rq1"]["classes"] == ["ahu"]
    assert P_AHU["review"]["usefulness"]["decide_on"] == "ahu"
    H = PH["heating"]
    assert any(x.startswith("| D-44 |") for x in H["p4_lines_to_add"]) and len(H["deviations_from_P3"]) >= 8


# ---------------------------------------------------------------- two-stage lock (temporary git repository)
def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)


def _repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / "config").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    return repo


def _write(repo, name, status, extra=""):
    locked = '"2026-12-15"' if status == "locked" else "null"
    (repo / "config" / name).write_text(f"status: {status}\nparameters_locked_at: {locked}\n{extra}", encoding="utf-8")


def _commit(repo, msg):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", msg)


def lock_state(ahu_status, heat_status, ahu_changed_after_lock=False):
    tmp = Path(tempfile.mkdtemp())
    try:
        repo = _repo(tmp)
        _write(repo, "preregistration.yaml", "draft", "clip: 8\n")
        _write(repo, "preregistration_heating.yaml", "draft")
        _commit(repo, "drafts")
        _write(repo, "preregistration.yaml", ahu_status, "clip: 8\n")
        _commit(repo, "ahu lock")
        if ahu_changed_after_lock:
            _write(repo, "preregistration.yaml", ahu_status, "clip: 9\n")
            _commit(repo, "edit after the lock")
        _write(repo, "preregistration_heating.yaml", heat_status)
        _commit(repo, "heating")
        return {c: prereg.class_lock_problems(c, root=repo) for c in ("ahu", "heating_loop")}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_ahu_locked_heating_draft_ahu_scores_heating_refused():
    p = lock_state("locked", "draft")
    assert p["ahu"] == [] and any("heating" in x for x in p["heating_loop"])


def test_ahu_file_changed_after_its_lock_refuses_both_classes():
    p = lock_state("locked", "locked", ahu_changed_after_lock=True)
    assert any("changed since its lock commit" in x for x in p["ahu"])
    assert any("changed since its lock commit" in x for x in p["heating_loop"])


def test_heating_locked_and_ahu_unchanged_heating_scores():
    p = lock_state("locked", "locked")
    assert p == {"ahu": [], "heating_loop": []}


def test_heating_file_changed_after_its_lock_refuses_heating_only():
    tmp = Path(tempfile.mkdtemp())
    try:
        repo = _repo(tmp)
        _write(repo, "preregistration.yaml", "locked", "clip: 8\n")
        _write(repo, "preregistration_heating.yaml", "locked", "floor: 0.5\n")
        _commit(repo, "both locked")
        _write(repo, "preregistration_heating.yaml", "locked", "floor: 0.2\n")
        _commit(repo, "heating edited after its lock")
        assert prereg.class_lock_problems("ahu", root=repo) == []
        h = prereg.class_lock_problems("heating_loop", root=repo)
        assert h and all(x.startswith("heating file") and "changed since its lock commit" in x for x in h), h
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_lock_commits_are_recorded_besides_the_latest_commit():
    """A change-and-revert after the lock leaves the file as locked, so scoring runs; the lock commit (first commit
    with status locked) is recorded separately from the latest commit that touched the file."""
    tmp = Path(tempfile.mkdtemp())
    try:
        repo = _repo(tmp)
        _write(repo, "preregistration.yaml", "locked", "clip: 8\n")
        _write(repo, "preregistration_review.yaml", "locked", "item: peak_day\n")
        _commit(repo, "locks")
        lock = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        _write(repo, "preregistration.yaml", "locked", "clip: 9\n")
        _commit(repo, "change")
        _write(repo, "preregistration.yaml", "locked", "clip: 8\n")
        _commit(repo, "revert")
        c = prereg.assert_scores_locked("ahu", root=repo)
        assert c["lock_commits"] == {"ahu": lock, "review": lock}
        assert c["ahu"] != lock and c["review"] == lock
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_ap2_hash_check_per_class():
    a, h = "aa" * 32, "bb" * 32
    meta = {"class": "heating_loop", "prereg_sha256": a, "prereg_heating_sha256": h}
    prereg.check_ap2_class(meta, "heating_loop", a, h)
    for bad in ({**meta, "prereg_heating_sha256": "cc" * 32}, {**meta, "prereg_sha256": "cc" * 32},
                {**meta, "class": "ahu"}):
        try:
            prereg.check_ap2_class(bad, "heating_loop", a, h)
        except SystemExit as e:
            assert "run_ap2.py" in str(e)
        else:
            raise AssertionError(f"must refuse {bad}")
    prereg.check_ap2_class({"class": "ahu", "prereg_sha256": a, "prereg_heating_sha256": "dd" * 32}, "ahu", a, h)


# ---------------------------------------------------------------- review file lock (user decision "C: khoá hai file")
def review_state(review, scoring="locked", review_changed_after_lock=False, heat="locked"):
    """Temporary repository with a minimal synthetic review file (the real one belongs to the review stage).
    review: 'missing', 'draft' or 'locked'. Returns {class: scores_lock_problems}."""
    tmp = Path(tempfile.mkdtemp())
    try:
        repo = _repo(tmp)
        _write(repo, "preregistration.yaml", scoring, "clip: 8\n")
        _write(repo, "preregistration_heating.yaml", heat)
        if review != "missing":
            _write(repo, "preregistration_review.yaml", review, "item: peak_day\nscale: [a, b, c, d]\n")
        _commit(repo, "files")
        if review_changed_after_lock:
            _write(repo, "preregistration_review.yaml", review, "item: episode\nscale: [a, b, c, d]\n")
            _commit(repo, "review edited after its lock")
        return {c: prereg.scores_lock_problems(c, root=repo) for c in ("ahu", "heating_loop")}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_scoring_refuses_while_the_review_file_is_a_draft():
    p = review_state("draft")
    for c in ("ahu", "heating_loop"):
        assert p[c] and all(x.startswith("review file") for x in p[c]), p[c]


def test_scoring_refuses_without_a_review_file():
    p = review_state("missing")
    assert any("review file" in x and "does not exist yet" in x for x in p["ahu"])


def test_scoring_runs_when_the_scoring_and_review_files_are_locked():
    assert review_state("locked") == {"ahu": [], "heating_loop": []}


def test_scoring_refuses_when_the_review_file_changed_after_its_lock():
    p = review_state("locked", review_changed_after_lock=True)
    assert any("review file" in x and "changed since its lock commit" in x for x in p["ahu"])


def test_scoring_refuses_when_only_the_review_file_is_locked():
    p = review_state("locked", scoring="draft")
    assert any(x.startswith("AHU file") for x in p["ahu"]) and not any(x.startswith("review") for x in p["ahu"])


def test_assert_scores_locked_stops_with_a_message_naming_the_review_file():
    try:
        prereg.assert_scores_locked("ahu", root=Path(tempfile.gettempdir()) / "no_such_repo_kimbo")
    except SystemExit as e:
        assert "preregistration_review.yaml" in str(e)
    else:
        raise AssertionError("must stop")


def test_review_keys_moved_out_of_the_scoring_files():
    r = P_AHU["review"]
    assert r["presentation"] == "config/preregistration_review.yaml"
    for k in ("item", "scale", "confidence", "repeats", "raters", "per_method_episodes", "rounds", "page_layout"):
        assert k not in r, k
    assert r["controls"] == {"from": "lower_half_mean_rank", "n": 5, "stratify": "unit"}, "contract shape"
    assert {"shared_episode", "denominator", "controls"} <= set(r)
    assert P_AHU["selection"]["episode"]["match_iou_min"] == 0.5
    h = PH["heating"]["review"]
    assert h["presentation"] == "config/preregistration_review.yaml"
    assert not {"per_method_episodes", "repeats"} & set(h)
    assert h["controls"] == {"from": "lower_half_mean_rank", "n": 3, "stratify": "unit"}
    assert any("sampling rule over scores" in x for x in P_AHU["p4_lines_to_add"])
    dev = " ".join(P_AHU["deviations_from_P3"])
    assert "preregistration_review.yaml" in dev and "16.12" in dev


# ---------------------------------------------------------------- descriptors A and shape B of a water loop
def loop_day(day="2026-08-03", step_back=False):
    a = pd.Timestamp(day).tz_localize(TZ)
    b = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TZ)
    idx = pd.date_range(a, b, freq="15min", inclusive="left").tz_convert("UTC")
    h = idx.tz_convert(TZ).hour.to_numpy()
    f = 40.0 + h
    r = np.where(h < 12, f - 0.5, f - 5.0)
    return pd.DataFrame({"F": f, "R": r}, index=idx)


def test_loop_descriptors_follow_the_pinned_definitions():
    A = loop_day_features(loop_day(), TZ)
    d = A.loc[date(2026, 8, 3)]
    assert list(A.columns) == LOOP_FEATURES_A
    assert d.F_mean == 51.5 and d.F_ramp == 1.0 and d.D_low == 0.5
    assert d.F_daynight == np.mean(np.arange(46, 62)) - np.mean([62, 63, 40, 41, 42, 43, 44, 45])
    assert abs(d.F_std - np.std(np.arange(40.0, 64.0))) < 1e-12, "ddof 0 over the 15-min bins"
    assert d.D_p95 == 5.0 and d.R_ramp == 3.5, "R: 50.5 at 11 h, 47 at 12 h (D jumps from 0.5 to 5 K)"


def test_loop_day_with_a_missing_hour_counts_d_low_over_hours_with_data():
    w = loop_day()
    w.loc[w.index.tz_convert(TZ).hour == 3, ["F", "R"]] = np.nan
    d = loop_day_features(w, TZ).loc[date(2026, 8, 3)]
    assert d.D_low == 11 / 23 and d.F_ramp == 1.0, "hour 3 is interpolated for the ramp, not counted for D_low"


def test_loop_descriptors_on_the_autumn_dst_day():
    A = loop_day_features(loop_day("2026-10-25"), TZ)
    assert not A.loc[date(2026, 10, 25)].isna().any()


# ---------------------------------------------------------------- B_ref (reference of the D-29 band)
def test_b_ref_holds_the_median_and_scale_each_day_was_scaled_with():
    from kimbo_ba.scaling import trailing_scale
    for cls in ("ahu", "heating_loop"):
        P = PH if cls == "heating_loop" else P_AHU
        o = heat_out() if cls == "heating_loop" else ap2.build(*fake_ap1(), TZ, P_AHU)
        ref, raw, fin = o["B_ref"], o["B_raw"], o["B_final"]
        chans = P["features"]["B_channels"]
        assert list(ref.columns) == [f"{c}_{k}" for c in chans for k in ("med", "scale")]
        assert ref.index.equals(raw.index)
        u = raw.index.get_level_values(0)[0]
        g = raw.loc[[u]]
        c = chans[0]
        X = g[c].to_numpy(dtype=float).copy()
        if c in P["features"]["B_temperature_channels"]:
            X[o["fan_off"].loc[g.index].to_numpy(dtype=bool)] = np.nan
        r = trailing_scale(g.index.get_level_values(1), X, P["scaling"]["floors"][c],
                           P["scaling"]["window"]["days"], P["scaling"]["window"]["min_valid_days"])
        assert np.allclose(ref.loc[g.index, f"{c}_med"], r["med"], equal_nan=True)
        assert np.allclose(ref.loc[g.index, f"{c}_scale"], r["scale"], equal_nan=True)
        ok = ~o["flags"].no_reference.to_numpy()
        z = ((raw[c].to_numpy() - ref[f"{c}_med"].to_numpy()[:, None]) / ref[f"{c}_scale"].to_numpy()[:, None])
        clip = P["scaling"]["clip"]
        if c not in P["features"]["B_temperature_channels"]:
            assert np.allclose(np.clip(z[ok], -clip, clip), fin[c].to_numpy()[ok])
        assert np.abs(raw[c].to_numpy()).max() > clip, "B_raw stays uncapped (degC, not scaled)"


# ---------------------------------------------------------------- one unit per circuit
def test_one_unit_per_circuit():
    c = pd.DataFrame([
        ("1_HG1", "1", "HG1", "Heizkreis", "single", "", "ok"),
        ("1_HG1_WMZ1", "1", "HG1", "Heizkreis", "single", "Wärmemengenzähler 1", "ok"),     # meter of a circuit
        ("1_HG2", "1", "HG2", "Heizkreis", "single", "", "flagged"),                           # flagged circuit ...
        ("1_HG2_WMZ1", "1", "HG2", "Heizkreis", "single", "Wärmemengenzähler 1", "ok"),     # ... keeps its ok meter
        ("1_HG3_WMZ2", "1", "HG3", "Kessel", "single", "Wärmemengenzähler 2", "ok"),        # meter-only group in a
        ("1_HG3_WMZ1", "1", "HG3", "Kessel", "single", "Wärmemengenzähler 1", "ok"),        # plant with a circuit
        ("1_HG3", "1", "HG3", "Heizkreis", "single", "", "ok"),
        ("2_MtrH01_WMZ1", "2", "MtrH01", "Zähler", "single", "Wärmemengenzähler 1", "ok"),  # meter-only plant
        ("2_MtrH01_WMZ2", "2", "MtrH01", "Zähler", "single", "Wärmemengenzähler 2", "ok"),
        ("2_T1_pri", "2", "T1", "Übergabe", "pri", "", "ok"),                                 # pri/sec: 2 circuits
        ("2_T1_sec", "2", "T1", "Übergabe", "sec", "", "ok")],
        columns=["unit_id", "site", "plant_code", "module", "side", "meter", "status"]).assign(cls="heating_loop")
    kept, info = one_unit_per_circuit(c)
    assert sorted(kept.unit_id) == ["1_HG1", "1_HG2_WMZ1", "1_HG3", "1_HG3_WMZ1", "2_MtrH01_WMZ1", "2_MtrH01_WMZ2",
                                    "2_T1_pri", "2_T1_sec"]
    assert info["dropped_per_site"].to_dict() == {"1": 2}
    assert info["meter_only_plants"].set_index("site").units.to_dict() == {"2": 2}
    assert info["status_not_ok"] == 1


# ---------------------------------------------------------------- AP2 and scores for the heating class
@lru_cache(maxsize=None)
def heat_out():
    return ap2.build(*fake_ap1(heating=True), TZ, PH, cls="heating_loop")


def test_heating_ap2_scores_one_unit_per_circuit_on_its_own_matrices():
    o = heat_out()
    assert set(o["flags"].index.get_level_values(0)) == {"s1_HK1"}, "the circuit's heat meter is dropped"
    assert len(o["A_final"]) == N_DAYS and list(o["A_raw"].columns) == LOOP_FEATURES_A
    assert o["B_final"].shape[1] == 48 and not o["flags"].warmup_feature.any()
    f = o["flags"]
    assert (f.eligible == (~f.warmup & ~f.no_reference)).all()
    assert o["meta"]["class"] == "heating_loop" and o["meta"]["circuit_rule"]["dropped"] == 1
    assert o["meta"]["pca_fit_rows"] == N_DAYS - 1


def test_heating_hot_day_stands_out_and_is_an_if_candidate():
    o = heat_out()
    day = ("s1_HK1", FIRST + timedelta(days=HEAT_ODD_DAY))
    assert o["A_final"].loc[day, "F_mean"] > 3
    s, meta = scores.run(o, fast(PH))
    n = int(o["flags"].eligible.sum())
    for m in scores.METHODS:
        assert int(s[f"cand_{m}"].sum()) == top_n_size(n), "N_stat over the heating class only"
    assert s.loc[day, "cand_iforest"]


def test_share_within_14_days_of_the_first_heating_day():
    idx = pd.MultiIndex.from_tuples([("10018_HG1", date(2026, 10, 1)), ("10018_HG1", date(2026, 10, 2)),
                                     ("10018_HG1", date(2026, 10, 15)), ("10018_HG1", date(2026, 10, 16)),
                                     ("x_HG1", date(2026, 10, 3))], names=["unit_id", "local_date"])
    s = pd.DataFrame({"site": ["10018"] * 4 + ["x"], "cand_iforest": [True, True, True, True, False]}, index=idx)
    r = scores.share_within_days(s, "iforest", {"10018": "2026-10-02"}, 14)
    assert r == 0.5, "02.10 and 15.10 are within 0..13 days; 01.10 is before, 16.10 is day 14"


def test_base_rate_of_the_14_day_share_over_eligible_days():
    idx = pd.MultiIndex.from_tuples([("10028_H1", date(2026, 10, d)) for d in (9, 12, 14, 20, 27, 28)]
                                    + [("10018_H1", date(2026, 10, d)) for d in (1, 2, 30)],
                                    names=["unit_id", "local_date"])
    s = pd.DataFrame({"site": ["10028"] * 6 + ["10018"] * 3,
                      "eligible": [True, True, True, True, True, False, True, True, True]}, index=idx)
    b = scores.base_rate_within_days(s, {"10028": "2026-10-14", "10018": "2026-10-02"}, 14)
    per = b["per_site"]
    assert per.loc["10028"].tolist() == [5, 3, 0.6], "14.10, 20.10, 27.10 inside; 09.10, 12.10 before; 28.10 not eligible"
    assert per.loc["10018"].tolist() == [3, 1, 1 / 3] and b["overall"] == 4 / 8


# ---------------------------------------------------------------- season-start reporting (H-10..H-12)
def season_frame(n_days=50):
    """Site X (first heating day 2026-10-10), unit u1, n_days from 2026-09-20, all eligible; the score is highest on
    10.10-23.10 (days 0..13), so the main list of 'iforest' sits in the season start; 'iforest_other' is the reverse."""
    days = [date(2026, 9, 20) + timedelta(days=i) for i in range(n_days)]
    idx = pd.MultiIndex.from_tuples([("u1", d) for d in days], names=["unit_id", "local_date"])
    lag = np.array([(d - date(2026, 10, 10)).days for d in days])
    sc = np.where((lag >= 0) & (lag <= 13), 10.0 + lag / 100, np.arange(n_days) / 1000)
    s = pd.DataFrame({"site": "X", "eligible": True, "iforest": sc, "iforest_other": -sc}, index=idx)
    for m in ("iforest", "iforest_other"):
        s[f"cand_{m}"] = scores.select_top(s[m].to_numpy(), ["u1"] * n_days, days, s.eligible.to_numpy())
    return s, {"X": "2026-10-10"}, lag


def test_base_rate_span_is_days_0_to_13_as_registered():
    assert PH["heating"]["measures"]["share_within_14d_of_first_heating_day"]["days"] == 14
    assert PH["heating"]["measures"]["base_rate_within_14d"]["span_days"] == [0, 13]
    s, first, lag = season_frame()
    b = scores.base_rate_within_days(s, first, 14)
    assert b["overall"] == ((lag >= 0) & (lag <= 13)).sum() / 50 == 14 / 50, "days 0..13 inside, -1 and 14 outside"


def test_clipped_candidate_share_uses_the_matrix_of_the_method_representation():
    s, _, _ = season_frame()
    A = pd.DataFrame(0.0, index=s.index, columns=["F_mean", "R_mean"])
    B = pd.DataFrame(0.0, index=s.index, columns=["F_00", "R_00"])
    ci = s.index[s.cand_iforest]                       # 5 candidates (N_stat of 50 days)
    B.loc[ci[0], "F_00"], B.loc[ci[1], "R_00"] = 8.0, -8.0   # two of them at the clip in B
    A.loc[ci[2], "F_mean"] = 8.0                        # one at the clip in A only
    assert scores.method_representation("iforest", "B") == "B"
    assert scores.method_representation("iforest_other", "B") == "A"
    assert scores.clipped_candidate_share(s, "iforest", B, 8) == 2 / 5
    assert scores.clipped_candidate_share(s, "iforest", A, 8) == 1 / 5
    assert scores.clipped_candidate_share(s.assign(cand_iforest=False), "iforest", B, 8) != \
        scores.clipped_candidate_share(s.assign(cand_iforest=False), "iforest", B, 8), "NaN without candidates"
    B.loc[ci[3], "F_00"] = 7.99
    assert scores.clipped_candidate_share(s, "iforest", B, 8) == 2 / 5, "below the clip does not count"
    assert scores.clipped_share(s, s.eligible, B, 8) == 2 / 50, "the same share over all eligible days"


def test_season_start_sensitivity_recomputes_n_and_leaves_out_days_0_to_13():
    s, first, lag = season_frame(200)                   # N_stat(200) = 10; N_stat(200 - 14) = 9
    before = s.copy()
    T, masks = scores.season_start_sensitivity(s, ["iforest", "iforest_other"], first, 14)
    inside = (lag >= 0) & (lag <= 13)
    r = T.loc["iforest"]
    assert r.n_main == 10 and r.eligible_without_span == 186 and r.n_without_season_start == 9
    assert r.main_in_days_0_13 == 10 and not (masks["season_sens_iforest"].to_numpy() & inside).any()
    assert r.jaccard_main == 0.0, "the main list is all season start; the sensitivity list shares no day"
    assert np.isclose(r.jaccard_main_outside_span, 0.0), "nothing of the main list is left outside the span"
    o = T.loc["iforest_other"]                          # its main list is outside the span
    assert o.main_in_days_0_13 == 0 and np.isclose(o.jaccard_main, 9 / 10)
    assert np.isclose(o.jaccard_main_outside_span, 9 / 10), "N 10 -> 9: the sensitivity list is the top 9 of the 10"
    pd.testing.assert_frame_equal(s, before)            # the main lists and scores are not changed
    assert not any(c.startswith("cand_") for c in masks.columns), "never a cand_* column"


def sc_cols(d: Path) -> list:
    return list(pd.read_parquet(d / "scores.parquet").columns)


# ---------------------------------------------------------------- scripts with --class heating_loop
def test_scripts_run_the_heating_class_and_check_both_hashes():
    import run_ap2
    import run_scores
    from test_scripts import write_fake_ap1_heating
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = write_fake_ap1_heating(tmp)
        pa, ph = tmp / "preregistration.yaml", tmp / "preregistration_heating.yaml"
        shutil.copyfile(prereg.PATH, pa)
        shutil.copyfile(prereg.PATH_HEATING, ph)
        run_ap2.main(ap1, tmp / "ap2_h", tmp / "rep_ap2_h", PH, 28, "fake", cls="heating_loop", prereg_path=pa,
                     heating_path=ph)
        meta = json.loads((tmp / "ap2_h" / "ap2_meta.json").read_text(encoding="utf-8"))
        assert meta["class"] == "heating_loop" and meta["prereg_heating_sha256"] == prereg.file_sha256(ph)
        rep = (tmp / "rep_ap2_h" / "AP2_report.md").read_text(encoding="utf-8")
        assert "heating_loop" in rep and "circuit" in rep.lower()
        # wording (advisor 11.12 findings 3-4): units with unit-days; inherited parameters; no AHU-only lines
        assert "on top of `config/preregistration.yaml` (shared keys inherited, AHU file unchanged)" in rep
        assert "merged into" not in rep and "Heating loops with unit-days in the matrices: 1 " in rep
        assert "fan/temperature data" not in rep and "warmup_feature days after" not in rep
        no_review = tmp / "no_review.yaml"        # explicit: independent of whether the repo has a review file
        s, eps, m = run_scores.main(tmp / "ap2_h", tmp / "sc_h", tmp / "rep_sc_h", fast(PH), "fake", "0" * 40,
                                    cls="heating_loop", prereg_path=pa, heating_path=ph, review_path=no_review)
        rep2 = (tmp / "rep_sc_h" / "SCORES_report.md").read_text(encoding="utf-8")
        assert "heating_loop" in rep2 and "first heating day" in rep2 and "meter-only" in rep2.lower()
        assert "eligible" in rep2.lower() and "base_rate_eligible_days" in rep2
        assert "clipped_candidate_share" in rep2 and "Descriptive sensitivity, appendix only" in rep2
        assert "jaccard_main_outside_span" in rep2 and "clipped_share_eligible_days" in rep2
        app = pd.read_parquet(tmp / "sc_h" / "appendix_season_start.parquet")
        assert {f"season_sens_{mth}" for mth in scores.METHODS} <= set(app.columns)
        sm0 = json.loads((tmp / "sc_h" / "scores_meta.json").read_text(encoding="utf-8"))
        assert set(sm0["season_start"]["per_method"]) == set(scores.METHODS + ["iforest_other"])
        assert set(sm0["season_start"]["sensitivity_appendix"]) == set(scores.METHODS), "not iforest_other"
        assert not any(c.startswith("season") for c in sc_cols(tmp / "sc_h")), "never in scores.parquet"
        sm = json.loads((tmp / "sc_h" / "scores_meta.json").read_text(encoding="utf-8"))
        assert sm["review_sha256"] is None and sm["prereg_sha256"] == prereg.file_sha256(ph)
        assert sm["class"] == "heating_loop" and sm["prereg_file"] == "config/preregistration_heating.yaml"
        assert sm["ahu_prereg_sha256"] == prereg.file_sha256(pa) and "prereg_commit" in sm
        sc = pd.read_parquet(tmp / "sc_h" / "scores.parquet")
        assert list(sc.columns[:5]) == ["unit_id", "local_date", "class", "site", "eligible"]
        assert (sc["class"] == "heating_loop").all()
        for mth in scores.METHODS:
            assert mth in sc.columns and f"cand_{mth}" in sc.columns
        ep = pd.read_parquet(tmp / "sc_h" / "episodes.parquet")
        assert list(ep.columns) == ["unit_id", "class", "method", "start", "end", "n_days", "score", "peak_date",
                                    "rank_in_method"]
        for mth, g in ep.groupby("method"):
            assert sorted(g.rank_in_method) == list(range(1, len(g) + 1))
            assert g.sort_values("rank_in_method").score.is_monotonic_decreasing
        assert (tmp / "ap2_h" / "B_ref.parquet").exists()
        rv = tmp / "preregistration_review.yaml"
        rv.write_text("status: locked\nparameters_locked_at: 2026-12-16\n", encoding="utf-8")
        run_scores.main(tmp / "ap2_h", tmp / "sc_h3", tmp / "rep_sc_h3", fast(PH), "fake", "0" * 40,
                        cls="heating_loop", prereg_path=pa, heating_path=ph, review_path=rv, review_commit="1" * 40)
        rr = json.loads((tmp / "sc_h3" / "run_record.json").read_text(encoding="utf-8"))
        assert json.dumps(rr).count(prereg.file_sha256(rv)) >= 1 and "1" * 40 in json.dumps(rr)
        ph.write_text(ph.read_text(encoding="utf-8").replace("status: draft", "status: locked"), encoding="utf-8")
        try:
            run_scores.main(tmp / "ap2_h", tmp / "sc_h2", tmp / "rep_sc_h2", fast(PH), "fake", "0" * 40,
                            cls="heating_loop", prereg_path=pa, heating_path=ph)
        except SystemExit as e:
            assert "run_ap2.py" in str(e)
        else:
            raise AssertionError("heating hash changed: heating scoring must be refused")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                           # report every failure, not only the first
            failed += 1
            print("FAIL", t.__name__, "-", type(e).__name__, str(e)[:300])
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
