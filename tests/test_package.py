"""Review package (AP6): episode matcher, package generator, lock checks and ratings loader, on synthetic data
only. Run with `python tests/test_package.py`."""
import copy
import json
import re
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from kimbo_ba import match, package, prereg, ratings   # noqa: E402
from kimbo_ba.select import episodes, select_top        # noqa: E402
import run_package                                      # noqa: E402

METHODS = ["kmeans", "iforest", "lof", "hbos"]
BLIND = re.compile(r"k-?means|i(solation)?[ _-]?forest|\blof\b|\bhbos\b|score|rank|method|control|candidate|"
                   r"random baseline|flagged by", re.I)
D0 = date(2026, 6, 1)
HASHES = {"scoring_file": "preregistration.yaml", "scoring_commit": "a" * 40, "scoring_sha256": "b" * 64,
          "review_commit": "c" * 40, "review_sha256": "d" * 64}
CONTROLS = {"ahu": {"from": "lower_half_mean_rank", "n": 5, "stratify": "unit"},
            "heating_loop": {"from": "lower_half_mean_rank", "n": 3, "stratify": "unit"}}
P_SCORING = {"review": {"controls": CONTROLS["ahu"]}}               # scoring prereg: only what the package reads
P_HEATING = {"review": {"controls": CONTROLS["heating_loop"]}}
SCORES_COLS = ["unit_id", "local_date", "class", "site", "eligible", *METHODS, "lof_per_row", "iforest_other",
               *[f"cand_{m}" for m in METHODS + ["iforest_other"]]]
EPISODE_COLS = ["unit_id", "class", "method", "start", "end", "n_days", "score", "peak_date", "rank_in_method"]
FLOORS = {"FAN": 5.0, "T_sup": 0.5, "T_ext": 0.5, "F": 0.5, "R": 0.5}


def d(k: int) -> date:
    return D0 + timedelta(days=k)


# ---------------------------------------------------------------- synthetic inputs
def synth(seed=0, n_days=70, units=("AHU-A1", "AHU-A2", "AHU-B1", "AHU-B2"), few=None,
          channels=("FAN", "T_sup", "T_ext"), cls="ahu"):
    """scores, episodes, B_raw, B_ref exactly in the shape of the heating-stage interface contract (11.12.2026).
    few = (method, n): keep only the n best episodes of that method. iforest_other (RQ1 sensitivity) gets a huge
    spike that the package must ignore."""
    from kimbo_ba.scaling import trailing_scale
    from kimbo_ba.select import tie_key
    rng = np.random.default_rng(seed)
    rows, braw, off = [], [], []
    for ui, u in enumerate(units):
        for k in range(n_days):
            r = {"unit_id": u, "local_date": d(k), "class": cls, "site": u[4], "eligible": k >= 14}
            for m in METHODS:
                r[m] = rng.normal()
            r["lof_per_row"], r["iforest_other"] = rng.normal(), rng.normal() + (50 if k == 20 else 0)
            if ui == 0 and 40 <= k <= 42:                       # shared by all four methods
                for m in METHODS:
                    r[m] += 8 + (k == 41)
            if ui == 2 and k in (50, 51):                       # shared by two methods
                r["kmeans"] += 7
                r["iforest"] += 7
            if ui == 1 and k == 33:
                r["lof"] += 6
            rows.append(r)
            fan = np.where((np.arange(24) >= 6) & (np.arange(24) < 18), 80.0, 0.0) + rng.normal(0, 1, 24)
            b = {"unit_id": u, "local_date": d(k)}
            for c in channels:
                base = fan if c == "FAN" else 20 + 2 * np.sin(np.arange(24) / 4) + rng.normal(0, 0.3, 24)
                b.update({f"{c}_{h:02d}": float(v) for h, v in enumerate(base)})
            braw.append(b)
            off.append(fan <= 5)
    s = pd.DataFrame(rows)
    for m in METHODS + ["iforest_other"]:
        s[f"cand_{m}"] = select_top(s[m].to_numpy(), s.unit_id.to_numpy(), s.local_date.to_numpy(),
                                    s.eligible.to_numpy())
    eps = []
    for m in METHODS + ["iforest_other"]:
        c = s[s[f"cand_{m}"]][["unit_id", "local_date", m]].rename(columns={m: "score"})
        e = episodes(c).assign(method=m, **{"class": cls})
        e["_t"] = [tie_key(u, x) for u, x in zip(e.unit_id, e.peak_date)]
        e = e.sort_values(["score", "_t"], ascending=[False, True])
        e["rank_in_method"] = np.arange(1, len(e) + 1)
        if few and few[0] == m:
            e = e.head(few[1])
        eps.append(e[EPISODE_COLS])
    braw = pd.DataFrame(braw)
    off = np.array(off)
    ref = []                                                      # B_ref as AP2 writes it: pooled, fan-off masked
    for u, g in braw.groupby("unit_id", sort=False):
        r = {"unit_id": g.unit_id.to_numpy(), "local_date": g.local_date.to_numpy()}
        for c in channels:
            X = g[[f"{c}_{h:02d}" for h in range(24)]].to_numpy(dtype=float).copy()
            if c in ("T_sup", "T_ext"):
                X[off[g.index]] = np.nan
            t = trailing_scale(list(g.local_date), X, FLOORS[c], 28, 14)
            r[f"{c}_med"], r[f"{c}_scale"] = t["med"], t["scale"]
        ref.append(pd.DataFrame(r))
    return s[SCORES_COLS], pd.concat(eps, ignore_index=True), braw, pd.concat(ref, ignore_index=True)


def synth_fan_off(braw: pd.DataFrame) -> pd.DataFrame:
    """AP2 fan_off as run_ap2 writes it (unit_id, local_date, '0'..'23'): fan off when the hourly FAN <= 5 %."""
    off = braw[[f"FAN_{h:02d}" for h in range(24)]].to_numpy(dtype=float) <= 5
    return pd.concat([braw[["unit_id", "local_date"]].reset_index(drop=True),
                      pd.DataFrame(off, columns=[str(h) for h in range(24)])], axis=1)


def meta_for(cls="ahu", **kw):
    return {"class": cls, "prereg_file": HASHES["scoring_file"], "prereg_commit": HASHES["scoring_commit"],
            "prereg_sha256": HASHES["scoring_sha256"], "ahu_prereg_sha256": HASHES["scoring_sha256"],
            "review_sha256": HASHES["review_sha256"], "review_commit": HASHES["review_commit"],
            "sensitivity_run": False, **kw}


def cfg_for(mode="peak_day", scale="tithi4", confidence=True, cls="ahu"):
    cfg = copy.deepcopy(package.load_review())
    cfg["item_mode"], cfg["scale"] = mode, scale
    cfg["confidence"]["enabled"] = confidence
    cfg["page"].update({"dpi": 30, "size_inches": [8, 5]})          # fast pages in tests
    return cfg


def build(tmp: Path, cfg, cls="ahu", seed=0, few=None, P=P_SCORING):
    s, e, b, o = synth(seed, few=few)
    out = package.build(s, e, b, o, cfg, P, cls, tmp, HASHES, fan_off=synth_fan_off(b))
    return out, pd.read_csv(tmp / "organiser" / "key.csv", keep_default_na=False)


def all_cells(xlsx: Path) -> list:
    wb = load_workbook(xlsx)
    return wb.sheetnames, [[c.value for c in row] for ws in wb.worksheets for row in ws.iter_rows()]


# ---------------------------------------------------------------- the review file
def test_review_file_is_usable_for_both_modes_and_scales():
    cfg = package.load_review()
    assert cfg["status"] == "locked" and cfg["parameters_locked_at"] == "2026-12-16"   # locked after the meeting
    assert cfg["item_mode"] == "peak_day" and cfg["scale"] == "tithi4"
    for mode in package.ITEM_MODES:
        for scale in ("six_level", "tithi4"):
            c = cfg_for(mode, scale)
            assert package.review_problems(c) == [], (mode, scale, package.review_problems(c))
    six = {x["code"]: x["class"] for x in cfg["scales"]["six_level"]}
    four = {x["label"]: x["class"] for x in cfg["scales"]["tithi4"]}
    assert [k for k, v in six.items() if v == "strict"] == ["clear_fault", "suspicious"]
    assert six["data_artefact"] == "artefact" and six["cannot_judge"] == "cannot_judge"
    assert four == {"Clear fault": "strict", "Suspicious": "strict", "Unusual but explainable": "explainable",
                    "Normal": "normal", "Cannot judge (data problem)": "cannot_judge"}
    assert cfg["classes"]["ahu"]["episodes_per_method"] == 5 and cfg["classes"]["heating_loop"]["episodes_per_method"] == 3
    assert not any("controls" in c for c in cfg["classes"].values())   # control counts live in the scoring files
    assert [p["from"] for p in cfg["calibration"]["pages"]] == ["lower_half_mean_rank", "top_mean_rank"]
    assert cfg["page"]["band"] == "B_ref" and cfg["page"]["band_sigmas"] == [1]
    assert len(cfg["deviations_from_P2"]) >= 5
    assert cfg["analysis"]["usefulness"]["tiebreak"] == ["explainability", "stability"]
    # decided at the meeting of 16.12 (D-72): peak day, Tithi's 4 levels, the explainability question is asked
    assert cfg["item_mode"] == "peak_day" and cfg["scale"] == "tithi4" and cfg["explainability"]["enabled"] is True
    assert cfg["raters"] == 1 and cfg["items"]["page_cap"]["max_days"] == 7


def test_bad_review_config_is_refused():
    c = cfg_for()
    c["item_mode"] = "whole_week"
    c["scales"]["tithi4"][0]["class"] = "fault"
    c["scales"]["tithi4"][1]["label"] = "Suspicious, maybe"
    p = " ".join(package.review_problems(c))
    assert "item_mode" in p and "unknown class" in p and "comma" in p
    try:
        package.check_review(cfg_for(), "cooling_loop")
        raise AssertionError("unknown class accepted")
    except ValueError:
        pass


# ---------------------------------------------------------------- matcher
def test_iou_of_day_ranges():
    assert match.iou(d(1), d(3), d(2), d(3)) == 2 / 3
    assert match.iou(d(1), d(1), d(1), d(1)) == 1.0
    assert match.iou(d(1), d(2), d(4), d(5)) == 0.0


def ep(unit, method, s, e, score, peak=None):
    return {"unit_id": unit, "method": method, "start": d(s), "end": d(e), "n_days": e - s + 1, "score": score,
            "peak_date": d(peak if peak is not None else s)}


def test_groups_are_connected_components_with_best_ranked_representative():
    eps = pd.DataFrame([ep("U1", "kmeans", 10, 12, 5.0, 11), ep("U1", "kmeans", 20, 20, 9.0),    # kmeans: rank 2, 1
                        ep("U1", "iforest", 11, 12, 9.0, 12), ep("U1", "iforest", 25, 25, 1.0),   # rank 1 matches km
                        ep("U1", "lof", 10, 13, 9.0, 10), ep("U1", "lof", 40, 40, 1.0),           # IoU(km) = 0.75
                        ep("U2", "hbos", 11, 12, 9.0, 12),                                         # other unit
                        ep("U1", "hbos", 30, 31, 1.0)])
    sel, n, counts = match.select_episodes(eps, METHODS, 5)
    assert n == 2 and counts == {m: 2 for m in METHODS}
    items = match.group_items(sel, METHODS)
    assert len(items) == 6                                         # 1 shared item + 5 lone episodes
    big = items[items.n_methods > 1].iloc[0]
    assert big.ranks == {"kmeans": [2], "iforest": [1], "lof": [1]}
    assert big.start == d(10) and big.end == d(13)                 # union of the members
    from kimbo_ba.select import tie_key                            # rank tie iforest vs lof -> tie_key
    exp = "iforest" if tie_key("U1", d(12)) < tie_key("U1", d(10)) else "lof"
    assert big.rep_method == exp and big.peak_date == (d(12) if exp == "iforest" else d(10))
    assert match.credit(items, METHODS).sum().to_dict() == {m: 2 for m in METHODS}
    # a method with fewer episodes sets N for every method
    _, n1, c1 = match.select_episodes(eps.drop(index=[1]), METHODS, 5)
    assert n1 == 1 and c1["kmeans"] == 1


def test_one_to_one_and_threshold():
    a = pd.DataFrame([ep("U1", "kmeans", 1, 4, 3.0), ep("U1", "kmeans", 6, 6, 2.0)])
    b = pd.DataFrame([ep("U1", "iforest", 2, 4, 3.0), ep("U1", "iforest", 6, 9, 2.0)])
    sel = match.rank_episodes(pd.concat([a, b], ignore_index=True))
    pairs = match.pair_matches(sel[sel.method == "kmeans"], sel[sel.method == "iforest"], 0.5)
    assert len(pairs) == 1                                         # (6,6) vs (6,9): IoU 0.25 < 0.5
    items = match.group_items(sel, ["kmeans", "iforest"])
    assert sorted(items.n_methods) == [1, 1, 2]
    cr = match.credit(items, ["kmeans", "iforest"])
    assert cr.sum().to_dict() == {"kmeans": 2, "iforest": 2}      # every method keeps its own episodes


def test_days_shown_per_mode_and_cap():
    assert match.days_shown(d(0), d(20), d(10), "peak_day") == [d(10)]
    days = match.days_shown(d(0), d(20), d(10), "episode", 7, 3)
    assert days == [d(k) for k in range(7, 14)]
    assert match.days_shown(d(9), d(11), d(10), "episode") == [d(9), d(10), d(11)]


# ---------------------------------------------------------------- package
SPEC = {"window_days": 28, "floors": FLOORS, "temperature": ["T_sup", "T_ext"]}


def test_band_is_per_hour_from_the_28_days_before():
    s, e, b, r = synth(n_days=40, units=("AHU-A1",))
    b = package._norm(b)
    bands = package.hourly_bands(b, ["FAN", "T_sup"], SPEC, package._norm(synth_fan_off(b)))
    med, dev = bands["FAN"][d(35)]
    assert len(med) == 24 and med[10] > 70 and abs(med[2]) < 5       # follows the schedule: on 06-18, off at night
    assert np.all(dev >= FLOORS["FAN"])                               # the D-29 floor of the channel
    win = b[(b.local_date >= d(7)) & (b.local_date <= d(34))]         # [day - 28, day - 1], the day excluded
    v = win["FAN_10"].to_numpy()
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    assert med[10] == q50 and dev[10] == max((q75 - q25) / 1.349, FLOORS["FAN"])
    t_med, _ = bands["T_sup"][d(35)]
    assert np.isnan(t_med[2]) and not np.isnan(t_med[10])            # fan-off hours stay out of the temperature band
    assert np.isnan(bands["FAN"][d(0)][0]).all()                      # first day: no earlier day, no band
    assert np.isnan(bands["FAN"][d(package.MIN_HOUR_VALUES - 1)][0]).all()
    assert not np.isnan(bands["FAN"][d(package.MIN_HOUR_VALUES)][0]).all()
    assert bands["_bounds"] == {"FAN": (0.0, 100.0)}
    try:
        package.hourly_bands(b, ["T_sup"], SPEC)
        raise AssertionError("temperature band without fan_off accepted")
    except ValueError:
        pass
    try:
        package.hourly_bands(b.drop(columns="FAN_05"), ["FAN"], SPEC)
        raise AssertionError("B_raw without the channel accepted")
    except ValueError:
        pass
    c = cfg_for()
    c["page"]["band"] = "per_hour"                                 # the locked file keeps B_ref (D-78 records it)
    assert any("page.band" in p for p in package.review_problems(c))
    c = cfg_for()
    c["classes"]["ahu"]["controls"] = 5                            # counts belong to the scoring file
    assert any("controls belong" in p for p in package.review_problems(c))


def test_band_stays_inside_the_physical_range_and_spec_comes_from_the_locked_files():
    lo, hi = package.band_edges(np.array([2.0, 98.0, 50.0]), np.array([10.0, 10.0, 10.0]), 1, (0.0, 100.0))
    assert lo.tolist() == [0.0, 88.0, 40.0] and hi.tolist() == [12.0, 100.0, 60.0]
    lo, hi = package.band_edges(np.array([20.0]), np.array([1.0]), 1)
    assert lo.tolist() == [19.0] and hi.tolist() == [21.0]            # temperatures: not bounded
    ahu, hl = package.band_spec_for("ahu"), package.band_spec_for("heating_loop")
    assert ahu["window_days"] == hl["window_days"] == 28
    assert ahu["temperature"] == ["T_sup", "T_ext"] and hl["temperature"] == []
    assert {"FAN", "T_sup", "T_ext"} <= set(ahu["floors"]) and {"F", "R"} <= set(hl["floors"])
    assert package.hour_ticks(1) == list(range(0, 24, 2)) and package.hour_ticks(3) == [0, 6, 12, 18]
    assert package.hour_ticks(7) == [0, 12]


def test_footnote_follows_band_sigmas():
    one = package.band_caption([1])
    assert "1 typical deviation either side" in one and "3" not in one and "same hour of day" in one
    assert "1 and 3 typical deviations" in package.band_caption([3, 1])
    ahu = package.band_caption([1], ["FAN", "T_sup", "T_ext"], ["T_sup", "T_ext"])
    assert "fan band kept within 0-100 %" in ahu and "fan on only" in ahu
    assert "fan" not in package.band_caption([1], ["F", "R"], []).lower()
    with tempfile.TemporaryDirectory() as tmp:
        out, _ = build(Path(tmp), cfg_for())
        texts = [" ".join(t) for t in out["_page_texts"].values()]
        assert all(ahu in t and "Hour of day" in t for t in texts) and not any("1 and 3" in t for t in texts)


def context_for(s: pd.DataFrame) -> pd.DataFrame:
    """AP1 context_day of the synthetic sites: T_out per day, one public holiday at site A and one possible
    regional holiday everywhere."""
    rows = []
    for site in sorted(s.site.unique()):
        for k in range(70):
            rows.append({"site": site, "local_date": d(k), "T_out_mean": 10.0 + k / 10, "T_out_min": 5.0,
                         "T_out_max": 15.5, "weekday": d(k).strftime("%A"), "is_weekend": d(k).weekday() >= 5,
                         "is_holiday": site == "A" and k == 41, "possible_regional_holiday": k == 50})
    return pd.DataFrame(rows)


def test_page_header_shows_outdoor_temperature_and_holidays():
    ctx = {"T_out_mean": 12.34, "T_out_min": 5.0, "T_out_max": 15.5, "is_holiday": True,
           "possible_regional_holiday": False}
    page = cfg_for()["page"]
    h = package.day_header(d(41), ctx, page)
    assert "12.3 °C (5.0 to 15.5)" in h and "Public holiday" in h and h.startswith(f"{d(41):%a}")
    assert "Regional holiday" in package.day_header(d(50), {**ctx, "is_holiday": False,
                                                            "possible_regional_holiday": True}, page)
    assert "no data" in package.day_header(d(1), {**ctx, "T_out_mean": np.nan}, page)
    assert package.day_header(d(1), None, page) == f"{d(1):%a %d.%m.%Y}"     # no context row: date only
    s, e, b, r = synth()
    with tempfile.TemporaryDirectory() as tmp:
        out = package.build(s, e, b, r, cfg_for("episode"), P_SCORING, "ahu", Path(tmp), HASHES, context_for(s),
                            fan_off=synth_fan_off(b))
        key = pd.read_csv(Path(tmp) / "organiser" / "key.csv", keep_default_na=False)
        texts = {c: " ".join(t) for c, t in out["_page_texts"].items()}
        assert all("Outdoor" in t for t in texts.values())
        shared = key[(key.unit_id == "AHU-A1") & (key.first_day <= d(41).isoformat())
                     & (key.last_day >= d(41).isoformat())]
        assert len(shared) and all("Public holiday" in texts[c] for c in shared.case_id)
        assert not any(BLIND.search(t) for t in texts.values())


def test_calibration_e1_is_ordinary_and_e2_is_high_in_the_mean_rank():
    s, e, b, r = synth()
    with tempfile.TemporaryDirectory() as tmp:
        out, key = build(Path(tmp), cfg_for())
        cal = key[key.kind == "calibration"].set_index("case_id")
        assert list(cal.index) == ["E-1", "E-2"]
        assert cal.calibration_from.tolist() == ["lower_half_mean_rank", "top_mean_rank"]
        rated = key[key.kind != "calibration"]
        for c in cal.itertuples():
            assert not ((rated.unit_id == c.unit_id) & (rated.peak_date == c.peak_date)).any()   # no control/item
        ss = s[s.eligible].copy()
        ss["mr"] = pd.concat([ss[m].rank(ascending=False) for m in METHODS], axis=1).mean(axis=1)
        cand = ss[[f"cand_{m}" for m in METHODS]].any(axis=1)
        mr = {(u, x.isoformat()): v for u, x, v in zip(ss.unit_id, ss.local_date, ss.mr)}
        e1, e2 = (mr[(cal.loc[c, "unit_id"], cal.loc[c, "peak_date"])] for c in ("E-1", "E-2"))
        assert e2 <= ss.mr.quantile(0.1) and e1 > ss.mr.median()
        assert not cand[(ss.unit_id == cal.loc["E-2", "unit_id"])
                        & (ss.local_date == date.fromisoformat(cal.loc["E-2", "peak_date"]))].any()
        instr = " ".join(str(v) for row in all_cells(Path(tmp) / "rater" / "review_ahu.xlsx")[1] for v in row if v)
        assert "E-1 and E-2" in instr and "not rated" in instr
    with tempfile.TemporaryDirectory() as tmp:                     # seeded: same examples again
        _, key2 = build(Path(tmp), cfg_for())
        assert key2[key2.kind == "calibration"].equals(key[key.kind == "calibration"])


def test_contract_fixtures_have_the_exact_columns_and_iforest_other_is_ignored():
    s, e, b, r = synth()
    assert list(s.columns[:5]) == ["unit_id", "local_date", "class", "site", "eligible"]
    assert list(e.columns) == EPISODE_COLS and set(r.columns) >= {"FAN_med", "FAN_scale", "T_sup_med"}
    with tempfile.TemporaryDirectory() as tmp:
        out, key = build(Path(tmp), cfg_for())
        assert "iforest_other" not in " ".join(key.columns) and not key.methods.str.contains("other").any()
        assert set(out["episodes_available"]) == set(METHODS)


def test_both_item_modes_and_both_scales():
    for mode in package.ITEM_MODES:
        for scale in ("six_level", "tithi4"):
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                cfg = cfg_for(mode, scale)
                out, key = build(tmp, cfg)
                xlsx = tmp / "rater" / "review_ahu.xlsx"
                ws = load_workbook(xlsx)["Ratings"]
                dv = {str(v.sqref): v.formula1 for v in ws.data_validations.dataValidation}
                labels = [x["label"] for x in cfg["scales"][scale]]
                assert dv[f"C2:C{out['pages'] + 1}"] == '"' + ",".join(labels) + '"', (mode, scale)
                ex = [cfg["explainability"]["column"]] if cfg["explainability"]["enabled"] else []   # D-72: on
                assert [c.value for c in ws[1]][:5 + len(ex)] == ["Case ID", "Plot page", "Category", "Confidence",
                                                                   *ex, "Comment"]
                assert out["n_per_method_used"] == 5 and out["items_shared"] >= 1
                pages = sorted(p.stem for p in (tmp / "rater" / "pages").glob("*.png"))
                rated = key[key.kind != "calibration"]
                assert pages == sorted(rated.case_id) and len(pages) == out["pages"]
                assert len(list((tmp / "rater" / "calibration").glob("E-*.png"))) == 2
                assert (rated.kind == "control").sum() == 5 + 1 and (rated.repeat_of != "").sum() == 3
                assert rated.n_days_shown.max() <= 7
                if mode == "peak_day":
                    assert (rated.n_days_shown == 1).all()
                    assert (rated.first_day == rated.peak_date).all()
                instr = " ".join(str(v) for row in all_cells(xlsx)[1] for v in row if v)
                assert ("one plot page per day" in instr) == (mode == "peak_day")
                assert all(l in instr for l in labels)


# ---------------------------------------------------------------- rater-facing wording (16.12: formal register)
FORMAL_AHU = [   # the Instructions sheet of the locked review file (peak_day, tithi4, confidence, explainability on)
    ("What the review involves", "This review comprises 23 operating days of air handling units, presented as one "
     "plot page per day (the file name corresponds to the Case ID). For each day, please select a category and a "
     "confidence level in the 'Ratings' sheet. A comment may be added but is not required. Please allow "
     "approximately 3 to 5 minutes per page."),
    ("Important note", "<random_days_note>"),
    ("Reading the plots", "<band_note>"),
    ("Rating categories", None),
    ("Cells to be completed", "Please complete only the cells highlighted in yellow in the 'Ratings' sheet "
     "(columns: Category, Confidence, Does the page show why this case stands out?, Comment)."),
    ("Equipment table", "The separate file equipment_table_ahu.xlsx lists units whose operating mode is notable "
     "over the entire review period (for example, operation day and night). Please answer the question 'Is this "
     "mode intentional?' in that file for each unit listed."),
    ("Calibration", "Before the review begins, the example pages E-1 and E-2 will be discussed jointly to ensure "
     "that all participants interpret the categories in the same way. These example pages are not rated."),
]
INFORMAL = ["What you do", "Please note", "The plots", "Which cells to fill", "You will see", "Plan about",
            "A comment is optional", "we go through", "so everyone", "Only the yellow cells", "stands out over",
            "fill in"]


def _registered_strings(cfg: dict) -> list:
    """Every rater-facing text that comes from the locked review file: it must reach the rater word for word."""
    I, E, X = cfg["instructions"], cfg["equipment_table"], cfg["explainability"]
    return ([I["title"], I["random_days_note"], I["band_note"], cfg["confidence"]["meaning"], E["question"],
             X["column"]] + [s for x in package.levels(cfg) for s in (x["label"], x["meaning"])])


def test_instructions_are_formal_and_keep_every_registered_text():
    cfg = package.load_review()
    rows = package.instructions(cfg, "ahu", 23)
    got = {a: b for a, b in rows if a is not None}
    I = cfg["instructions"]
    for head, text in FORMAL_AHU:
        text = {"<random_days_note>": I["random_days_note"], "<band_note>": I["band_note"]}.get(text, text)
        assert got[head] == text, (head, got.get(head))
    assert got[cfg["explainability"]["column"]] == "Please select one of: Yes / Partly / No."
    assert got["Confidence"] == cfg["confidence"]["meaning"]
    joined = " ".join(str(v) for r in rows for v in r if v is not None)
    assert all(s in joined for s in _registered_strings(cfg)), "a registered text was changed or dropped"
    assert not [w for w in INFORMAL if w in joined], [w for w in INFORMAL if w in joined]
    assert not BLIND.search(joined), BLIND.search(joined)
    order = [a for a, _ in rows]                                    # same rows in the same order as before
    assert order.index("Rating categories") < order.index("Clear fault") < order.index("Cannot judge (data problem)")
    ep = {a: b for a, b in package.instructions(cfg_for("episode"), "ahu", 23) if a is not None}
    assert ep["What the review involves"].startswith(
        "This review comprises 23 cases of air handling units, presented as one plot page per case (the file name "
        "corresponds to the Case ID). Each case shows 1 to 7 consecutive operating days of a single unit; please "
        "rate each case as a whole. For each case, please select a category")
    one = {a: b for a, b in package.instructions(cfg, "ahu", 23, ["E-1"]) if a is not None}
    assert one["Calibration"].startswith("Before the review begins, the example page E-1 will be discussed")
    assert "This example page is not rated." in one["Calibration"]
    off = {a: b for a, b in package.instructions(cfg_for(confidence=False), "ahu", 23) if a is not None}
    assert "please select a category in the 'Ratings' sheet." in off["What the review involves"]


def test_ratings_sheet_keeps_its_headers_and_has_a_formal_legend():
    cfg = package.load_review()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "review_ahu.xlsx"
        package.write_rater_workbook(p, cfg, "ahu", ["A-01", "A-02"])
        ws = load_workbook(p)["Ratings"]
        head = [c.value for c in ws[1]]
        assert head[:6] == ["Case ID", "Plot page", "Category", "Confidence", cfg["explainability"]["column"],
                            "Comment"], "ratings.py reads these headers"
        assert ws.cell(2, 8).value == "Yellow = to be completed by the reviewer"
        assert [x.formula1 for x in ws.data_validations.dataValidation] == [
            '"' + ",".join(x["label"] for x in package.levels(cfg)) + '"', '"Low,Medium,High"', '"Yes,Partly,No"']


def test_confidence_column_can_be_switched_off():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = cfg_for(confidence=False)
        build(Path(tmp), cfg)
        ws = load_workbook(Path(tmp) / "rater" / "review_ahu.xlsx")["Ratings"]
        ex = [cfg["explainability"]["column"]] if cfg["explainability"]["enabled"] else []      # D-72: on
        assert [c.value for c in ws[1]][:4 + len(ex)] == ["Case ID", "Plot page", "Category", *ex, "Comment"]
        assert len(ws.data_validations.dataValidation) == 1 + len(ex)                          # Category (+ Yes/Partly/No)


def test_rater_file_is_blind_and_holds_no_key():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out, key = build(tmp, cfg_for("episode", "six_level"))
        sheets, cells = all_cells(tmp / "rater" / "review_ahu.xlsx")
        assert sheets == ["Instructions", "Ratings"]
        text = " ".join(str(v) for row in cells for v in row if v is not None)
        assert not BLIND.search(text), BLIND.search(text)
        assert not re.search(r"20\d\d-\d\d-\d\d|AHU-", text), "no unit or date in the workbook"
        for code, texts in out["_page_texts"].items():
            joined = " ".join(texts)
            assert not BLIND.search(joined), (code, BLIND.search(joined))
        for f in (tmp / "rater").rglob("*"):                       # nothing but pages and the workbook
            assert f.is_dir() or f.suffix in (".png", ".xlsx"), f
            if f.suffix == ".png":
                assert not re.search(rb"kmeans|iforest|hbos|lof|score", f.read_bytes()[:2000], re.I)
        assert (tmp / "organiser" / "key.csv").exists()
        assert not any((tmp / "rater").rglob("key*"))
        assert set(key.columns) >= {"case_id", "unit_id", "peak_date", "methods", "rank_kmeans", "scoring_commit",
                                    "scoring_sha256", "review_commit", "review_sha256"}
        try:
            package.build(*synth(), cfg_for(), P_SCORING, "ahu", tmp, HASHES)
            raise AssertionError("an existing package was overwritten")
        except (SystemExit, ValueError):
            pass


def png_size(p: Path):
    b = p.read_bytes()
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")


def test_controls_in_episode_mode_follow_the_candidate_lengths_and_layout():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out, key = build(tmp, cfg_for("episode"))
        orig = key[(key.repeat_of == "") & (key.kind != "calibration")]
        cand_len = set(orig[orig.kind == "candidate"].n_days_shown)
        ctrl = orig[orig.kind == "control"]
        assert len(cand_len) > 1, "synthetic data should give candidate items of different lengths"
        assert set(ctrl.n_days_shown) <= cand_len and not ctrl.control_shortened.any()
        sizes = {png_size(p) for p in (tmp / "rater" / "pages").glob("*.png")}
        assert len(sizes) == 1, sizes                              # identical page size for every case
        s = synth()[0]
        cand = s[[f"cand_{m}" for m in METHODS]].any(axis=1)
        bad = set(zip(s.unit_id[cand], s.local_date[cand]))
        for r in ctrl.itertuples():                                # control days: eligible, never a candidate
            days = pd.date_range(r.first_day, r.last_day).date
            assert len(days) == r.n_days_shown and not any((r.unit_id, x) in bad for x in days)
        assert ctrl.unit_id.nunique() >= min(len(ctrl), 3)         # stratified by unit


def test_key_gives_episode_start_end_and_length_in_peak_day_mode():
    """Tithi 15.12: peak_day pages show one day, so the key notes the episode behind each candidate item."""
    with tempfile.TemporaryDirectory() as tmp:
        out, key = build(Path(tmp), cfg_for("peak_day"))
        s, e, _, _ = synth()
        sel, _, _ = match.select_episodes(e, METHODS, 5)
        items = match.group_items(sel, METHODS, 0.5).set_index("item")
        cand = key[key.kind == "candidate"]
        assert len(cand) and (cand.n_days_shown == 1).all()
        for r in cand.itertuples():
            it = items.loc[r.item]
            assert (r.episode_start, r.episode_end) == (it.start.isoformat(), it.end.isoformat()), r.item
            assert int(r.episode_length_days) == (it.end - it.start).days + 1
            assert r.episode_start <= r.peak_date <= r.episode_end
        assert (cand.episode_length_days.astype(int) > 1).any(), "the synthetic data hold multi-day episodes"
        shared = cand[(cand.unit_id == "AHU-A1") & (cand.peak_date == d(41).isoformat()) & (cand.repeat_of == "")]
        assert len(shared) == 1 and shared.episode_start.iloc[0] <= d(40).isoformat() \
            and shared.episode_end.iloc[0] >= d(42).isoformat()
        other = key[key.kind != "candidate"]
        assert (other[["episode_start", "episode_end", "episode_length_days"]] == "").all().all()


def test_same_seed_gives_the_same_package():
    outs = []
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        for t in (Path(a), Path(b)):
            build(t, cfg_for("episode", "tithi4"))
            outs.append(t)
        A, B = outs
        assert all_cells(A / "rater" / "review_ahu.xlsx") == all_cells(B / "rater" / "review_ahu.xlsx")
        assert (A / "organiser" / "key.csv").read_bytes() == (B / "organiser" / "key.csv").read_bytes()
        pa = sorted((A / "rater").rglob("*.png"))
        assert pa and all(p.read_bytes() == (B / p.relative_to(A)).read_bytes() for p in pa)
        c = cfg_for("episode", "tithi4")
        c["seed"] = 1
        with tempfile.TemporaryDirectory() as t:
            build(Path(t), c)
            assert (Path(t) / "organiser" / "key.csv").read_bytes() != (A / "organiser" / "key.csv").read_bytes()


def test_a_method_with_fewer_than_five_episodes_sets_n_for_all():
    with tempfile.TemporaryDirectory() as tmp:
        out, key = build(Path(tmp), cfg_for(), few=("hbos", 3))
        assert out["n_per_method_used"] == 3 and out["episodes_available"]["hbos"] == 3
        cand = key[(key.kind == "candidate") & (key.repeat_of == "")]
        for m in METHODS:
            assert cand[f"n_ep_{m}"].sum() == 3, m
            ranks = [int(x) for v in cand[f"rank_{m}"] if v for x in str(v).split(";")]
            assert sorted(ranks) == [1, 2, 3]


def test_heating_class_uses_its_own_numbers_and_channels():
    s, e, b, r = synth(channels=("F", "R"), cls="heating_loop")
    with tempfile.TemporaryDirectory() as tmp:
        out = package.build(s, e, b, r, cfg_for("episode"), P_HEATING, "heating_loop", Path(tmp), HASHES)
        key = pd.read_csv(Path(tmp) / "organiser" / "key.csv", keep_default_na=False)
        assert out["n_per_method_used"] == 3 and out["controls"] == 3 and out["repeats"] == 1
        assert any("Flow temperature" in " ".join(t) for t in out["_page_texts"].values())
        assert (key["class"] == "heating_loop").all()


def test_controls_number_comes_from_the_scoring_file_and_an_open_rule_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        out, key = build(Path(tmp), cfg_for(), P={"review": {"controls": {**CONTROLS["ahu"], "n": 4}}})
        assert out["controls"] == 4 and ((key.kind == "control") & (key.repeat_of == "")).sum() == 4
    for bad in ({"status": "OPEN", "n": 5}, {**CONTROLS["ahu"], "stratify": "site"}, {**CONTROLS["ahu"], "n": 0}):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                build(Path(tmp), cfg_for(), P={"review": {"controls": bad}})
                raise AssertionError(f"package built with controls {bad}")
            except ValueError as e:
                assert "controls" in str(e)


def test_control_days_are_counted_by_unit_activity_and_the_draw_is_unchanged():
    """Heating H-13: counts only. u0 has 0 active days, u1 1 of 40 (2.5 %), u2 2 of 40 (5 %, not below), u3 half."""
    days = [date(2026, 10, 1) + timedelta(days=i) for i in range(40)]
    rows = [(u, d, i < k) for u, k in (("u0", 0), ("u1", 1), ("u2", 2), ("u3", 20)) for i, d in enumerate(days)]
    flags = pd.DataFrame(rows, columns=["unit_id", "local_date", "active"])
    ctrl = [("u0", days[3]), ("u0", days[9]), ("u1", days[5]), ("u2", days[7]), ("u3", days[1])]
    A = package.control_activity_counts(ctrl, flags, 0.05)
    assert A["control_days"] == 5 and A["from_units_with_0_active_days"] == 2
    assert A["from_units_below_share"] == 3, "u0 twice and u1; u2 at exactly 5 % is not below"
    assert A["units_with_0_active_days"] == 1 and A["units_below_share"] == 2
    try:
        package.control_activity_counts(ctrl, flags.drop(columns="active"))
        raise AssertionError("flags without 'active' accepted")
    except ValueError:
        pass
    # the draw does not read the activity: the same package with and without the reporting key
    s, e, b, r = synth(channels=("F", "R"), cls="heating_loop")
    P_rep = {"review": {**P_HEATING["review"],
                        "report_controls_by_activity": {"active": "ap2_flag_active", "below_share": 0.05}}}
    got = []
    for P in (P_HEATING, P_rep):
        with tempfile.TemporaryDirectory() as tmp:
            got.append(package.build(s, e, b, r, cfg_for(), P, "heating_loop", Path(tmp), HASHES)["_control_days"])
    assert got[0] == got[1] and len(got[0]) == CONTROLS["heating_loop"]["n"], "peak-day mode: one day per control"


def test_an_empty_calibration_pool_skips_its_page_but_an_empty_controls_pool_stops():
    cfg = cfg_for()
    cfg["calibration"]["pages"][1]["top_share"] = 1e-9           # E-2: the top share holds no eligible day
    with tempfile.TemporaryDirectory() as tmp:
        out, key = build(Path(tmp), cfg)
        assert out["calibration_pages"] == 1 and out["calibration_pages_registered"] == 2
        assert sorted(key.loc[key.kind == "calibration", "case_id"]) == ["E-1"], "E-2 skipped, never borrowed"
        meta = json.loads((Path(tmp) / "organiser" / "key_meta.json").read_text(encoding="utf-8"))
        assert meta["calibration_pages"] == 1 and meta["calibration_pages_registered"] == 2
        _, cells = all_cells(next((Path(tmp) / "rater").glob("*.xlsx")))
        text = " ".join(str(v) for row in cells for v in row if v)
        assert "the example page E-1 will be discussed" in text and "E-2" not in text
        rep = run_package.report(out, "x")
        assert "calibration pages: 1 of 2 (an empty calibration pool skips its page" in rep
    with tempfile.TemporaryDirectory() as tmp:
        out, _ = build(Path(tmp), cfg_for())
        rep = run_package.report(out, "x")
        assert "calibration pages: 2 of 2" in rep and "skips its page" not in rep
    P_many = {"review": {**P_SCORING["review"], "controls": {**CONTROLS["ahu"], "n": 100000}}}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            build(Path(tmp), cfg_for(), P=P_many)
            raise AssertionError("a short controls pool must stop")
        except ValueError as e:
            assert "controls pool has no day left" in str(e)


# ---------------------------------------------------------------- locks
def test_draft_review_file_is_refused():
    """In a temporary git repo (independent of whether the repo's own files are locked yet): AHU file locked,
    review file draft -> run_package refuses with the same message as run_scores."""
    from test_e2e import lock_repo, _set_status, _commit
    with tempfile.TemporaryDirectory() as tmp:
        repo = lock_repo(Path(tmp))
        _set_status(repo, "ahu", "locked")
        _commit(repo, "ahu lock")
        try:
            run_package.check_locks("ahu", repo)
            raise AssertionError("run_package accepted the draft review file")
        except SystemExit as e:
            assert "config/preregistration_review.yaml: status is 'draft'" in str(e)
            try:
                prereg.assert_scores_locked("ahu", repo)
            except SystemExit as e2:
                assert str(e2) == str(e)


def test_scores_meta_must_carry_the_locked_hashes():
    H = HASHES
    args = (H["scoring_commit"], H["scoring_sha256"], H["review_sha256"], "ahu", H["review_commit"], H["scoring_file"])
    package.check_scores_meta(meta_for(), *args)
    for k, v in [("prereg_commit", "0" * 40), ("prereg_sha256", None),
                 ("review_sha256", "e" * 64),                       # review file changed between scoring and package
                 ("review_commit", "f" * 40), ("prereg_file", "preregistration_heating.yaml"),
                 ("sensitivity_run", True), ("class", "heating_loop"), ("class", None)]:
        try:
            package.check_scores_meta(meta_for(**{k: v}), *args)
            raise AssertionError(f"accepted bad {k}")
        except SystemExit:
            pass


def write_contract_dirs(sc: Path, a2: Path, s, e, b, r, meta: dict) -> None:
    """The run_scores / run_ap2 output folders of one class, as the interface contract names them (reusable in the
    end-to-end test after the merge)."""
    sc.mkdir(parents=True, exist_ok=True)
    a2.mkdir(parents=True, exist_ok=True)
    s.to_parquet(sc / "scores.parquet", index=False)
    e.to_parquet(sc / "episodes.parquet", index=False)
    b.to_parquet(a2 / "B_raw.parquet", index=False)
    r.to_parquet(a2 / "B_ref.parquet", index=False)
    if "FAN_00" in b:
        synth_fan_off(b).to_parquet(a2 / "fan_off.parquet", index=False)
    (sc / "scores_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_run_package_main_refuses_unlocked_scores_and_writes_counts_only():
    s, e, b, r = synth()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sc, a2 = tmp / "scores", tmp / "ap2"
        write_contract_dirs(sc, a2, s, e, b, r, meta_for(review_sha256="e" * 64))
        try:
            run_package.main("ahu", sc, a2, tmp / "out", tmp / "rep", cfg_for(), P_SCORING, HASHES, "fake")
            raise AssertionError("scores made with another review file accepted")
        except SystemExit:
            assert not (tmp / "out").exists(), "nothing may be written before the check"
        w56 = tmp / "scores_w56"
        write_contract_dirs(w56, tmp / "ap2_w56", s, e, b, r, meta_for())
        try:
            run_package.main("ahu", w56, tmp / "ap2_w56", tmp / "out", tmp / "rep", cfg_for(), P_SCORING, HASHES, "x")
            raise AssertionError("appendix window accepted")
        except SystemExit:
            pass
        (sc / "scores_meta.json").write_text(json.dumps(meta_for()), encoding="utf-8")
        run_package.main("ahu", sc, a2, tmp / "out", tmp / "rep", cfg_for(), P_SCORING, HASHES, "fake")
        rep = (tmp / "rep" / "PACKAGE_report.md").read_text(encoding="utf-8")
        assert "pages to rate" in rep and not re.search(r"20\d\d-\d\d-\d\d|AHU-|C-\d", rep)
        assert sorted(p.name for p in (tmp / "rep").iterdir()) == ["PACKAGE_report.md", "run_record.json"]
        # with the AP1 folder: page context and the AP6.1 equipment table in the rater folder, counts in the report
        from test_unit_table import fake_a_raw, fake_unit_day
        fake_a_raw().to_parquet(a2 / "A_raw.parquet", index=False)       # ON_hours (D-34) for the equipment table
        ap1 = tmp / "ap1"
        ap1.mkdir()
        context_for(s).to_parquet(ap1 / "context_day.parquet", index=False)
        fake_unit_day().to_parquet(ap1 / "unit_day.parquet", index=False)
        run_package.main("ahu", sc, a2, tmp / "out2", tmp / "rep2", cfg_for(), P_SCORING, HASHES, "fake",
                         ap1_dir=ap1)
        assert (tmp / "out2" / "rater" / "equipment_table_ahu.xlsx").exists()
        rep = (tmp / "rep2" / "PACKAGE_report.md").read_text(encoding="utf-8")
        assert "equipment table (AP6.1)" in rep and "shown to the rater: 2" in rep
        assert not re.search(r"20\d\d-\d\d-\d\d|AHU-|C-\d|Ahu", rep)


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pages_only_redraws_images_and_leaves_workbook_and_key_alone():
    """D-78: an existing package keeps its workbook (the sent sheet of D-76), key, codes and days; only the page
    images are drawn again, the old ones moved to the organiser folder."""
    s, e, b, r = synth()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sc, a2 = tmp / "scores", tmp / "ap2"
        write_contract_dirs(sc, a2, s, e, b, r, meta_for())
        out = tmp / "out"
        run_package.main("ahu", sc, a2, out, tmp / "rep", cfg_for(), P_SCORING, HASHES, "fake")
        xlsx = out / "rater" / "review_ahu.xlsx"
        wb = load_workbook(xlsx)                                   # the hand-edited sheet the rater got (D-76)
        wb.worksheets[0]["A1"] = "edited by hand"
        wb.save(xlsx)
        keep = [xlsx, out / "organiser" / "key.csv", out / "organiser" / "key_meta.json",
                tmp / "rep" / "PACKAGE_report.md", tmp / "rep" / "run_record.json"]
        before = {p: _sha(p) for p in keep}
        imgs = sorted(p.relative_to(out / "rater") for p in (out / "rater").rglob("*.png"))
        old = {p: _sha(out / "rater" / p) for p in imgs}
        # refusals first: nothing may be touched
        for bad in ({**HASHES, "review_sha256": "e" * 64}, {**HASHES, "scoring_commit": "f" * 40}):
            try:
                package.redraw_pages(out, s, b, cfg_for(), "ahu", bad, fan_off=synth_fan_off(b))
                raise AssertionError("a package of other locked files accepted")
            except SystemExit:
                pass
        try:
            package.redraw_pages(out, s, b, cfg_for(), "heating_loop", HASHES)
            raise AssertionError("key of another class accepted")
        except SystemExit:
            pass
        stray = out / "rater" / "pages" / "C-99.png"
        stray.write_bytes(b"x")
        try:
            package.redraw_pages(out, s, b, cfg_for(), "ahu", HASHES, fan_off=synth_fan_off(b))
            raise AssertionError("an image outside key.csv accepted")
        except SystemExit:
            pass
        stray.unlink()
        assert {p: _sha(out / "rater" / p) for p in imgs} == old and not (out / "organiser" / "pages_before_redraw").exists()
        (out / "rater" / imgs[0]).write_bytes(b"old flat band")           # stands for an image of the old code
        S = run_package.pages_only("ahu", sc, a2, out, tmp / "rep", cfg_for(), HASHES, "fake")
        assert {p: _sha(p) for p in keep} == before                        # workbook, key, report untouched
        assert sorted(p.relative_to(out / "rater") for p in (out / "rater").rglob("*.png")) == imgs
        assert (out / "rater" / imgs[0]).read_bytes() != b"old flat band"
        assert S["pages"] + S["calibration_pages"] == len(imgs) == S["old_images_moved"]
        backup = out / S["backup"]
        assert backup.is_relative_to(out / "organiser") and (backup / imgs[0]).read_bytes() == b"old flat band"
        assert sorted(p.name for p in (out / "rater").iterdir()) == ["calibration", "pages", "review_ahu.xlsx"]
        rec = json.loads((tmp / "rep" / "PAGES_redraw_record.json").read_text(encoding="utf-8"))
        assert rec["step"] == "package_pages_only_ahu" and (out / "organiser" / "PAGES_redraw_record.json").exists()
        for code, texts in S["_page_texts"].items():
            assert not BLIND.search(" ".join(texts)), code
        key = pd.read_csv(out / "organiser" / "key.csv", keep_default_na=False, dtype=str)
        cases = package.cases_from_key(key)
        assert [c["code"] for c in cases] == list(key.case_id)
        assert all(len(c["days"]) == int(n) for c, n in zip(cases, key.n_days_shown))


# ---------------------------------------------------------------- ratings
def fill(xlsx: Path, key: pd.DataFrame, cfg, rule):
    """Write synthetic ratings into the rater workbook: rule(key row) -> category label."""
    wb = load_workbook(xlsx)
    ws = wb["Ratings"]
    k = key.set_index("case_id")
    for row in ws.iter_rows(min_row=2):
        if row[0].value:
            row[2].value = rule(k.loc[row[0].value])
            if cfg["confidence"]["enabled"]:
                row[3].value = "High"
    wb.save(xlsx)


def test_ratings_counts_credit_shared_items_to_every_method():
    for scale in ("six_level", "tithi4"):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = cfg_for("peak_day", scale)
            out, key = build(tmp, cfg)
            L = {x["class"]: x["label"] for x in reversed(cfg["scales"][scale])}   # first label per class
            strict, normal = cfg["scales"][scale][0]["label"], L["normal"]

            def rule(r):                                         # shared items are faults, the rest normal
                if r.kind == "candidate" and ";" in r.methods:
                    return strict
                return normal
            xlsx = tmp / "rater" / "review_ahu.xlsx"
            fill(xlsx, key, cfg, rule)
            got = ratings.load_ratings(xlsx)
            assert len(got) == out["pages"] and set(got.category) == {strict, normal}
            res = ratings.analyse(got, key, cfg, "ahu")
            pm = res["per_method"]
            cand = key[(key.kind == "candidate") & (key.repeat_of == "")]
            for m in METHODS:
                shared = cand[(cand[f"n_ep_{m}"] > 0) & cand.methods.str.contains(";")]
                assert pm.loc[m, "strict_count"] == shared[f"n_ep_{m}"].sum(), (scale, m)
                assert pm.loc[m, "episodes"] == 5 and pm.loc[m, "missing"] == 0
            assert res["controls"]["controls"] == 5 and res["controls"]["control_rate_strict"] == 0.0
            assert res["repeats"] == {"pairs": 3, "rated_both": 3, "same_level": 3, "same_class": 3}
            u = res["usefulness"]
            assert set(u.values.ravel()) <= {"ahead", "behind", "level"}
            md = ratings.report(res)
            assert not re.search(r"20\d\d-\d\d-\d\d|AHU-|C-\d", md), "ratings report must hold aggregates only"


def test_ratings_reject_labels_off_the_scale_and_count_missing():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = cfg_for("peak_day", "tithi4")
        out, key = build(tmp, cfg)
        xlsx = tmp / "rater" / "review_ahu.xlsx"
        fill(xlsx, key, cfg, lambda r: "Data artefact / incomplete day")      # six_level label, not tithi4
        try:
            ratings.analyse(ratings.load_ratings(xlsx), key, cfg, "ahu")
            raise AssertionError("label off the scale accepted")
        except ValueError:
            pass
        fill(xlsx, key, cfg, lambda r: None)
        res = ratings.analyse(ratings.load_ratings(xlsx), key, cfg, "ahu")
        assert (res["per_method"].missing == 5).all() and res["controls"]["rated"] == 0


def test_usefulness_margin_then_explainability_then_stability():
    cfg = cfg_for()
    pm = pd.DataFrame({"strict_count": [4, 2, 2, 1], "explainable_share": [0.6, 0.8, 0.8, 0.2]},
                      index=pd.Index(METHODS, name="method"))
    u = ratings.usefulness(pm, cfg, stability={"kmeans": 0.9, "iforest": 0.7, "lof": 0.9, "hbos": 0.5})
    assert u.loc["kmeans", "iforest"] == "ahead" and u.loc["iforest", "kmeans"] == "behind"     # 4 - 2 >= 2
    assert u.loc["kmeans", "hbos"] == "ahead"
    assert u.loc["iforest", "hbos"] == "ahead (explainability)"                                # 2 - 1 < 2
    assert u.loc["iforest", "lof"] == "behind (stability)"         # same explainability -> stability decides
    assert u.loc["kmeans", "kmeans"] == "level"
    u2 = ratings.usefulness(pm.drop(columns="explainable_share"), cfg)
    assert u2.loc["iforest", "hbos"] == "level"                    # no explainability asked, no stability given


def test_explainability_column_when_enabled():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = cfg_for("peak_day", "tithi4")
        cfg["explainability"]["enabled"] = True
        out, key = build(tmp, cfg)
        xlsx = tmp / "rater" / "review_ahu.xlsx"
        ws = load_workbook(xlsx)["Ratings"]
        col = cfg["explainability"]["column"]
        assert [c.value for c in ws[1]][:6] == ["Case ID", "Plot page", "Category", "Confidence", col, "Comment"]
        assert '"Yes,Partly,No"' in [v.formula1 for v in ws.data_validations.dataValidation]
        wb = load_workbook(xlsx)
        k = key.set_index("case_id")
        for row in wb["Ratings"].iter_rows(min_row=2):
            if row[0].value:
                row[2].value = "Normal"
                row[4].value = "Yes" if k.loc[row[0].value, "methods"].startswith("kmeans") else "No"
        wb.save(xlsx)
        res = ratings.analyse(ratings.load_ratings(xlsx, cfg), key, cfg, "ahu")
        assert 0 < res["per_method"].loc["kmeans", "explainable_share"] <= 1
        assert res["per_method"].loc["hbos", "explainable_share"] < 1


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
