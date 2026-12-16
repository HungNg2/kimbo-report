"""End-to-end on synthetic data, per class: run_ap2 -> lock fixtures (temporary git repo) -> run_scores ->
run_package, with the refusals. Run:  python tests/test_e2e.py

The lock fixtures are copies of the repo's three pre-registration files in a temporary git repo, with status and
lock date set there; the repo's own files are never changed. run_scores.py and run_package.py refuse in __main__
through prereg.assert_scores_locked (run_package via check_locks); the tests call those with root=<temp repo>.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ap2                                   # noqa: E402
import run_package                               # noqa: E402
import run_scores                                # noqa: E402
from kimbo_ba import package, prereg             # noqa: E402
from test_pipeline import fast                   # noqa: E402
from test_scripts import write_fake_ap1          # noqa: E402

LOCK_DATE = {"ahu": "2026-12-15", "heating_loop": "2026-12-17", "review": "2026-12-16"}


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)


def _as_draft(text: str) -> str:
    """The file's text as a draft: undo status / parameters_locked_at of a locked file (the AHU and review files are
    locked since 16.12.2026), so that the fixtures start from a draft before and after the repo's own lock."""
    text = re.sub(r"(?m)^status: locked( *)", lambda m: "status: draft" + m.group(1) + " ", text, count=1)
    return re.sub(r'(?m)^parameters_locked_at: "[0-9-]+"( *)',
                  lambda m: "parameters_locked_at: null" + m.group(1) + " " * 8, text, count=1)


def _set_status(repo: Path, key: str, status: str) -> None:
    """Write the repo's real pre-registration file into the temp repo with the given status (draft or locked)."""
    text = _as_draft((prereg.ROOT / prereg.REL[key]).read_text(encoding="utf-8"))
    assert "status: draft" in text and "parameters_locked_at: null" in text, prereg.REL[key]
    if status == "locked":
        text = text.replace("status: draft", "status: locked", 1).replace(
            "parameters_locked_at: null", f'parameters_locked_at: "{LOCK_DATE[key]}"', 1)
    (repo / prereg.REL[key]).write_text(text, encoding="utf-8")


def _commit(repo: Path, msg: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", msg)


def lock_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / "config").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    _git(repo, "config", "core.autocrlf", "false")
    for k in ("ahu", "heating_loop", "review"):
        _set_status(repo, k, "draft")
    _commit(repo, "drafts")
    return repo


def refused(fn, *a, **kw) -> str:
    try:
        fn(*a, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not refuse")


def write_ap1(tmp: Path, heating: bool) -> Path:
    """The synthetic AP1 output of test_scripts, with two fixes for a whole package run:
    - unit_day carries the site, as run_ap1.py writes it (merge with the catalog; run_ap1.py:262);
    - the heating run gets four more circuits at other sites (copies of s1_HK1 with their own noise), so that the
      calibration pools are not empty after the candidates and controls (one loop over 45 days is too small)."""
    ap1 = write_fake_ap1(tmp, heating=heating)
    ts, ud, cat = (pd.read_parquet(ap1 / f"{n}.parquet") for n in ("unit_ts", "unit_day", "unit_catalog"))
    if heating:
        rng = np.random.default_rng(7)
        base_ts, base_ud, base_cat = ts[ts.unit_id == "s1_HK1"], ud[ud.unit_id == "s1_HK1"], cat[cat.unit_id == "s1_HK1"]
        for i in range(2, 6):
            u = f"s{i}_HK1"
            t = base_ts.assign(unit_id=u)
            t["value"] = t.value + rng.normal(0, 0.5, len(t)) + i
            ts = pd.concat([ts, t], ignore_index=True)
            ud = pd.concat([ud, base_ud.assign(unit_id=u)], ignore_index=True)
            cat = pd.concat([cat, base_cat.assign(unit_id=u, site=f"s{i}")], ignore_index=True)
        ts.to_parquet(ap1 / "unit_ts.parquet", index=False)
        cat.to_parquet(ap1 / "unit_catalog.parquet", index=False)
    ud = ud.drop(columns=[c for c in ("site",) if c in ud]).merge(cat[["unit_id", "site"]], on="unit_id")
    if heating:                     # AP1 'active' (mean dT >= 1 K): s5_HK1 never active, s4_HK1 on 1 day (< 5 %)
        ud["active"] = ud.unit_id.str.contains("HK1") & (ud.unit_id != "s5_HK1")
        s4 = ud.index[ud.unit_id == "s4_HK1"]
        ud.loc[s4[1:], "active"] = False
    ud.to_parquet(ap1 / "unit_day.parquet", index=False)
    return ap1


def context_for(scores: pd.DataFrame) -> pd.DataFrame:
    """AP1 context_day for the synthetic sites and dates (outdoor temperature, weekend, no holiday)."""
    rows = []
    for (site, day) in scores[["site", "local_date"]].drop_duplicates().itertuples(index=False):
        day = pd.Timestamp(day).date()
        rows.append({"site": site, "local_date": day, "T_out_mean": 12.0, "T_out_min": 8.0, "T_out_max": 16.0,
                     "weekday": day.strftime("%A"), "is_weekend": day.weekday() >= 5, "is_holiday": False,
                     "possible_regional_holiday": False})
    return pd.DataFrame(rows)


def end_to_end(cls: str) -> None:
    heating = cls == "heating_loop"
    sfx = "_heating" if heating else ""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        repo = lock_repo(tmp)
        pa, ph, pr = (repo / prereg.REL[k] for k in ("ahu", "heating_loop", "review"))
        ap1 = write_ap1(tmp, heating)
        work = tmp / "work"

        # --- both scripts refuse while either file is a draft
        class_keys = ["ahu", "heating_loop"] if heating else ["ahu"]
        draft_key = "heating_loop" if heating else "ahu"                  # the file of the class itself
        states = [(class_keys, ["review"]),                               # scoring file(s) locked, review draft
                  (["review"] + [k for k in class_keys if k != draft_key], [draft_key])]  # review locked, class draft
        if heating:                                                       # (c) only the AHU file locked
            states.append((["ahu"], ["heating_loop", "review"]))
        for locked, drafts in states:
            for k in ("ahu", "heating_loop", "review"):
                _set_status(repo, k, "locked" if k in locked else "draft")
            _commit(repo, f"{drafts} draft")
            m1 = refused(prereg.assert_scores_locked, cls, repo)            # what run_scores.py __main__ calls
            m2 = refused(run_package.check_locks, cls, repo)
            assert m1 == m2, "one lock rule for run_scores and run_package"
            for draft in drafts:
                assert f"{prereg.REL[draft]}: status is 'draft'" in m1, m1
        for k in class_keys + ["review"]:
            _set_status(repo, k, "locked")
        _commit(repo, "locks")
        if not heating:                                                   # the AHU run needs no heating lock
            assert "status: draft" in ph.read_text(encoding="utf-8") and not prereg.scores_lock_problems("ahu", repo)

        commits = prereg.assert_scores_locked(cls, repo)
        H = run_package.check_locks(cls, repo)
        assert H["scoring_file"] == prereg.REL[cls] and H["scoring_commit"] == commits[cls]
        assert H["review_commit"] == commits["review"] and H["review_sha256"] == prereg.file_sha256(pr)
        assert H["lock_commits"] == commits["lock_commits"] and all(H["lock_commits"].values())
        assert ("ahu_sha256" in H) == heating

        # --- AP2 -> scores with the locked files
        P = prereg.load_class(cls, pa, ph)
        run_ap2.main(ap1, work / f"ap2{sfx}", tmp / "rep_ap2", P, 28, "fake", cls=cls, prereg_path=pa,
                     heating_path=ph)
        run_scores.main(work / f"ap2{sfx}", work / f"scores{sfx}", tmp / "rep_sc", fast(P), "fake", commits[cls],
                        cls=cls, prereg_path=pa, heating_path=ph, review_path=pr, review_commit=commits["review"],
                        lock_commits=commits["lock_commits"])
        sc_dir, ap2_dir = work / run_package.INPUTS[cls]["scores"], work / run_package.INPUTS[cls]["ap2"]
        assert sc_dir.exists() and ap2_dir.exists(), "run_package reads the folders run_scores / run_ap2 write"
        sm = json.loads((sc_dir / "scores_meta.json").read_text(encoding="utf-8"))
        assert sm["review_sha256"] == H["review_sha256"] and sm["prereg_sha256"] == H["scoring_sha256"]
        assert sm["lock_commits"] == H["lock_commits"]
        scores_df = pd.read_parquet(sc_dir / "scores.parquet")
        context_for(scores_df).to_parquet(ap1 / "context_day.parquet", index=False)

        cfg = package.load_review(pr)
        P_scoring = prereg.load(repo / prereg.REL[cls])           # the controls rule and n of the class
        args = (cfg, P_scoring, H, "fake")

        # --- run_package refuses scores built with another prereg hash
        other = work / f"scores_other{sfx}"
        shutil.copytree(sc_dir, other)
        for key, val in [("prereg_sha256", "0" * 64), ("review_sha256", "1" * 64)] + (
                [("ahu_prereg_sha256", "2" * 64)] if heating else []):
            (other / "scores_meta.json").write_text(json.dumps({**sm, key: val}), encoding="utf-8")
            msg = refused(run_package.main, cls, other, ap2_dir, tmp / "out_bad", tmp / "rep_bad", *args,
                          ap1_dir=ap1)
            assert "locked" in msg and not (tmp / "out_bad").exists(), key

        # --- run_package refuses the _w56 appendix inputs
        w56 = work / f"scores{sfx}_w56"
        shutil.copytree(sc_dir, w56)
        assert "_w56" in refused(run_package.main, cls, w56, ap2_dir, tmp / "out_w", tmp / "rep_w", *args)
        shutil.copytree(ap2_dir, work / f"ap2{sfx}_w56")
        assert "_w56" in refused(run_package.main, cls, sc_dir, work / f"ap2{sfx}_w56", tmp / "out_w", tmp / "rep_w",
                                 *args)
        assert not (tmp / "out_w").exists()

        # --- the package itself
        out = work / f"review_{cls}"
        summary = run_package.main(cls, sc_dir, ap2_dir, out, tmp / "rep_pkg", *args, ap1_dir=ap1)
        assert summary["class"] == cls and summary["pages"] > 0
        assert summary["n_per_method_registered"] == cfg["classes"][cls]["episodes_per_method"]
        assert summary["controls"] <= P_scoring["review"]["controls"]["n"]
        assert any((out / "rater").glob("*.xlsx")) and (out / "organiser" / "key.csv").exists()
        assert (out / "rater" / "equipment_table_ahu.xlsx").exists() == (not heating)
        # --- D-78: redraw only the page images; workbooks, key and report stay byte for byte
        import hashlib
        kept = sorted((out / "rater").glob("*.xlsx")) + [out / "organiser" / "key.csv", tmp / "rep_pkg" / "PACKAGE_report.md"]
        sha = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in kept}
        pngs = sorted(p.relative_to(out) for p in (out / "rater").rglob("*.png"))
        R = run_package.pages_only(cls, sc_dir, ap2_dir, out, tmp / "rep_pkg", cfg, H, "fake", ap1_dir=ap1)
        assert {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in kept} == sha
        assert sorted(p.relative_to(out) for p in (out / "rater").rglob("*.png")) == pngs
        assert R["old_images_moved"] == len(pngs) == R["pages"] + R["calibration_pages"]
        rep = (tmp / "rep_pkg" / "PACKAGE_report.md").read_text(encoding="utf-8")
        assert f"class `{cls}`" in rep and H["review_commit"][:10] in rep
        if heating:                                                   # H-13 counts, reporting only
            A = summary["controls_by_activity"]
            assert A["units_with_0_active_days"] == 1 and A["units_below_share"] == 2
            assert A["control_days"] == P_scoring["review"]["controls"]["n"] >= A["from_units_below_share"] \
                >= A["from_units_with_0_active_days"]
            assert "control days by unit activity (H-13" in rep
            assert (work / f"scores{sfx}" / "appendix_season_start.parquet").exists()
        else:
            assert "controls_by_activity" not in summary and "unit activity" not in rep
        rr = json.loads((tmp / "rep_pkg" / "run_record.json").read_text(encoding="utf-8"))
        assert H["lock_commits"]["review"] in json.dumps(rr)

        # --- (b) heating: the AHU file changed after the heating lock stops both scripts
        if heating:
            pa_text = pa.read_text(encoding="utf-8")
            pa.write_text(pa_text + "\n# edited after the heating lock\n", encoding="utf-8")
            _commit(repo, "edit AHU after the heating lock")
            m1 = refused(prereg.assert_scores_locked, cls, repo)
            assert m1 == refused(run_package.check_locks, cls, repo)
            assert f"{prereg.REL['ahu']}: the file has changed since its lock commit" in m1, m1
            pa.write_text(pa_text, encoding="utf-8")                       # back to the locked text
            _commit(repo, "revert the AHU edit")
            assert run_package.check_locks(cls, repo)["ahu_sha256"] == sm["ahu_prereg_sha256"]

        # --- (a) the review file changed after scoring: both refuse at the lock; and scores made with the old review
        # file never match a new review hash (check_scores_meta, before anything is written)
        pr.write_text(pr.read_text(encoding="utf-8") + "\n# edited after scoring\n", encoding="utf-8")
        _commit(repo, "edit review after scoring")
        m1 = refused(prereg.assert_scores_locked, cls, repo)
        assert m1 == refused(run_package.check_locks, cls, repo)
        assert f"{prereg.REL['review']}: the file has changed since its lock commit" in m1, m1
        H2 = {**H, "review_sha256": prereg.file_sha256(pr), "review_commit": _git(repo, "log", "-1", "--format=%H",
                                                                                   "--", prereg.REL["review"]).stdout.strip()}
        msg = refused(run_package.main, cls, sc_dir, ap2_dir, tmp / "out_a", tmp / "rep_a", cfg, P_scoring, H2, "fake")
        assert "review sha256" in msg and "review commit" in msg and not (tmp / "out_a").exists()


def test_a_locked_file_with_non_ascii_text_counts_as_unchanged():
    """Regression: git output was decoded with the Windows locale, so a locked file with 'đợt' or '≥' counted as
    changed since its lock commit and no class could ever be scored."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = lock_repo(Path(tmp))
        for k in ("ahu", "review"):
            _set_status(repo, k, "locked")
            assert any(ord(c) > 127 for c in (repo / prereg.REL[k]).read_text(encoding="utf-8")), k
        _commit(repo, "locks")
        assert prereg.scores_lock_problems("ahu", repo) == []


def test_end_to_end_ahu():
    end_to_end("ahu")


def test_end_to_end_heating_loop():
    end_to_end("heating_loop")


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    ok = 0
    for f in fns:
        try:
            f()
            ok += 1
            print("ok  ", f.__name__)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("FAIL", f.__name__, type(e).__name__, e)
    print(f"{ok} of {len(fns)} tests passed")
    sys.exit(0 if ok == len(fns) else 1)
