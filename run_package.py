"""AP6.1-AP6.2: build the expert-review package of one unit class (rater workbook + plot pages + organiser key).

Usage:  python run_package.py --class ahu|heating_loop [--run student] [--scores-dir DIR] [--ap2-dir DIR]
        python run_package.py --class ahu --pages-only      (D-78: draw the page images of the existing package
              again, same case codes and days from organiser/key.csv; the workbooks, the equipment table and the
              key stay untouched; old images go to organiser/pages_before_redraw/)
Refuses to run unless
  - the same lock rule as run_scores.py holds (prereg.assert_scores_locked): the scoring file(s) of the class and
    config/preregistration_review.yaml are locked, committed and unchanged since their lock commits, and
  - scores_meta.json carries that file's name, commit and sha256 and the sha256 and commit of the locked review
    file (option C: run_scores.py ran after both locks; a different current review hash means the review file
    changed between scoring and packaging).
Reads   <work>/<scores-dir>/scores.parquet, episodes.parquet, scores_meta.json (run_scores.py)
        <work>/<ap2-dir>/B_raw.parquet (uncapped hourly means; also the per-hour band, D-78), fan_off.parquet
        (AHU: fan-off hours stay out of the temperature band), B_ref.parquet (contract input) (run_ap2.py)
        <work>/ap1/context_day.parquet (page header: outdoor temperature, holidays; equipment table calendar),
        unit_day.parquet (site and valid flag for the equipment table) (run_ap1.py)
        <work>/ap2/A_raw.parquet (AHU only: ON_hours, D-34, for the AP6.1 equipment table) (run_ap2.py)
        <work>/ap2_heating/flags.parquet (heating only: the 'active' flag for the control counts, H-13)
Writes  <work>/review_<class>/rater/      rater workbook + plot pages (CONFIDENTIAL: readings; hand over only
                                           through the agreed channel)
                                           + equipment_table_ahu.xlsx (AP6.1)
        <work>/review_<class>/organiser/  key.csv + key_meta.json (organiser only; never to the rater)
        <reports>/package_<run>_<class>/  PACKAGE_report.md + run_record.json (counts only)
Every review parameter comes from the review file; the controls rule and number from the scoring file.
Never uses the _w56 appendix output or an RQ1 branch (_daytype, _wholewin, _cleanoff).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba import package, prereg, runrecord, unit_table   # noqa: E402

ROOT = Path(__file__).resolve().parent
SCORING_FILE = {"ahu": ROOT / "config" / "preregistration.yaml",
                "heating_loop": ROOT / "config" / "preregistration_heating.yaml"}
# Input folders below the run's work folder (heating-stage interface contract, 11.12.2026).
INPUTS = {"ahu": {"scores": "scores", "ap2": "ap2"},
          "heating_loop": {"scores": "scores_heating", "ap2": "ap2_heating"}}


def check_locks(cls: str, root: Path = prereg.ROOT) -> dict:
    """Stop unless the class may be scored: the same lock rule as run_scores.py (prereg.assert_scores_locked: the
    class file(s) and the review file locked, committed and unchanged since their lock commits). Return the commits
    and hashes check_scores_meta compares, plus the lock commits (cited in the thesis) and, for a heating run, the
    sha256 of the AHU file its parameters inherit."""
    C = prereg.assert_scores_locked(cls, root)
    root = Path(root)
    out = {"scoring_file": prereg.REL[cls], "scoring_commit": C[cls],
           "scoring_sha256": prereg.file_sha256(root / prereg.REL[cls]),
           "review_commit": C["review"], "review_sha256": prereg.file_sha256(root / prereg.REL["review"]),
           "lock_commits": C["lock_commits"]}
    if cls == "heating_loop":
        out["ahu_sha256"] = prereg.file_sha256(root / prereg.REL["ahu"])
    return out


def load_inputs(scores_dir: Path, ap2_dir: Path):
    if "_w56" in scores_dir.name or "_w56" in ap2_dir.name:
        raise SystemExit("The appendix window (_w56) never goes into the review package.")
    for suf in ("_daytype", "_wholewin", "_cleanoff"):
        if suf in scores_dir.name or suf in ap2_dir.name:
            raise SystemExit(f"An RQ1 branch ({suf}) never goes into the review package.")
    meta = json.loads((scores_dir / "scores_meta.json").read_text(encoding="utf-8"))
    scores = pd.read_parquet(scores_dir / "scores.parquet")
    eps = pd.read_parquet(scores_dir / "episodes.parquet")
    braw = pd.read_parquet(ap2_dir / "B_raw.parquet")
    bref = pd.read_parquet(ap2_dir / "B_ref.parquet")
    return meta, scores, eps, braw, bref


def load_fan_off(ap2_dir: Path):
    """AP2 fan_off.parquet, or None when the folder has none (heating: no fan; the band then needs none)."""
    f = Path(ap2_dir) / "fan_off.parquet"
    return pd.read_parquet(f) if f.exists() else None


def report(summary: dict, run_name: str) -> str:
    s = {k: v for k, v in summary.items() if not k.startswith("_")}
    L = [f"# Review package — run `{run_name}`, class `{s['class']}`\n",
         "Counts only. The rater folder and the organiser key stay on K:; the rater folder goes to the rater "
         "through the agreed channel, the key never does.\n",
         f"- item mode **{s['item_mode']}**, scale **{s['scale']}**",
         f"- episodes per method: registered {s['n_per_method_registered']}, used **{s['n_per_method_used']}** "
         f"(available: {', '.join(f'{m} {n}' for m, n in s['episodes_available'].items())})",
         f"- review items from candidates: {s['items']} (shared by more than one method: {s['items_shared']})",
         f"- controls: {s['controls']} (rule `{s['control_rule']}`; shortened runs: {s['controls_shortened']})",
         f"- repeats: {s['repeats']}; pages to rate: **{s['pages']}**; calibration pages: "
         f"{s['calibration_pages']} of {s.get('calibration_pages_registered', s['calibration_pages'])}"
         + (" (an empty calibration pool skips its page; never borrowed from another pool)"
            if s['calibration_pages'] < s.get('calibration_pages_registered', 0) else ""),
         f"- scoring file `{s['scoring_file']}` commit `{s['scoring_commit'][:10]}` sha256 "
         f"`{s['scoring_sha256'][:12]}`; review file commit `{s['review_commit'][:10]}` sha256 "
         f"`{s['review_sha256'][:12]}`"]
    if "controls_by_activity" in s:
        A = s["controls_by_activity"]
        L.append(f"- control days by unit activity (H-13, reporting only; the draw is unchanged): {A['control_days']} "
                 f"control days; from units with 0 active days: **{A['from_units_with_0_active_days']}** "
                 f"({A['units_with_0_active_days']} such units); from units with < {A['below_share']:.0%} active "
                 f"days (the 0 ones included): **{A['from_units_below_share']}** ({A['units_below_share']} such "
                 "units); active = mean dT >= 1 K")
    if "equipment_table" in s:
        E = s["equipment_table"]
        L.append(f"- equipment table (AP6.1): {E['units']} units; per schedule type "
                 f"{', '.join(f'{k} {v}' for k, v in E['per_type'].items())}; shown to the rater: "
                 f"{E['shown_to_rater']}")
    return "\n".join(L) + "\n"


def main(cls: str, scores_dir: Path, ap2_dir: Path, out_dir: Path, report_dir: Path, cfg: dict, P_scoring: dict,
         hashes: dict, run_name: str, argv=(), ap1_dir: Path | None = None, band_spec: dict | None = None) -> dict:
    """ap1_dir: AP1 output (context_day.parquet for the page header and the equipment table's calendar;
    unit_day.parquet for its site and valid flag); the run hours of the equipment table are AP2 A_raw ON_hours.
    Without it the pages carry no outdoor temperature or holiday mark and no equipment table is written.
    band_spec: package.band_spec_for(cls) unless given."""
    t0 = time.time()
    package.check_review(cfg, cls)
    meta, scores, eps, braw, bref = load_inputs(scores_dir, ap2_dir)
    package.check_scores_meta(meta, hashes["scoring_commit"], hashes["scoring_sha256"], hashes["review_sha256"],
                              cls, hashes["review_commit"], hashes["scoring_file"],
                              hashes.get("ahu_sha256"))                               # stops before any write
    ctx = pd.read_parquet(ap1_dir / "context_day.parquet") if ap1_dir else None
    summary = package.build(scores, eps, braw, bref, cfg, P_scoring, cls, out_dir, hashes, ctx,
                            fan_off=load_fan_off(ap2_dir), band_spec=band_spec)
    rc = P_scoring.get("review", {}).get("report_controls_by_activity")
    if rc:                                   # heating H-13: counts only; the controls were drawn as registered
        flags = pd.read_parquet(Path(ap2_dir) / "flags.parquet")
        summary["controls_by_activity"] = package.control_activity_counts(summary["_control_days"], flags,
                                                                          float(rc["below_share"]))
    if ap1_dir and cls in cfg.get("equipment_table", {}).get("classes", []):
        t = unit_table.table(pd.read_parquet(ap2_dir / "A_raw.parquet"),            # ON_hours (D-34)
                             pd.read_parquet(ap1_dir / "unit_day.parquet"), ctx, cfg)
        unit_table.write_rater_table(Path(out_dir) / "rater" / f"equipment_table_{cls}.xlsx", t, cfg)
        summary["equipment_table"] = unit_table.counts(t, cfg)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "PACKAGE_report.md").write_text(report(summary, run_name), encoding="utf-8")
    rec = runrecord.build(run_name, list(argv), [str(scores_dir), str(ap2_dir)] + ([str(ap1_dir)] if ap1_dir else []),
                          {"seconds": round(time.time() - t0), "step": f"package_{cls}", **hashes})
    runrecord.write(rec, report_dir / "run_record.json", out_dir / "organiser" / "run_record.json")
    return summary


def pages_only(cls: str, scores_dir: Path, ap2_dir: Path, out_dir: Path, report_dir: Path, cfg: dict, hashes: dict,
               run_name: str, argv=(), ap1_dir: Path | None = None, band_spec: dict | None = None) -> dict:
    """D-78: draw only the page images of the existing package in out_dir again (package.redraw_pages). Same
    checks as main() before anything is touched; writes nothing but the images, the moved old images and
    PAGES_redraw_record.json (report folder + organiser). PACKAGE_report.md and run_record.json stay."""
    t0 = time.time()
    package.check_review(cfg, cls)
    meta, scores, _eps, braw, _bref = load_inputs(scores_dir, ap2_dir)
    package.check_scores_meta(meta, hashes["scoring_commit"], hashes["scoring_sha256"], hashes["review_sha256"],
                              cls, hashes["review_commit"], hashes["scoring_file"],
                              hashes.get("ahu_sha256"))                               # stops before any write
    ctx = pd.read_parquet(Path(ap1_dir) / "context_day.parquet") if ap1_dir else None
    summary = package.redraw_pages(out_dir, scores, braw, cfg, cls, hashes, ctx, load_fan_off(ap2_dir), band_spec)
    rec = runrecord.build(run_name, list(argv), [str(scores_dir), str(ap2_dir)] + ([str(ap1_dir)] if ap1_dir else []),
                          {"seconds": round(time.time() - t0), "step": f"package_pages_only_{cls}",
                           **{k: v for k, v in summary.items() if not k.startswith("_")}, **hashes})
    runrecord.write(rec, Path(report_dir) / "PAGES_redraw_record.json",
                    Path(out_dir) / "organiser" / "PAGES_redraw_record.json")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", required=True, choices=sorted(SCORING_FILE))
    ap.add_argument("--run", default="student")
    ap.add_argument("--scores-dir", default=None, help="below the run's work folder")
    ap.add_argument("--ap2-dir", default=None, help="below the run's work folder")
    ap.add_argument("--pages-only", action="store_true",
                    help="D-78: redraw only the page images of the existing package (workbooks and key untouched)")
    a = ap.parse_args()
    H = check_locks(a.cls)                                       # stops here before the locks
    from kimbo_ba.config import run_config, REPORTS
    RUN = run_config(a.run)
    work = RUN["work"]
    sc, a2 = work / (a.scores_dir or INPUTS[a.cls]["scores"]), work / (a.ap2_dir or INPUTS[a.cls]["ap2"])
    out, rep = work / f"review_{a.cls}", REPORTS / f"package_{a.run}_{a.cls}"
    if a.pages_only:
        S = pages_only(a.cls, sc, a2, out, rep, package.load_review(), H, a.run, sys.argv[1:], ap1_dir=work / "ap1")
        print(f"pages redrawn: {S['pages']} + {S['calibration_pages']} calibration; old images moved to "
              f"{S['backup']}; workbooks and key untouched")
        print("record:", rep / "PAGES_redraw_record.json")
    else:
        main(a.cls, sc, a2, out, rep, package.load_review(), prereg.load(SCORING_FILE[a.cls]), H, a.run,
             sys.argv[1:], ap1_dir=work / "ap1")
        print("report:", rep / "PACKAGE_report.md")
