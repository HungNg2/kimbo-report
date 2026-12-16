"""AP5.2-AP5.7 comparison tables and RQ1 (A vs B, global-z ARI, 56-day column) from the scores output.

Usage:  python run_ap5.py [--run student] [--class ahu|heating_loop]
Run after run_scores.py (main window; and, for the RQ1 appendix column, run_scores.py --window 56). Nothing here
changes a candidate list: it reads the stored scores and lists. AP5.3 rebuilds the per-seed (per-MinPts) lists
from the AP2 matrices with the registered settings, so it takes about as long as run_scores.py; its median over
the seeds is checked against the stored score. RQ1 (A vs B, ARI) is AHU-only (prereg rq1.classes).
Reads   <work>/scores[_heating]/scores.parquet, episodes.parquet, scores_meta.json (run_scores.py)
        <work>/ap2[_heating]/A_final, B_pca, A_raw, B_raw, fan_off, flags, floor_hits, ap2_meta.json (run_ap2.py)
        <work>/ap1/context_day.parquet (outdoor temperature, weekend, holidays), events.parquet (AP5.7),
        unit_day.parquet (gap_adjacent: candidates shortly after an outage, C-14 check) (run_ap1.py)
        <work>/scores_w56/ if it exists (AHU, RQ1 appendix column)
        <work>/scores_daytype/ + ap2_daytype/, scores_wholewin/ + ap2_wholewin/ if they exist (AHU, RQ1 reference
        branches, C-12: run_ap2.py and run_scores.py with --reference daytype_centre | whole_window_per_unit)
        <work>/scores_cleanoff/ + ap2_cleanoff/ if they exist (AHU, RQ1 cleaning-off branch, C-13: run_ap1.py,
        run_ap2.py and run_scores.py with --cleaning-off)
Writes  <reports>/ap5_<run>[_heating]/AP5_report.md, ap5_tables.json, run_record.json (aggregates only: no unit id,
        no unit-day, no date)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba import compare as C, prereg, runrecord, scores   # noqa: E402
from run_ap2 import md                                          # noqa: E402
from run_scores import load_ap2                                 # noqa: E402
from kimbo_ba.scaling import REFERENCE_SUFFIX                   # noqa: E402

ALL = C.METHODS + ["iforest_other"]


def _read_scores(d: Path):
    s = pd.read_parquet(d / "scores.parquet")
    s["local_date"] = [pd.Timestamp(x).date() for x in s.local_date]
    s = s.set_index(["unit_id", "local_date"])
    e = pd.read_parquet(d / "episodes.parquet")
    meta = json.loads((d / "scores_meta.json").read_text(encoding="utf-8"))
    return s, e, meta


def _unflatten(B: pd.DataFrame) -> pd.DataFrame:
    """B_raw as written by run_ap2 ('T_sup_03') back to columns (channel, hour)."""
    B = B.copy()
    B.columns = pd.MultiIndex.from_tuples([(c.rsplit("_", 1)[0], int(c.rsplit("_", 1)[1])) for c in B.columns])
    return B


def check_inputs(scores_dir: Path, meta: dict, ap2_meta: dict, P: dict) -> None:
    """Stops on the 56-day appendix scores as main input, and on an AP2 output other than the one scored."""
    W = int(P["scaling"]["window"]["days"])
    if (any(s in scores_dir.name for s in ("_daytype", "_wholewin")) or meta.get("reference", "d29") != "d29"):
        raise SystemExit("AP5 runs on the main scores only; an RQ1 reference branch (_daytype, _wholewin) is read as "
                         "RQ1 rows through branch_dirs, never as the main input.")
    if "_cleanoff" in scores_dir.name or meta.get("cleaning", "on") != "on":
        raise SystemExit("AP5 runs on the main scores only; the RQ1 cleaning-off branch (_cleanoff) is read as RQ1 "
                         "rows through cleaning_off_dirs, never as the main input.")
    if "_w56" in scores_dir.name or meta.get("sensitivity_run") or int(meta.get("window_days", W)) != W:
        raise SystemExit("AP5 runs on the main scores only; the 56-day window (_w56) is read as the RQ1 appendix "
                         "column, never as the main input.")
    if ap2_meta.get("prereg_sha256") != meta.get("ahu_prereg_sha256", meta.get("prereg_sha256")):
        raise SystemExit("The AP2 output was built with another preregistration file than the scores: rerun "
                         "run_ap2.py and run_scores.py, or point --ap2-dir to the AP2 output that was scored.")
    if meta.get("class") == "heating_loop" and ap2_meta.get("prereg_heating_sha256") != meta.get("prereg_sha256"):
        raise SystemExit("The heating AP2 output was built with another heating preregistration file than the "
                         "scores.")


def read_branch(scores_dir: Path, ap2_dir: Path, name: str, main_meta: dict, index: pd.MultiIndex,
                gap_adjacent: pd.Series | None, main_eligible: np.ndarray):
    """One RQ1 reference branch: its scores and episodes, checked against the main run (same AHU preregistration
    file, same unit-days), with the main gap_adjacent flag and the branch's own floor_any_A / _B joined."""
    s, e, meta = _read_scores(scores_dir)
    if meta.get("reference") != name:
        raise SystemExit(f"{scores_dir.name} holds reference {meta.get('reference')!r}, not {name!r}.")
    if meta.get("ahu_prereg_sha256") != main_meta.get("ahu_prereg_sha256"):
        raise SystemExit(f"The {name} branch was scored with another preregistration file than the main run: rerun "
                         f"run_ap2.py and run_scores.py with --reference {name}.")
    if len(s) != len(index) or not s.index.isin(index).all():
        raise SystemExit(f"The {name} branch holds other unit-days than the main run: wrong folder?")
    s = s.reindex(index)
    if s["eligible"].isna().any():
        raise SystemExit(f"The {name} branch holds other unit-days than the main run: wrong folder?")
    if not (s["eligible"].astype(bool).to_numpy() == main_eligible).all():
        raise SystemExit(f"The {name} branch has another eligible set than the main run (C-12 keeps the D-29 flags): "
                         "built on another AP2 version?")
    if gap_adjacent is not None:
        s["gap_adjacent"] = gap_adjacent
    if (ap2_dir / "floor_hits.parquet").exists():
        fh = load_ap2(ap2_dir, ("floor_hits",))["floor_hits"]
        s = s.join(fh[["floor_any_A", "floor_any_B"]].astype(bool))
    return s, e


def read_cleaning_off(scores_dir: Path, ap2_dir: Path, main_meta: dict):
    """The cleaning-off branch: its scores and episodes (own unit-days) with its own gap_adjacent and floor_any_A /
    _B joined, and its AP2 meta; checked against the main run's AHU preregistration file. Its Isolation Forest
    columns are aligned to the main run by representation (C-13: A with A, B with B)."""
    s, e, meta = _read_scores(scores_dir)
    s, e = C.align_by_representation(s, e, meta["representation"], main_meta["representation"])
    if meta.get("cleaning") != "off":
        raise SystemExit(f"{scores_dir.name} is not the cleaning-off branch (scores_meta cleaning != off).")
    if meta.get("ahu_prereg_sha256") != main_meta.get("ahu_prereg_sha256"):
        raise SystemExit("The cleaning-off branch was scored with another preregistration file than the main run: "
                         "rerun run_ap2.py and run_scores.py with --cleaning-off.")
    R = load_ap2(ap2_dir, ("floor_hits",) if (ap2_dir / "floor_hits.parquet").exists() else ())
    s = s.reindex(R["flags"].index)
    if s["eligible"].isna().any():
        raise SystemExit("scores_cleanoff and ap2_cleanoff hold different unit-days: wrong folder?")
    if "gap_adjacent" in R["flags"]:
        s["gap_adjacent"] = R["flags"]["gap_adjacent"].astype(bool)
    if "floor_hits" in R:
        s = s.join(R["floor_hits"][["floor_any_A", "floor_any_B"]].astype(bool))
    return s, e, R["meta"]


def main(scores_dir: Path, ap2_dir: Path, ctx_path: Path, report_dir: Path, P: dict, run_name: str,
         w56_dir: Path | None = None, argv=(), events_path: Path | None = None, tz: str | None = None,
         first_heating_day: dict | None = None, branch_dirs: dict | None = None,
         cleaning_off_dirs: tuple | None = None) -> dict:
    """ctx_path: AP1 context_day.parquet; events_path: AP1 events.parquet (default: next to ctx_path);
    first_heating_day: site -> date for the RQ1 regime-switch share (C-11; default: the heating file's
    measures.first_heating_day); branch_dirs: RQ1 reference branch -> (scores dir, AP2 dir); a branch whose
    scores.parquet does not exist is left out; cleaning_off_dirs: (scores dir, AP2 dir) of the cleaning-off branch,
    left out the same way."""
    t0 = time.time()
    s, eps, meta = _read_scores(scores_dir)
    extra = ("A_raw", "B_raw", "fan_off") + (("floor_hits",) if (ap2_dir / "floor_hits.parquet").exists() else ())
    R = load_ap2(ap2_dir, extra)
    check_inputs(scores_dir, meta, R["meta"], P)
    cls = meta.get("class", "ahu")
    fl = R["flags"]
    s = s.reindex(fl.index)
    if s["eligible"].isna().any():
        raise SystemExit("scores.parquet and the AP2 flags hold different unit-days: wrong AP2 folder?")
    if "gap_adjacent" in fl:
        s["gap_adjacent"] = fl["gap_adjacent"].astype(bool)
    if "floor_hits" in R:
        s = s.join(R["floor_hits"][["floor_any_A", "floor_any_B"]].astype(bool))
    iou_min = float(P["selection"]["episode"]["match_iou_min"])
    cmp = P["comparison"]

    # AP5.2-AP5.5
    agree = C.agreement_table(s, eps, C.METHODS, iou_min)
    rep = meta["representation"]
    fit = ~fl["no_reference"].to_numpy(dtype=bool)
    el = s["eligible"].to_numpy(dtype=bool)
    stab = []
    for m in ALL:
        X = scores.matrices(R, scores.method_representation(m, rep))[fit]
        stored = s[m].to_numpy(dtype=float)[fit] if m in ("iforest", "iforest_other", "kmeans") else None
        stab.append(C.stability(X, fl.index, fit, el, m, P, k=meta.get("k"), stored=stored))
    stab = pd.DataFrame(stab).set_index("method")
    cons = C.consensus(s, C.METHODS, int(cmp["consensus_min_methods"]))
    kinds = C.kinds_table(s, eps, ALL)

    # AP5.6
    ctx = pd.read_parquet(ctx_path)
    sd = {m: C.site_days(s, ctx, m) for m in ALL}
    large = float(cmp["context"]["cliffs_delta_large"])
    ctab = {m: C.context_table(sd[m], large) for m in ALL}
    cal = pd.DataFrame.from_dict({m: C.calendar_shares(sd[m]) for m in ALL}, orient="index").rename_axis("method")
    monthly = C.monthly_counts(sd)
    # AP5.7 (D-65, descriptive)
    events_path = events_path or Path(ctx_path).parent / "events.parquet"
    evt = None
    if Path(events_path).exists():
        if tz is None:
            from kimbo_ba.config import TZ as tz
        days = C.event_days(pd.read_parquet(events_path), tz, max(C._dates(s)))
        evt = C.events_table(s, days, ALL)
    # C-14 / D-71 check (descriptive): candidates 2-7 days after an outage of their unit (AP1 unit_day gap_adjacent)
    ud_path = Path(ctx_path).parent / "unit_day.parquet"
    aft = None
    if ud_path.exists():
        ud = pd.read_parquet(ud_path, columns=["unit_id", "local_date", "gap_adjacent"])
        aft = C.after_outage_table(s, ud[ud.unit_id.isin(fl.index.get_level_values(0))], ALL)
        above = (meta.get("not_eligible_if") or {}).get("gap_adjacent", {}).get("at_or_above_cut", {})
        aft.insert(0, "gap_adjacent_removed_at_or_above_cut", [above.get(m) for m in aft.index])
    track = pd.DataFrame.from_dict({m: {"site_months": len(t), "tracks_context": int(t.tracks_context.sum()),
                                        "site_months_without_flag": int((t.flagged == 0).sum())}
                                    for m, t in ctab.items()}, orient="index")

    # RQ1 (AHU only)
    rq1 = ari = win = ref = off = None
    if cls in P.get("rq1", {}).get("classes", ["ahu"]):
        reps = {m: scores.method_representation(m, rep) for m in ("iforest", "iforest_other")}
        if first_heating_day is None:
            first_heating_day = prereg.load(prereg.PATH_HEATING)["measures"]["first_heating_day"]
        rq1 = C.rq1_table(s, eps, ("iforest", "iforest_other"), iou_min, reps, first_heating_day, 14)
        ap2 = {**R, "B_raw": _unflatten(R["B_raw"]),
               "fan_off": R["fan_off"].rename(columns=lambda c: int(c))}
        ari = C.ari_table(ap2, P)
        if w56_dir is not None and (w56_dir / "scores.parquet").exists():
            s56, e56, _ = _read_scores(w56_dir)
            win = C.window_jaccard(s, eps, s56, e56, ("iforest", "iforest_other"), iou_min)
        found = {name: read_branch(b_scores, b_ap2, name, meta, fl.index, s.get("gap_adjacent"), el)
                 for name, (b_scores, b_ap2) in (branch_dirs or {}).items()
                 if (Path(b_scores) / "scores.parquet").exists()}
        if found:
            ref = C.reference_branch_table(s, eps, found, ("iforest", "iforest_other"), iou_min, reps,
                                           first_heating_day, 14)
        if cleaning_off_dirs is not None and (Path(cleaning_off_dirs[0]) / "scores.parquet").exists():
            so, eo, ao = read_cleaning_off(*cleaning_off_dirs, meta)
            mn = s.join(fl[["partial"]].astype(bool)) if "partial" in fl and "partial" not in s else s
            off = C.cleaning_off_table(mn, eps, so, eo, ("iforest", "iforest_other"), iou_min, reps,
                                       first_heating_day, 14, R["meta"].get("counts"), ao.get("counts"))
            off["default_representation_off"] = ao.get("default_representation")   # Q4 of the cleaning-off run

    report_dir.mkdir(parents=True, exist_ok=True)
    tables = {"agreement": agree.reset_index().to_dict("records"), "stability": stab.reset_index().to_dict("records"),
              "consensus": cons, "kinds": kinds.reset_index().to_dict("records"),
              "calendar": cal.reset_index().to_dict("records"), "monthly": monthly.reset_index().to_dict("records"),
              "context": {m: t.reset_index().to_dict("records") for m, t in ctab.items()},
              "context_summary": track.reset_index().to_dict("records"),
              "rq1": None if rq1 is None else rq1.reset_index().to_dict("records"),
              "ari": None if ari is None else ari.reset_index().to_dict("records"),
              "window_56": None if win is None else win.reset_index().to_dict("records"),
              "reference_branches": None if ref is None else ref.reset_index().to_dict("records"),
              "cleaning_off": None if off is None else off.reset_index().to_dict("records"),
              "events": None if evt is None else evt.reset_index().to_dict("records"),
              "after_outage": None if aft is None else aft.reset_index().to_dict("records")}
    (report_dir / "ap5_tables.json").write_text(json.dumps(tables, indent=2, default=_json), encoding="utf-8")
    text = report(cls, run_name, meta, agree, stab, cons, kinds, cal, monthly, ctab, track, rq1, ari, win, P, evt, ref, off,
                  aft)
    (report_dir / "AP5_report.md").write_text(text, encoding="utf-8")
    rec = runrecord.build(run_name, list(argv), [str(scores_dir), str(ap2_dir), str(ctx_path)],
                          {"seconds": round(time.time() - t0), "step": f"ap5_{cls}",
                           "prereg_commit": meta.get("prereg_commit"), "prereg_sha256": meta.get("prereg_sha256"),
                           "review_sha256": meta.get("review_sha256")})
    runrecord.write(rec, report_dir / "run_record.json")
    return {"agreement": agree, "stability": stab, "consensus": cons, "kinds": kinds, "calendar": cal,
            "monthly": monthly, "context": ctab, "rq1": rq1, "ari": ari, "window_56": win, "events": evt,
            "reference_branches": ref, "cleaning_off": off, "after_outage": aft}


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def report(cls, run_name, meta, agree, stab, cons, kinds, cal, monthly, ctab, track, rq1, ari, win, P,
           evt=None, ref=None, off=None, aft=None) -> str:
    n_el = meta["n_eligible"]
    L = [f"# AP5 comparison report — class `{cls}`, run `{run_name}`\n",
         f"Scores of pre-registration commit `{str(meta.get('prereg_commit'))[:10]}`; default representation "
         f"**{meta['representation']}**; eligible unit-days {n_el}; N_stat per method from run_scores.py. "
         "Aggregates only: no unit id, no unit-day, no date. No p-values (D-38); every reference below is "
         "descriptive.\n",
         "## 1. AP5.2 — agreement and overlap\n",
         "Spearman ρ on the eligible days: overall, and the mean of the within-unit ρ (units with ≥ 3 eligible days "
         "on which both scores vary). Jaccard of the top-N_stat lists by day and by episode (J_E = M / (E_A + E_B − "
         "M), M = one-to-one matches with IoU ≥ 0.5). `expected_overlap_days` = Σ_u a_u·b_u / n_u (two independent "
         "lists), `expected_jaccard_day` the Jaccard it implies. `null_jaccard_day_*`: method A's scores shifted "
         "within each unit by whole weeks (circular, calendar padded to whole weeks), top-N again, Jaccard with "
         "B's list, over all shifts.\n",
         md(agree.drop(columns=["episodes_a", "episodes_b"])), "",
         "## 2. AP5.3 — stability\n",
         "Jaccard between the top-N lists of every pair of seeds (k-means, Isolation Forest) or of MinPts values "
         "(LOF). 'stable' = median ≥ 0.8, a declared convention (two sets of equal size: about 89 % shared), not a "
         "statistical result. HBOS has no seed. `max_abs_diff_to_stored`: median over the rebuilt seeds minus the "
         "stored score (0 = the same AP2 output and settings).\n",
         md(stab), "",
         f"k-means uses n_init = {P['clustering']['n_init']} restarts per seed, so its seed-to-seed stability is high "
         "almost by construction; the text says so.\n",
         "## 3. AP5.4 — consensus label\n",
         f"Days flagged by ≥ {cons['min_methods']} of the four methods: **{cons['consensus_days']}** "
         f"({cons['consensus_units']} units). This is a consensus label, not ground truth: the four methods share "
         "the preprocessing and are not four independent votes [7].\n",
         "Eligible days by number of methods that flag them: "
         + ", ".join(f"{j}: {n}" for j, n in cons["days_by_methods"].items()) + ".\n",
         f"Tie sensitivity at the cut: {cons['consensus_days_lower']} consensus days if days tied at a method's cut "
         f"score are left out, {cons['consensus_days_upper']} if they are all taken in. Eligible days at the cut "
         "score per method: " + ", ".join(f"{m} {n}" for m, n in cons["tied_at_cut"].items()) + ".\n",
         "Consensus days per site: " + (", ".join(f"{k} {v}" for k, v in cons["per_site"].items()) or "none") + "\n",
         "## 4. AP5.5 — kinds of anomaly\n",
         "Each candidate day is single, run (same unit flagged on the calendar day before or after) or site-wide "
         "(≥ 2 flagged units and ≥ 50 % of the site's units with an eligible day that day); exclusive, in the order "
         "site-wide > run > single. Episodes: site-wide if one of its days is, else run if ≥ 2 days.\n",
         md(kinds), "",
         "## 5. AP5.6 — weather and calendar\n",
         "Unit = site and calendar day with ≥ 1 eligible unit-day; flagged = ≥ 1 candidate unit-day of the method. "
         f"Cliff's δ (flagged vs other) within site and month; 'tracks context' when |δ| ≥ "
         f"{P['comparison']['context']['cliffs_delta_large']} for at least one of the four temperature statistics "
         "(daily mean, daily minimum, and each minus the mean of the site's 28 days before). A δ from 1 or 2 "
         "flagged days is ±1 easily: read it with the n next to it.\n",
         "Site-months labelled per method:\n", md(track.rename_axis("method")), "",
         "Weekend, public holiday and possible regional holiday among flagged and other site-days:\n",
         md(cal), "",
         "Flagged site-days per month (did the trailing window stop the flags from piling up in the season "
         "change?):\n", md(monthly), ""]
    for m, t in ctab.items():
        L += [f"<details><summary>Cliff's δ per site and month — {m}</summary>\n", md(t), "\n</details>\n"]
    L += ["The share of top-N unit-days with the fan running outside the current operating schedule is dropped "
          "(D-64: only the current schedules exist, context only).\n",
          "## 6. AP5.7 — events (descriptive)\n",
          "Share of candidate unit-days with an AP1 event (fault, alarm, maintenance channel) touching that local day, "
          "against the other eligible unit-days, per event category. Events are not labels; AHU channels only "
          "(D-65).\n"]
    L += [md(evt), ""] if evt is not None else ["No `events.parquet` in the AP1 folder: not computed.\n"]
    lo, hi = C.AFTER_OUTAGE_DAYS
    L += ["### Candidates shortly after a data outage (C-14 / D-71 check, descriptive)\n",
          "Since D-71 a `gap_adjacent` day (the day before, the days of and the day after a gap of >= 6 h in a "
          "required channel of the unit) is never eligible. `gap_adjacent_removed_at_or_above_cut`: such days that "
          "score at or above the method's cut (scores report; about what the rule kept out of the list). "
          f"`candidates_{lo}_{hi}_days_after`: candidates {lo}-{hi} days after the last day an outage of their unit "
          "touches (the rule does not reach them; e.g. restarts), per day in `day_k`, read against `base_rate`, the "
          "share of all eligible days in the same span. A share well above the base rate means the outages still "
          "shape the list. A gap at the unit's first AP1 day (export start) does not count as an outage.\n"]
    L += [md(aft), ""] if aft is not None else ["No `unit_day.parquet` in the AP1 folder: not computed.\n"]
    if rq1 is not None:
        L += ["## 7. RQ1 — representation A vs B, global z (AHU, Isolation Forest)\n",
              "Isolation Forest on the default representation (`iforest`) and on the other one (`iforest_other`). "
              "`floor_share`: share of candidates whose scale sat at the floor in at least one used value of the "
              "method's representation (AP2 `floor_hits`; NaN if the AP2 output predates it: rerun run_ap2.py). "
              "`share_14d_after_regime_switch` (C-11): share of candidates 0–13 days after the site's first heating "
              "day (provider dates in `preregistration_heating.yaml` measures.first_heating_day; H-8 lag rule), "
              "read against `base_rate_14d_after_regime_switch`, the share of all eligible days in that span. "
              "`gap_adjacent_share` is 0 by construction since D-71 (C-14): a gap_adjacent day is never eligible; "
              "the scores report gives how many such days score at or above each cut.\n",
              md(rq1), "",
              "Device-identity leakage (AP2.8 item 3): ARI between k-means with k = number of units and the unit "
              "label, on the matrices the methods scored (per-unit trailing scaling) and after a global z-score "
              "(same clip and fill; B with its own PCA). Global z is used for this ARI only, never for a list.\n",
              md(ari), ""]
        if win is not None:
            L += ["Appendix column, window 56 days (Isolation Forest only): main list vs the 56-day list.\n",
                  md(win), ""]
        else:
            L += ["Appendix column, window 56 days: no `scores_w56` output found; run `python run_scores.py "
                  "--window 56` (after `python run_ap2.py --window 56`) and rerun this script.\n"]
        L += ["### Reference branches (AP2.8 item 2, C-12)\n",
              "Each branch is a full AP2 run in which only the reference of the scaling changes: `daytype_centre` "
              "(centre from the same day type, weekend or holiday vs working day, when >= 4 such days in the window "
              "have a value; pooled D-29 scale) and `whole_window_per_unit` (centre and scale from all valid days of "
              "the unit). Flags, eligible set and N_stat are those of D-29, so the lists have the main size. Isolation "
              "Forest only; `d29` rows = the main lists (Jaccard 1 by definition). Secondary RQ1 rows, descriptive "
              "only; `floor_share` from the branch's own AP2 `floor_hits`.\n"]
        if ref is not None:
            L += [md(ref), ""]
        else:
            L += ["No reference branch output found; run `python run_ap2.py --reference daytype_centre` and "
                  "`python run_scores.py --reference daytype_centre` (the same with whole_window_per_unit) and rerun "
                  "this script.\n"]
        L += ["### Cleaning-off branch (AP2.8 item 5, C-13)\n",
              "AP1 run once more with the sentinel rule, the plausible ranges and the Hampel filter off for the unit "
              "series (everything else unchanged), then AP2 (D-29) and Isolation Forest on both representations. The "
              "two runs hold different unit-days: `jaccard_day_on_eligible_in_both` compares the lists on the days "
              "eligible in both runs; `off_share_*`: share of the cleaning-off candidates on days the MAIN run flags "
              "partial or gap_adjacent, or does not hold as eligible (invalid in AP1, dropped in AP2, warm-up, and "
              "since D-71 gap_adjacent: so `off_share_on_main_gap_adjacent` is part of `off_share_not_eligible_in_main`). "
              "The other measures describe the cleaning-off list itself. Secondary RQ1 rows, descriptive only.\n"]
        if off is not None:
            L += [md(off), ""]
        else:
            L += ["No cleaning-off output found; run `python run_ap1.py --run <run> --cleaning-off`, then "
                  "`python run_ap2.py --cleaning-off` and `python run_scores.py --cleaning-off`, and rerun this "
                  "script.\n"]
    L += ["## 8. What to send back\n", "This report as it is (aggregates only).\n"]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="student")
    ap.add_argument("--class", dest="cls", choices=prereg.CLASSES, default="ahu")
    a = ap.parse_args()
    from kimbo_ba.config import run_config, REPORTS
    P = prereg.load_class(a.cls)
    suffix = "_heating" if a.cls == "heating_loop" else ""
    RUN = run_config(a.run)
    work = RUN["work"]
    if not (work / f"scores{suffix}" / "scores.parquet").exists():
        raise SystemExit(f"No scores yet in {work / f'scores{suffix}'}: run run_scores.py first.")
    branches = {name: (work / f"scores{suffix}{suf}", work / f"ap2{suffix}{suf}")
                for name, suf in REFERENCE_SUFFIX.items() if name != "d29"}
    main(work / f"scores{suffix}", work / f"ap2{suffix}", work / "ap1" / "context_day.parquet",
         REPORTS / f"ap5_{a.run}{suffix}", P, a.run, w56_dir=work / f"scores{suffix}_w56", argv=sys.argv[1:],
         branch_dirs=branches if a.cls == "ahu" else None,
         cleaning_off_dirs=(work / "scores_cleanoff", work / "ap2_cleanoff") if a.cls == "ahu" else None)
    print("report:", REPORTS / f"ap5_{a.run}{suffix}" / "AP5_report.md")
