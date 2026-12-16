"""AP3/AP4: score the AHU unit-days with k-means + uCBLOF, Isolation Forest, LOF and HBOS (default
representation by Q4), Isolation Forest on the other representation (RQ1), and mark the top-N candidates.

Usage:  python run_scores.py [--run student] [--window 28|56] [--class ahu|heating_loop]
Refuses to run unless config/preregistration.yaml is locked, committed and unchanged since its lock commit (no
candidate list before the lock), and unless ap2_meta.json carries the sha256 of that locked file (rerun run_ap2.py
after the lock). --class heating_loop (D-44, two-stage lock) also needs config/preregistration_heating.yaml locked
and committed, and its sha256 in ap2_meta.json; it reads <work>/ap2_heating and writes scores_heating.
Every class also needs config/preregistration_review.yaml (review presentation, locked after the meeting of 16.12)
locked, committed and unchanged since its lock commit; a missing review file stops the run. The hashes of the
files used, the review file's included, go into scores_meta.json and run_record.json.
--window 56 (appendix sensitivity): Isolation Forest only, on both representations; never the main lists.
--reference daytype_centre | whole_window_per_unit (RQ1 reference branches, C-12, D-69): the same, on the AP2 output
of run_ap2.py --reference.
Reads   <work>/ap2[_w56|_daytype|_wholewin]/ (run_ap2.py)
Writes  <work>/scores[_w56|_daytype|_wholewin]/scores.parquet, episodes.parquet, scores_meta.json (confidential)
        <reports>/scores_<run>[_w56|_daytype|_wholewin]/SCORES_report.md + run_record.json (aggregates only)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba import prereg, runrecord, scores   # noqa: E402
from kimbo_ba.select import episodes, top_n_size, rank_in_method   # noqa: E402
from kimbo_ba.scaling import REFERENCE_SUFFIX   # noqa: E402
from run_ap2 import md                           # noqa: E402

# Interface contract with the review package (coordinator 11.12, advisor finding 2); paths are per class
# (<work>/scores, <work>/scores_heating). scores.parquet: these columns first, then one score column per method
# (plus sensitivity columns) and cand_<method>. scores_meta.json: class, prereg_file, prereg_commit,
# prereg_sha256 (of prereg_file), review_sha256 (of the review file at scoring time), and more.
SCORE_HEAD = ["unit_id", "local_date", "class", "site", "eligible"]
EPISODE_COLUMNS = ["unit_id", "class", "method", "start", "end", "n_days", "score", "peak_date", "rank_in_method"]

def load_ap2(ap2_dir: Path, extra=()) -> dict:
    """The parts of the AP2 output that scoring needs, with the (unit_id, local_date) index restored. extra: more
    matrices by name (heating: B_final for the clipped-candidate share, H-11)."""
    def read(name):
        df = pd.read_parquet(ap2_dir / f"{name}.parquet")
        df["local_date"] = [pd.Timestamp(d).date() for d in df.local_date]
        return df.set_index(["unit_id", "local_date"])
    meta = json.loads((ap2_dir / "ap2_meta.json").read_text(encoding="utf-8"))
    return {"A_final": read("A_final"), "B_pca": read("B_pca"), "flags": read("flags"), "meta": meta,
            **{name: read(name) for name in extra}}


def jaccard(a: pd.Series, b: pd.Series) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def main(ap2_dir: Path, out_dir: Path, report_dir: Path, P: dict, run_name: str, prereg_commit: str, argv=(),
         prereg_path: Path = prereg.PATH, cls: str = "ahu", heating_path: Path = prereg.PATH_HEATING,
         review_path: Path = prereg.PATH_REVIEW, review_commit: str | None = None, lock_commits: dict | None = None):
    t0 = time.time()
    R = load_ap2(ap2_dir, ("B_final",) if cls == "heating_loop" else ())
    h_sha = prereg.file_sha256(heating_path) if Path(heating_path).exists() else None
    prereg.check_ap2_class(R["meta"], cls, prereg.file_sha256(prereg_path), h_sha)  # stops before anything is written
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    s, meta = scores.run(R, P)
    ALL = meta["methods"]
    eps = []
    for m in ALL:
        c = s[s[f"cand_{m}"]].reset_index()[["unit_id", "local_date", m]].rename(columns={m: "score"})
        eps.append(episodes(c).assign(method=m))
    eps = pd.concat(eps, ignore_index=True)
    eps["class"] = cls
    eps["rank_in_method"] = rank_in_method(eps)
    eps = eps[EPISODE_COLUMNS]
    season = None
    if cls == "heating_loop":                       # H-10..H-12: season-start reporting (descriptive)
        season = season_start(s, R, P, ALL, meta["representation"])
        if not meta["sensitivity_run"]:             # appendix file; never read by run_package
            season["masks"].reset_index().to_parquet(out_dir / "appendix_season_start.parquet", index=False)
        meta["season_start"] = {"base_rate_eligible_days": season["base_overall"],
                                "per_method": season["table"].to_dict(orient="index"),
                                "sensitivity_appendix": season["sens"].to_dict(orient="index")}
    out = s.reset_index()
    out.insert(2, "class", cls)
    out = out[SCORE_HEAD + [c for c in out.columns if c not in SCORE_HEAD]]
    out.to_parquet(out_dir / "scores.parquet", index=False)
    eps.to_parquet(out_dir / "episodes.parquet", index=False)
    ahu_sha = prereg.file_sha256(prereg_path)
    hashes = {"class": cls, "prereg_file": prereg.REL[cls],                     # interface contract with the review package
              "prereg_sha256": h_sha if cls == "heating_loop" else ahu_sha,
              "ahu_prereg_sha256": ahu_sha,
              "review_sha256": prereg.file_sha256(review_path) if Path(review_path).exists() else None,
              "review_commit": review_commit,
              "lock_commits": lock_commits}   # first commit with status locked, per file (cited in the thesis)
    meta.update({"prereg_commit": prereg_commit, **hashes, "seconds": round(time.time() - t0)})
    (out_dir / "scores_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    n_el = meta["n_eligible"]
    cnt = pd.DataFrame({m: {"candidates": int(s[f"cand_{m}"].sum()),
                            "episodes": int((eps.method == m).sum()),
                            "units_with_candidates": int(s[s[f"cand_{m}"]].index.get_level_values(0).nunique()),
                            "max_candidates_one_unit": int(s[s[f"cand_{m}"]].groupby(level=0).size().max())
                            if s[f"cand_{m}"].any() else 0} for m in ALL}).T
    per_site = pd.DataFrame({m: s[s[f"cand_{m}"]].groupby("site").size() for m in ALL}).fillna(0).astype(int)
    jac = pd.DataFrame({a: {b: jaccard(s[f"cand_{a}"], s[f"cand_{b}"]) for b in ALL} for a in ALL})
    rho = s.loc[s.eligible, ALL].corr(method="spearman")
    sens = meta["sensitivity_run"]
    branch = meta.get("reference", "d29") != "d29"
    off = meta.get("cleaning", "on") != "on"
    label = ("cleaning-off branch" if off else f"reference branch `{meta['reference']}`" if branch
             else f"window {meta['window_days']} days")
    L = [f"# Scores report — class `{cls}`, run `{run_name}`" + (f" — {label}, sensitivity run" if sens else "") + "\n"]
    if sens:
        what = ("RQ1 cleaning-off branch: AP1 with sentinel, plausible ranges and Hampel off (C-13)" if off else
                f"RQ1 reference branch `{meta['reference']}` instead of D-29 (C-12)" if branch else
                f"Window {meta['window_days']} days instead of {P['scaling']['window']['days']}")
        L.append(f"**Sensitivity run, appendix only.** {what}: Isolation Forest only, on both representations. "
                 "These lists never replace the main candidate lists and never go into the review package.\n")
    L += [f"Pre-registration commit `{prereg_commit[:10]}`. Default representation **{meta['representation']}**; "
          f"`iforest_other` = Isolation Forest on representation {meta['other_representation']} (RQ1). "
          "Aggregates only; the candidate list stays in scores.parquet on K: and goes into the review package.\n",
          f"Unit-days in the AP2 output: {meta['n_rows']}; left out of every fit and score because they have no "
          f"reference (`no_reference`, all 0 after filling): **{meta['n_no_reference_excluded']}**; scored: "
          f"{meta['n_fitted']}; eligible: {n_el}; N_stat = max(5, ⌊0.05·n + 0.5⌋) = **{top_n_size(n_el)}** per "
          "method.\n",
          *[f"Not eligible because of `{f}` (selection.not_eligible_if, C-14, D-71; scored, never a candidate): "
            f"**{v['removed']}** unit-days; of them at or above each method's cut score (they rank among the top-N "
            f"scores, about what the rule kept out of the list; descriptive only): "
            + ", ".join(f"{k} {n}" for k, n in v["at_or_above_cut"].items()) + ".\n"
            for f, v in meta.get("not_eligible_if", {}).items()],
          "Unit-days and eligible days per site (fits, N_stat and top-N are per class: only this class's days):\n",
          md(s.groupby("site").agg(units=("eligible", lambda x: x.index.get_level_values(0).nunique()),
                                   unit_days=("eligible", "size"), eligible=("eligible", "sum"))) + "\n"]
    if cls == "heating_loop":
        L += heating_section(R["meta"], P, season, sens)
    if not sens:
        L += main_sections(meta, P)
    L += ["## 4. Candidates and episodes per method\n", md(cnt.rename_axis("method")),
          "\nCandidates per site:\n", md(per_site),
          "\n## 5. Overlap (AP5.2, preview)\n", "Jaccard of the top-N sets (days):\n", md(jac.rename_axis("method")),
          "\nSpearman ρ between the scores (eligible days):\n", md(rho.rename_axis("method")),
          "\n## 6. What to send back\n", "This report as it is (counts and overlap only).\n"]
    (report_dir / "SCORES_report.md").write_text("\n".join(L), encoding="utf-8")
    rec = runrecord.build(run_name, list(argv), [str(ap2_dir)], {"seconds": round(time.time() - t0),
                                                                 "step": "scores", "prereg_commit": prereg_commit,
                                                                 **hashes})
    runrecord.write(rec, out_dir / "run_record.json", report_dir / "run_record.json")
    return s, eps, meta


def season_start(s: pd.DataFrame, R: dict, P: dict, methods: list, rep: str) -> dict:
    """Heating season-start measures (H-8, H-10..H-12): per method the candidate share within days 0..13 after the
    site's first heating day next to the base rate of eligible days in that span, the share of candidates with a
    clipped value in the method's own representation, and the descriptive top-N without days 0..13."""
    M = P["heating"]["measures"]
    first, days = M["first_heating_day"], M["share_within_14d_of_first_heating_day"]["days"]
    clip = P["scaling"]["clip"]
    mats = {"A": R["A_final"], "B": R["B_final"]}
    base = scores.base_rate_within_days(s, first, days)
    el = s["eligible"].to_numpy(dtype=bool)
    rows = {}
    for m in methods:
        r = scores.method_representation(m, rep)
        rows[m] = {"share_within_14d_of_first_heating_day": scores.share_within_days(s, m, first, days),
                   "base_rate_eligible_days": base["overall"], "representation": r,
                   "clipped_candidate_share": scores.clipped_candidate_share(s, m, mats[r], clip),
                   "clipped_share_eligible_days": scores.clipped_share(s, el, mats[r], clip)}
    sens, masks = scores.season_start_sensitivity(s, [m for m in methods if m in scores.METHODS], first, days)
    return {"table": pd.DataFrame(rows).T, "sens": sens, "base_overall": base["overall"],
            "base_per_site": base["per_site"], "masks": masks, "first": first, "days": days, "clip": clip}


def heating_section(ap2_meta: dict, P: dict, season: dict, sens_run: bool = False) -> list:
    """Heating class only (D-44): circuit rule, the meter-only limitation and the season-start measures (H-8,
    H-10..H-12)."""
    cr = ap2_meta.get("circuit_rule", {})
    first, days, T = season["first"], season["days"], season["table"]
    base = {"per_site": season["base_per_site"]}
    share = T[["share_within_14d_of_first_heating_day", "base_rate_eligible_days"]]
    clipped = T[["representation", "clipped_candidate_share", "clipped_share_eligible_days"]]
    tail = ["### Candidates with a clipped value (H-11)\n",
            f"Share of each method's candidate days with at least one value at the clip (|x| = {season['clip']}) in "
            "the clipped matrix the method scored (B: the 48 scaled hourly values of B_final, before PCA; A: the kept "
            "descriptors of A_final, after Q5), next to the same share over all eligible days. Many clipped "
            "candidates mean the top of the list is ordered by how many values saturate:\n",
            md(clipped.rename_axis("method")) + "\n"]
    if not sens_run and len(season["sens"]):
        tail += [f"### Sensitivity without days 0–{days - 1} after the first heating day (H-12) — appendix only\n",
                 "**Descriptive sensitivity, appendix only.** Same scores, no refit, only a new selection: per method "
                 f"(the four main methods) the top-N over the eligible days without days 0–{days - 1} after the "
                 "site's first heating day, N = N_stat over those days, same tie rule. `jaccard_main`: main list vs "
                 "this list; `jaccard_main_outside_span`: the main list without its in-span days vs this list. It "
                 "never replaces the main list and never goes into the review package (file "
                 "`appendix_season_start.parquet`, which run_package.py never reads).\n",
                 md(season["sens"].rename_axis("method")) + "\n"]
    return ["## Heating loops (secondary class, descriptive verdict)\n",
            f"One unit per circuit (H-7): {cr.get('kept', '?')} loops scored, {cr.get('dropped', '?')} heat meters of "
            "a scored circuit dropped.\n",
            f"Limitation: meter-only plants kept: {cr.get('meter_only_plants', '?')} plants with "
            f"{cr.get('meter_only_plant_units', '?')} units; their meters may measure circuits of other plants, which "
            "the metadata cannot link, so one event may fill more than one top-N slot.\n",
            "Share of each method's candidate days within 0–13 days after the site's first heating day (provider "
            "dates: " + ", ".join(f"{k} {v}" for k, v in first.items()) + "). The trailing 28-day reference holds "
            "only summer days at the season start, so a high share is what this design can see (advisor 11.12):\n",
            md(share.rename_axis("method")) + "\n",
            "`base_rate_eligible_days`: share of all eligible heating days inside the same span, i.e. what a random "
            "pick of eligible days would give (the AP5 null idea). A method's share means something only against "
            "it; at a site whose eligible days start shortly before its first heating day the base rate is high. "
            "Base rate per site:\n",
            md(base["per_site"]) + "\n"] + tail


def main_sections(meta: dict, P: dict) -> list:
    """Report sections 1-3 of the main run: choice of k, rarity criterion over the seeds, AP4 checks."""
    ps = pd.DataFrame(meta["per_seed"])
    lo = meta["lof"]
    return ["## 1. AP3.1 — choice of k\n", md(pd.DataFrame(meta["votes"]), index=False),
            f"\nChosen k = **{meta['k']}** (S = silhouette, C = Calinski–Harabasz, D = Davies–Bouldin pick).\n",
            "## 2. AP3.2–AP3.3 — rarity criterion over the seeds\n",
            md(ps.groupby("condition").agg(seeds=("seed", "size"), small_members_min=("n_small_members", "min"),
                                            small_members_median=("n_small_members", "median"),
                                            small_members_max=("n_small_members", "max"))),
            f"\nCluster sizes at seed 0: {ps.sizes_sorted.iloc[0]}; large clusters b = {ps.b.iloc[0]}.\n",
            f"Each seed runs k-means with n_init = {P['clustering']['n_init']} restarts, so the seed-to-seed "
            "stability (AP3.3, AP5.3) is high almost by construction; the text says so.\n",
            "## 3. AP4 checks\n",
            f"- LOF: primary score on the {lo['unique_rows']} unique rows, mapped back ({lo['duplicate_rows']} rows "
            "identical to another row); per-row LOF (column `lof_per_row`, sensitivity) has "
            f"{lo['zero_distance_neighbours_per_row']} neighbour pairs at distance 0.",
            f"- HBOS (own) vs PyOD HBOS(n_bins=10): Spearman ρ = {meta['hbos_vs_pyod_spearman']:.3f}.\n"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="student")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--class", dest="cls", choices=prereg.CLASSES, default="ahu")
    ap.add_argument("--reference", choices=list(REFERENCE_SUFFIX), default="d29",
                    help="d29 (default) or an RQ1 reference branch (reads the AP2 output of run_ap2.py --reference)")
    ap.add_argument("--cleaning-off", action="store_true",
                    help="RQ1 cleaning-off branch (reads the AP2 output of run_ap2.py --cleaning-off)")
    a = ap.parse_args()
    commits = prereg.assert_scores_locked(a.cls)    # stops here before the locks (class file(s) + review file)
    commit = commits[a.cls]
    from kimbo_ba.config import run_config, REPORTS
    P = prereg.load_class(a.cls)
    W = a.window or P["scaling"]["window"]["days"]
    suffix = (("_heating" if a.cls == "heating_loop" else "") + ("" if W == P["scaling"]["window"]["days"] else f"_w{W}")
              + REFERENCE_SUFFIX[a.reference] + ("_cleanoff" if a.cleaning_off else ""))
    RUN = run_config(a.run)
    main(RUN["work"] / f"ap2{suffix}", RUN["work"] / f"scores{suffix}", REPORTS / f"scores_{a.run}{suffix}", P,
         a.run, commit, sys.argv[1:], cls=a.cls, review_commit=commits["review"],
         lock_commits=commits["lock_commits"])
    print("report:", REPORTS / f"scores_{a.run}{suffix}" / "SCORES_report.md")
