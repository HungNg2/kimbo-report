"""AP2 per class: daily descriptors (A) and hourly shape (B), trailing per-unit scaling (D-29), Q4, Q5, PCA.

Usage:  python run_ap2.py [--run student] [--window 28|56] [--class ahu|heating_loop]
                          [--reference d29|daytype_centre|whole_window_per_unit] [--cleaning-off]
Reads   <work>/ap1/{unit_ts, unit_day, unit_catalog}.parquet of the AP1 run (rerun AP1 first after the R-10 fix);
        --reference daytype_centre also <work>/ap1/context_day.parquet (weekend, nationwide holidays)
Writes  <work>/ap2[_heating][_w56|_daytype|_wholewin]/*.parquet + ap2_meta.json (confidential, stays on K:)
        <reports>/ap2_<run>[_heating][_w56|_daytype|_wholewin]/AP2_report.md + run_record.json (aggregates only)
--reference (AHU only, after the lock, like --window 56): an RQ1 reference branch (prereg rq1.reference_branches,
C-12, D-69); only the centre / scale of the scaling changes, flags stay those of D-29; run_scores.py scores it with
Isolation Forest only and run_ap5.py reads it as RQ1 rows. Never the main lists, never the package.
--cleaning-off (AHU only, D-29 only): the RQ1 cleaning-off branch (prereg rq1.cleaning_off, C-13, D-70); reads
<work>/ap1_cleaning_off of run_ap1.py --cleaning-off (it must hold cleaning_off.json) and writes ap2_cleanoff; scored
like the branches above.
Parameters: class ahu from config/preregistration.yaml; class heating_loop from config/preregistration_heating.yaml
merged into it (two-stage lock, D-44). Run this BEFORE the lock of the class: the report (floor share, clip share,
warm-up days, Q4, Q5; for heating also the circuit rule) is what the lock is decided on. No candidate list is
produced. Run it once more AFTER the lock: ap2_meta.json stores the sha256 of both pre-registration files, and
run_scores.py --class refuses AP2 output built with any other version of the files its class depends on.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba import ap2, prereg, runrecord   # noqa: E402
from kimbo_ba.config import TZ                 # noqa: E402
from kimbo_ba.scaling import REFERENCE_SUFFIX  # noqa: E402


def flat(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet needs flat string column names: ('T_sup', 3) -> 'T_sup_03'."""
    out = df.copy()
    out.columns = [f"{c[0]}_{int(c[1]):02d}" if isinstance(c, tuple) else str(c) for c in out.columns]
    return out.reset_index()


def md(df: pd.DataFrame, index=True, digits=3) -> str:
    d = df.reset_index() if index else df
    d = d.apply(lambda c: c.round(digits) if c.dtype.kind == "f" else c)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    return "\n".join([head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)])


def duplicate_rows(X: np.ndarray) -> int:
    return int(len(X) - len(np.unique(X, axis=0)))


def main(ap1_dir: Path, out_dir: Path, report_dir: Path, P: dict, window: int, run_name: str, argv=(),
         prereg_path: Path = prereg.PATH, cls: str = "ahu", heating_path: Path = prereg.PATH_HEATING,
         reference: str = "d29", cleaning_off: bool = False) -> dict:
    t0 = time.time()
    marker = ap1_dir / "cleaning_off.json"
    if cleaning_off and not marker.exists():
        raise SystemExit(f"{ap1_dir} is not the output of run_ap1.py --cleaning-off (no cleaning_off.json): run it "
                         "first, or leave out --cleaning-off for the main AP1 output.")
    if marker.exists() and not cleaning_off:
        raise SystemExit(f"{ap1_dir} is the RQ1 cleaning-off AP1 output: read it only with run_ap2.py --cleaning-off.")
    if cleaning_off and (reference != "d29" or window != P["scaling"]["window"]["days"] or cls != "ahu"):
        raise SystemExit("the cleaning-off branch runs for the AHU class with D-29 and the registered window only")
    ctx = None
    if reference == "daytype_centre":
        if not (ap1_dir / "context_day.parquet").exists():
            raise SystemExit(f"--reference daytype_centre needs the AP1 context_day.parquet in {ap1_dir} (weekend, "
                             "holidays): rerun run_ap1.py or point to the AP1 folder that has it.")
        ctx = pd.read_parquet(ap1_dir / "context_day.parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    ch = P["features"]["B_channels"]
    cat = pd.read_parquet(ap1_dir / "unit_catalog.parquet")
    ud = pd.read_parquet(ap1_dir / "unit_day.parquet")
    ids = list(cat[(cat.cls == cls) & (cat.status == "ok")].unit_id)
    ts = pd.read_parquet(ap1_dir / "unit_ts.parquet", filters=[("role", "in", ch), ("unit_id", "in", ids)])
    R = ap2.build(ts, ud, cat, TZ, P, window_days=window, cls=cls, reference=reference, context_day=ctx)
    heating = cls == "heating_loop"

    for name in ("A_raw", "A_scaled", "A_final", "B_raw", "B_ref", "B_final", "B_pca", "fan_off", "flags",
                 "floor_hits"):
        flat(R[name]).to_parquet(out_dir / f"{name}.parquet", index=False)
    m = R["meta"]
    m["cleaning"] = "off" if cleaning_off else "on"
    if cleaning_off:
        m["cleaning_disabled"] = json.loads(marker.read_text(encoding="utf-8"))["disabled"]
    ref = ~R["flags"].no_reference.to_numpy(dtype=bool)
    dup = {"A_final": duplicate_rows(R["A_final"].to_numpy()[ref]), "B_pca": duplicate_rows(R["B_pca"].to_numpy()[ref])}
    meta = {**m, "duplicate_rows_with_reference": dup, "prereg_sha256": prereg.file_sha256(prereg_path),
            "prereg_heating_sha256": prereg.file_sha256(heating_path) if Path(heating_path).exists() else None,
            "run": run_name, "seconds": round(time.time() - t0)}
    (out_dir / "ap2_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    c = m["counts"]
    wl = m["warmup_feature_after_first_window"]
    pfile = ("`config/preregistration_heating.yaml` on top of `config/preregistration.yaml` (shared keys inherited, "
             "AHU file unchanged)") if heating else "`config/preregistration.yaml`"
    # units that actually have unit-days in the matrices (advisor 11.12 finding 3: a catalogue unit with 0 valid
    # days, e.g. a meter-only plant's meter, is not in the matrices); AHU text unchanged
    n_units_days = int(R["flags"].index.get_level_values(0).nunique())
    units_line = (f"Heating loops with unit-days in the matrices: {n_units_days} (units kept by the circuit rule: "
                  f"{c['units']}; without any unit-day: {c['units'] - n_units_days}); valid unit-days (AP1): "
                  f"{c['valid_unit_days']}; dropped because the hourly profile misses > "
                  f"{P['features']['B_max_missing_run_h']} h: {c['dropped_hourly_gap']} (also out of every trailing "
                  f"window); unit-days in the matrices: **{c['unit_days']}**.\n") if heating else None
    L = [f"# AP2 report — class `{cls}`, run `{run_name}`, window {m['window_days']} days"
         + (f", reference branch `{reference}`" if reference != "d29" else "")
         + (", cleaning-off branch" if cleaning_off else "") + "\n",
         "Aggregates only (counts, shares, quantiles of scaled values). No unit-day list. "
         f"Parameters: {pfile} (status: " + str(P.get("status")) + ").\n"]
    if cleaning_off:
        L.append("**RQ1 cleaning-off branch, appendix / RQ1 rows only** (prereg rq1.cleaning_off, C-13). The AP1 input "
                 f"was built with {', '.join(m['cleaning_disabled'])} switched off; everything else as registered "
                 "(D-29). Its unit-days, flags and eligible set are its own. run_scores.py scores this output with "
                 "Isolation Forest only; its lists never replace the main ones and never go into the review package.\n")
    if reference != "d29":
        L.append(f"**RQ1 reference branch `{reference}`, appendix / RQ1 rows only** (prereg rq1.reference_branches, "
                 "C-12). Only the centre and scale of the scaling differ from D-29; the flags, the eligible set and "
                 "the PCA fit rows are those of D-29. run_scores.py scores this output with Isolation Forest only; "
                 "its lists never replace the main ones and never go into the review package.\n")
        st = m.get("reference_stats")
        if st:
            share = lambda d: d["own_type_centre"] / d["with_reference"] if d.get("with_reference") else float("nan")  # noqa: E731
            L.append(f"Unit-days of type weekend_or_holiday: {st['weekend_or_holiday_unit_days']}. Values scaled from "
                     f"their own day type's centre (>= {st['min_same_type_days']} same-type days with a value in the "
                     f"window; else the pooled centre): A {st['A'].get('own_type_centre', 0)} of "
                     f"{st['A'].get('with_reference', 0)} ({share(st['A']):.3f}), B {st['B'].get('own_type_centre', 0)} "
                     f"of {st['B'].get('with_reference', 0)} ({share(st['B']):.3f}) unit-day x column.\n")
    if heating:
        cr, ci = m["circuit_rule"], R["circuit"]
        L += ["## 0. Heating loops: one unit per circuit (H-7)\n",
              f"Heating loops with status ok kept: **{cr['kept']}**; heat meters dropped because their circuit (or a "
              f"lower-numbered meter of the same circuit) is scored: {cr['dropped']}; heating loops without status ok: "
              f"{cr['status_not_ok']}.\n",
              (md(ci["dropped_per_site"].to_frame()) if len(ci["dropped_per_site"]) else "No unit dropped.") + "\n",
              f"Meter-only plants kept (limitation: their meters may measure circuits of other plants; the metadata "
              f"cannot link them): {cr['meter_only_plants']} plants, {cr['meter_only_plant_units']} units.\n",
              (md(ci["meter_only_plants"], index=False) if len(ci["meter_only_plants"]) else "") + "\n",
              "Activity (mean dT >= 1 K) is a flag only: every valid loop-day is scored"
              + (f"; active loop-days: {m['flags']['active']}" if "active" in m["flags"] else "") + ".\n"]
    L += ["## 1. Unit-days\n",
         units_line or
         f"AHUs in the matrices: {c['units']}; valid unit-days (AP1): {c['valid_unit_days']}; valid days without "
         f"fan/temperature data: {c['valid_days_without_data']}; dropped because the hourly profile misses > "
         f"{P['features']['B_max_missing_run_h']} h: {c['dropped_hourly_gap']} (also out of A and out of every trailing "
         f"window); unit-days in the matrices: **{c['unit_days']}**.\n",
         md(R["per_site"]),
         "\n`warmup`: < 14 valid days in the 28 before (scored, never a candidate); `no_reference`: no earlier valid "
         + ("day; `eligible`: may become a candidate. Water loops have no on-only descriptors, so no warmup_feature "
            "(H-6).\n" if heating else
            "day; `warmup_feature`: a running day whose on-only descriptors or ON_first / ON_last rest on < 14 running days in its window; `eligible`: may become a "
            "candidate; `short_run`: < 2 h running (on-only descriptors undefined, 0 after scaling).\n")]
    ne = m.get("not_eligible_if") or {}
    for f in ne.get("rule", []):                       # D-71, C-14
        L.append(f"`{f}` (AP1, D-16: a gap of >= 6 h in a required channel of the unit touches the day or a "
                 f"neighbour day): {ne['flagged'][f]} unit-days in the matrices; `removed_{f}`: "
                 f"**{ne['removed'][f]}** of them would be eligible by the flags above but are not, because "
                 f"selection.not_eligible_if names `{f}` (C-14, D-71). They stay in A, B, the trailing windows and the "
                 f"fits and are scored; they are never a candidate, control or calibration day. Eligible without the "
                 f"rule: {ne['eligible_without_rule']}; with it: {m['flags']['eligible']} (N_stat follows).\n")
    if not heating:                                     # always 0 for water loops (no on-only part)
        L += [f"### warmup_feature days after the first {m['window_days']} days of each unit (C-2)\n",
         "C-2 keeps these days out of the candidates of both representations, although only A needs the running-day "
         "reference. Counted from each unit's first unit-day; `units_over_half`: units for which more than half of "
         "their later days are warmup_feature.\n",
         f"Total: {wl['warmup_feature_days_after_first_window']} of {wl['unit_days_after_first_window']} unit-days "
         f"in {wl['units']} units; units with > 50 %: **{wl['units_over_half']}**.\n",
         md(R["warmup_feature_late"]) + "\n"]
    L += ["## 2. Q4 — default representation\n",
         f"Flat share ({P['rules']['default_representation']['main_channel']} varies < {P['rules']['default_representation']['flat_if_range_below_K']} K within the "
         f"day): **{m['flat_share']:.3f}** → default representation **{m['default_representation']}** "
         f"({'descriptors' if m['default_representation'] == 'A' else 'hourly shape'}).\n",
         "## 3. Q5 — redundant descriptors\n",
         f"Kept ({len(m['A_kept'])}): {', '.join(m['A_kept'])}\n",
         (md(R["q5_dropped"], index=False) if len(R["q5_dropped"]) else "Nothing dropped.") + "\n",
         "## 4. Representation A — scaling diagnostics per descriptor\n",
         "`floor_share`: share of eligible days whose scale is the floor; `clip_share`: share of values beyond ±"
         f"{P['scaling']['clip']}; uncapped tail of |x′|.\n",
         md(R["report_A"].rename_axis("descriptor")),
         "\n## 5. Representation B — scaling diagnostics per channel\n",
         ("No fan-off rule for water loops (F and R are scaled on every hour).\n" if heating else
          "Temperature hours with the fan off are not part of the reference and are 0 after scaling.\n"),
         md(R["report_B"]),
         f"\n## 6. PCA of B\n\n{m['pca_components']} components reach {m['pca_variance']:.3f} of the variance "
         f"(target {P['pca']['variance_target']}, max {P['pca']['max_components']}), fitted on the "
         f"{m['pca_fit_rows']} unit-days with a reference (the {m['flags']['no_reference']} `no_reference` days are "
         "all 0 and are only projected).\n",
         "## 7. Duplicate rows (relevant for LOF)\n",
         f"Among the unit-days with a reference: A_final {dup['A_final']}, B_pca {dup['B_pca']} rows identical to "
         "another row. run_scores.py leaves the `no_reference` days out of every fit and score and uses LOF on the "
         "unique rows as the primary LOF score (per-row LOF as sensitivity).\n",
         "## 8. What to send back\n",
         "This report as it is (it holds no measured values per day). Before the lock, check: floor shares "
         "(AP2.5 warns about 43 % on the A3 test), clip shares, warm-up counts per site, Q4 decision, Q5 list.\n"]
    (report_dir / "AP2_report.md").write_text("\n".join(L), encoding="utf-8")
    rec = runrecord.build(run_name, list(argv), [str(ap1_dir / "unit_ts.parquet")],
                          {"seconds": round(time.time() - t0), "step": "ap2", "window_days": window, "class": cls,
                           "reference": reference, "cleaning": m["cleaning"]})
    runrecord.write(rec, out_dir / "run_record.json", report_dir / "run_record.json")
    return R


if __name__ == "__main__":
    from kimbo_ba.config import run_config, REPORTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="student")
    ap.add_argument("--window", type=int, default=None, help="28 (default, D-29) or 56 (appendix sensitivity)")
    ap.add_argument("--class", dest="cls", choices=prereg.CLASSES, default="ahu")
    ap.add_argument("--reference", choices=list(REFERENCE_SUFFIX), default="d29",
                    help="d29 (default) or an RQ1 reference branch (AHU only, registered window only)")
    ap.add_argument("--cleaning-off", action="store_true",
                    help="RQ1 cleaning-off branch: reads <work>/ap1_cleaning_off (run_ap1.py --cleaning-off)")
    a = ap.parse_args()
    P = prereg.load_class(a.cls)
    W = a.window or P["scaling"]["window"]["days"]
    if (a.reference != "d29" or a.cleaning_off) and (a.cls != "ahu" or W != P["scaling"]["window"]["days"]):
        raise SystemExit("--reference and --cleaning-off run for --class ahu with the registered window only")
    if a.reference != "d29" and a.cleaning_off:
        raise SystemExit("--cleaning-off runs with the D-29 reference only")
    RUN = run_config(a.run)
    suffix = (("_heating" if a.cls == "heating_loop" else "") + ("" if W == P["scaling"]["window"]["days"] else f"_w{W}")
              + REFERENCE_SUFFIX[a.reference] + ("_cleanoff" if a.cleaning_off else ""))
    ap1 = RUN["work"] / ("ap1_cleaning_off" if a.cleaning_off else "ap1")
    R = main(ap1, RUN["work"] / f"ap2{suffix}", REPORTS / f"ap2_{a.run}{suffix}", P, W, a.run,
             sys.argv[1:], cls=a.cls, reference=a.reference, cleaning_off=a.cleaning_off)
    print(json.dumps(R["meta"], indent=2, default=str))
    print("report:", REPORTS / f"ap2_{a.run}{suffix}" / "AP2_report.md")
