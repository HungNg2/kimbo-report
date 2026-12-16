"""AP2 per scored class (AHU; heating loops since D-44): from the AP1 tables to the scaled matrices the four
detectors read (A and B). Each class is built, scaled, pruned (Q5) and projected (PCA) on its own units only.

build() keeps every step in one place so that it can be tested on a synthetic AP1 output:
  1. AHUs with status 'ok'; their valid unit-days (AP1.10)
  2. descriptors A and hourly shape B per unit (features.py); days whose hourly profile misses > 3 h are dropped
  3. Q4 default representation (flat share of T_sup)
  4. A: trailing robust scaling (D-29, D-34), Q5 pruning, clip +-8, undefined -> 0
  5. B: trailing robust scaling per channel, fan-off temperature hours out, clip +-8, -> 0, PCA (>= 90 %, max 10)
     fitted on the rows WITH a reference (no_reference rows are all 0 and identical; they are only projected)
  6. flags: warmup, warmup_feature, no_reference -> eligible (may become a candidate); then the AP1 day flags of
     selection.not_eligible_if (gap_adjacent since D-71, C-14) take the day out of the eligible set. Such a day stays
     in A, B, every trailing window and every fit and is scored; only its eligibility changes (N_stat follows).
A day dropped in step 2 (hourly gap) is out of A and out of every trailing window as well (advisor review
11.12.2026, finding 7: the spec's window uses all valid days; the report gives the count).
The report tables hold only aggregates (shares, quantiles of scaled values, counts).

cls="heating_loop" (config/preregistration_heating.yaml): step 1 keeps one unit per circuit (units.one_unit_per_circuit);
step 2 uses the water-loop descriptors over the whole day (no on-only part, so no warmup_feature) and the F/R
profile without a fan-off rule. The AP1 'active' flag (mean dT >= 1 K) is carried as a flag only (H-5).

reference (AHU only; prereg rq1.reference_branches, C-12, D-69): d29 (default) or one of the two RQ1 branches. A branch
changes only the centre / scale of steps 4-5; Q5, clip, fill and the PCA refit run as registered on the branch values,
as in the 56-day run. The flags and the PCA fit rows stay those of D-29 (trailing counts), so a branch has the same
eligible set and N_stat as the main run. daytype_centre needs AP1 context_day (weekend, nationwide holidays).
"""
from datetime import date

import numpy as np
import pandas as pd

from .features import ahu_day_features, loop_day_features, hourly_profile, flat_share
from .scaling import scale_features, scale_shape, clip_and_fill, q5_prune, pca_fit, REFERENCES
from .units import one_unit_per_circuit


def _as_date(x) -> date:
    return pd.Timestamp(x).date()


def _with_unit(df: pd.DataFrame, u: str) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.MultiIndex.from_arrays([[u] * len(df), [_as_date(d) for d in df.index]],
                                         names=["unit_id", "local_date"])
    return df


def warmup_feature_after_first_window(flags: pd.DataFrame, window_days: int) -> dict:
    """C-2 diagnostic (advisor review 11.12.2026, finding 4): warmup_feature days that fall after each unit's first
    window_days calendar days (counted from its first unit-day in the matrices), and the units for which they are
    more than half of those later days. Aggregates only: totals and one row per site."""
    d = flags[["warmup_feature", "site"]].reset_index()
    d["t"] = pd.to_datetime(d.local_date)
    d = d[d.t >= d.groupby("unit_id").t.transform("min") + pd.Timedelta(days=window_days)]
    per_unit = d.groupby("unit_id").agg(site=("site", "first"), days=("warmup_feature", "size"),
                                        wf=("warmup_feature", "sum"))
    per_unit["over_half"] = per_unit.wf > 0.5 * per_unit.days
    per_site = per_unit.groupby("site").agg(units=("days", "size"), unit_days_after_first_window=("days", "sum"),
                                            warmup_feature_days_after_first_window=("wf", "sum"),
                                            units_over_half=("over_half", "sum")).astype(int)
    totals = {"units": int(len(per_unit)), "unit_days_after_first_window": int(per_unit.days.sum()),
              "warmup_feature_days_after_first_window": int(per_unit.wf.sum()),
              "units_over_half": int(per_unit.over_half.sum())}
    return {"totals": totals, "per_site": per_site}


def day_types(index: pd.MultiIndex, site_of: pd.Series, context_day: pd.DataFrame) -> pd.Series:
    """Day type of each (unit_id, local_date) for the daytype_centre branch: True = weekend_or_holiday (AP1
    context_day is_weekend or is_holiday of the unit's site; holidays are nationwide only, D-40, and a
    possible_regional_holiday counts as a working day). A day without a context row: weekend from the date."""
    cd = context_day.copy()
    cd["local_date"] = [_as_date(d) for d in cd.local_date]
    look = {(str(s), d): bool(w) or bool(h) for s, d, w, h in zip(cd.site, cd.local_date, cd.is_weekend, cd.is_holiday)}
    sites = site_of.astype(str).reindex(index.get_level_values(0)).to_numpy()
    dates = [_as_date(d) for d in index.get_level_values(1)]
    return pd.Series([look.get((s, d), d.weekday() >= 5) for s, d in zip(sites, dates)], index=index, dtype=bool)


def eligible_before_rule(flags: pd.DataFrame) -> pd.Series:
    """Eligible by the scaling flags alone (C-1, C-2, C-8): not warmup, not warmup_feature, with a reference. The
    registered eligible set also drops the days of selection.not_eligible_if (D-71, C-14)."""
    return ~flags.warmup.astype(bool) & ~flags.warmup_feature.astype(bool) & ~flags.no_reference.astype(bool)


def not_eligible_rule(P: dict) -> list:
    """AP1 day flags that keep a unit-day out of the eligible set (selection.not_eligible_if; [] when absent)."""
    return list((P.get("selection") or {}).get("not_eligible_if") or [])


def floor_hits(hitA: pd.DataFrame, As: pd.DataFrame, kept: list, hitB: pd.DataFrame) -> pd.DataFrame:
    """Per unit-day (RQ1 floor_share, advisor 12.12.2026): floor_any_A = the scale of at least one kept descriptor
    (after Q5) that is defined that day sat at the floor; floor_any_B = the scale of at least one channel of B sat at
    the floor. Same masks as the floor_share columns of the AP2 report."""
    a = (hitA[kept].astype(bool) & As[kept].reindex(hitA.index).notna()).any(axis=1)
    b = hitB.reindex(hitA.index).fillna(False).astype(bool).any(axis=1)
    return pd.DataFrame({"floor_any_A": a.to_numpy(dtype=bool), "floor_any_B": b.to_numpy(dtype=bool)},
                        index=hitA.index)


def build(unit_ts: pd.DataFrame, unit_day: pd.DataFrame, catalog: pd.DataFrame, tz: str, P: dict,
          window_days: int | None = None, cls: str = "ahu", reference: str = "d29",
          context_day: pd.DataFrame | None = None) -> dict:
    Fp, Sp, Ap = P["features"], P["scaling"], P["activity"]
    W = window_days or Sp["window"]["days"]
    if reference != "d29":
        branches = P.get("rq1", {}).get("reference_branches", {})
        if reference not in REFERENCES or reference not in branches:
            raise ValueError(f"reference {reference!r} is not a registered RQ1 reference branch ({list(branches)})")
        if cls != "ahu":
            raise ValueError("the RQ1 reference branches are registered for the AHU class only (rq1.classes)")
        if W != Sp["window"]["days"]:
            raise ValueError(f"a reference branch runs with the registered window only, not {W} days (no 56-day branch)")
        if reference == "daytype_centre" and context_day is None:
            raise ValueError("reference daytype_centre needs the AP1 context_day table (weekend, holidays)")
    min_days, clip = Sp["window"]["min_valid_days"], Sp["clip"]
    CH, TEMP = Fp["B_channels"], Fp["B_temperature_channels"]

    rule = not_eligible_rule(P)
    missing = [f for f in rule if f not in unit_day.columns]
    if missing:
        raise ValueError(f"selection.not_eligible_if names AP1 day flag(s) {missing} that the AP1 unit_day table does "
                         "not carry; rerun run_ap1.py with the current code")

    heating = cls == "heating_loop"
    if heating:
        cat, circuit = one_unit_per_circuit(catalog)
    elif cls == "ahu":
        cat = catalog[(catalog.cls == "ahu") & (catalog.status == "ok")]
    else:
        raise ValueError(f"unknown class {cls!r}")
    site_of = cat.set_index("unit_id").site
    ud = unit_day[unit_day.unit_id.isin(cat.unit_id) & unit_day.valid.astype(bool)].copy()
    ud["local_date"] = [_as_date(d) for d in ud.local_date]
    valid = pd.MultiIndex.from_frame(ud[["unit_id", "local_date"]])

    x = unit_ts[unit_ts.unit_id.isin(cat.unit_id) & unit_ts.role.isin(CH)]
    A_parts, B_parts, off_parts, miss_parts = [], [], [], []
    for u, g in x.groupby("unit_id"):
        w = g.pivot_table(index="ts_utc", columns="role", values="value").reindex(columns=CH)
        if heating:
            A = loop_day_features(w, tz)
            prof, off, miss = hourly_profile(w, tz, CH, fan=None)
        else:
            A = ahu_day_features(w, tz, Ap["ahu_fan_pct"], Ap["on_only_min_run_h"])
            prof, off, miss = hourly_profile(w, tz, CH, Ap["ahu_fan_pct"])
        A_parts.append(_with_unit(A, u))
        B_parts.append(_with_unit(prof, u))
        off_parts.append(_with_unit(off, u))
        miss_parts.append(_with_unit(miss.to_frame("missing_run_h"), u))
    A_raw, B_raw = pd.concat(A_parts), pd.concat(B_parts)
    fan_off, miss = pd.concat(off_parts), pd.concat(miss_parts).missing_run_h

    in_valid = A_raw.index.isin(valid)
    long_gap = (miss.reindex(A_raw.index) > Fp["B_max_missing_run_h"]).to_numpy()
    keep = in_valid & ~long_gap
    counts = {"units": int(cat.unit_id.nunique()), "valid_unit_days": int(len(valid)),
              "valid_days_without_data": int(len(valid) - in_valid.sum()),
              "dropped_hourly_gap": int((in_valid & long_gap).sum()), "unit_days": int(keep.sum())}
    A_raw = A_raw[keep].sort_index()
    B_raw = B_raw.loc[A_raw.index]
    fan_off = fan_off.loc[A_raw.index]
    sites = site_of.reindex(A_raw.index.get_level_values(0)).to_numpy()

    # Q4
    R = P["rules"]["default_representation"]
    fs = flat_share(B_raw, R["main_channel"], R["flat_if_range_below_K"])
    default = "A" if fs > R["descriptors_if_flat_share_above"] else "B"

    # A
    feats, on_only = Fp["A"], Fp["on_only"]
    dtype, min_same, stA, stB = None, 4, {}, {}
    if reference == "daytype_centre":
        dtype = day_types(A_raw.index, site_of, context_day)
        min_same = int(P["rq1"]["reference_branches"]["daytype_centre"]["min_same_type_days"])
    branch = {"reference": reference, "day_type": dtype, "min_same_type": min_same}
    As, flA, hitA = scale_features(A_raw[feats], Sp["floors"], on_only, W, min_days,
                                   running_only=Fp.get("running_only", []), **branch, stats=stA)
    kept, q5_dropped = q5_prune(As, sites, P["rules"]["redundancy_abs_spearman"])
    A_final, clipA = clip_and_fill(As[kept], clip)
    _, clipA_all = clip_and_fill(As, clip)

    # B
    Bs, flB, hitB, B_ref = scale_shape(B_raw, fan_off, Sp["floors"], TEMP, W, min_days, return_ref=True, **branch,
                                       stats=stB)
    B_final, _ = clip_and_fill(Bs, clip)
    pc = P["pca"]
    ref = ~flA.no_reference.reindex(B_final.index).to_numpy(dtype=bool)
    if not ref.any():
        raise ValueError("no unit-day has a reference: nothing to fit the PCA on")
    _, k, var, pca = pca_fit(B_final.to_numpy()[ref], pc["variance_target"], pc["max_components"],
                             pc["random_state"])
    Z = pca.transform(B_final.to_numpy())[:, :k]
    B_pca = pd.DataFrame(Z, index=B_final.index, columns=[f"PC{i + 1}" for i in range(k)])

    # flags
    flags = flA[["n_ref_days", "warmup", "no_reference", "n_ref_running_days", "warmup_feature"]].copy()
    assert (flags.n_ref_days.to_numpy() == flB.n_ref_days.reindex(flags.index).to_numpy()).all()
    flags["eligible"] = eligible_before_rule(flags)
    flags["site"] = sites
    extra = [c for c in ("partial", "gap_adjacent", "active", "fan_on_hours") if c in ud.columns]
    extra += [c for c in rule if c not in extra]
    if extra:
        flags = flags.join(ud.set_index(["unit_id", "local_date"])[extra])
    # D-71, C-14: the AP1 day flags of selection.not_eligible_if take the day out of the eligible set only
    base_el = flags.eligible.to_numpy(dtype=bool).copy()
    rule_counts = {"rule": rule, "flagged": {}, "removed": {}}
    for f in rule:
        if flags[f].isna().any():
            raise ValueError(f"AP1 day flag {f!r} is empty on {int(flags[f].isna().sum())} unit-days of the matrices")
        hit = flags[f].astype(bool).to_numpy()
        rule_counts["flagged"][f] = int(hit.sum())
        rule_counts["removed"][f] = int((hit & base_el).sum())
        flags["eligible"] = flags.eligible & ~hit
    rule_counts["eligible_without_rule"] = int(base_el.sum())
    if heating:
        flags["short_run"] = False                     # no on-only descriptors
    else:
        flags["run_hours"] = A_raw.ON_hours
        flags["short_run"] = A_raw[on_only].isna().all(axis=1)

    # report tables (aggregates only)
    el = flags.eligible.to_numpy()
    rep_A = clipA_all.copy()
    rep_A["floor_share"] = [float(hitA.loc[el & As[c].notna().to_numpy(), c].mean()) if (el & As[c].notna().to_numpy()).any()
                            else np.nan for c in As.columns]
    rep_A["kept_after_Q5"] = [c in kept for c in As.columns]
    rows = []
    for c in CH:
        v = np.abs(Bs[c].to_numpy(dtype=float))
        d = ~np.isnan(v)
        rows.append({"channel": c, "defined": int(d.sum()),
                     "floor_share": float(hitB.loc[el, c].mean()) if el.any() else np.nan,
                     "clip_share": float((v[d] > clip).mean()) if d.any() else np.nan,
                     "p99_abs_uncapped": float(np.percentile(v[d], 99)) if d.any() else np.nan,
                     "max_abs_uncapped": float(v[d].max()) if d.any() else np.nan})
    rep_B = pd.DataFrame(rows).set_index("channel")
    per_site = flags.groupby("site").agg(unit_days=("eligible", "size"), warmup=("warmup", "sum"),
                                         no_reference=("no_reference", "sum"), warmup_feature=("warmup_feature", "sum"),
                                         eligible=("eligible", "sum"), short_run=("short_run", "sum"))
    per_site.insert(0, "units", flags.reset_index().groupby("site").unit_id.nunique())
    for f in rule:                                      # D-71: flagged unit-days and those the rule removed
        hit = flags[f].astype(bool)
        per_site[f] = hit.groupby(flags.site).sum().astype(int)
        per_site[f"removed_{f}"] = (hit & pd.Series(base_el, index=flags.index)).groupby(flags.site).sum().astype(int)
    meta = {"class": cls, "window_days": W, "reference": reference, "flat_share": fs, "default_representation": default,
            "A_kept": kept,
            "pca_components": k, "pca_variance": var, "pca_fit_rows": int(ref.sum()), "counts": counts,
            "flags": {c: int(flags[c].sum()) for c in ("warmup", "no_reference", "warmup_feature", "eligible")},
            "not_eligible_if": rule_counts}
    if reference == "daytype_centre":       # values scaled from their own day type's centre (unit-day x column)
        meta["reference_stats"] = {"A": stA, "B": stB, "min_same_type_days": min_same,
                                   "weekend_or_holiday_unit_days": int(dtype.sum())}
    late = warmup_feature_after_first_window(flags, W)
    meta["warmup_feature_after_first_window"] = late["totals"]
    out_circuit = None
    if heating:
        meta["circuit_rule"] = {"kept": int(len(cat)), "dropped": int(len(circuit["dropped_units"])),
                                "status_not_ok": circuit["status_not_ok"],
                                "meter_only_plants": int(len(circuit["meter_only_plants"])),
                                "meter_only_plant_units": int(circuit["meter_only_plants"]["units"].sum())}
        if "active" in flags.columns:
            meta["flags"]["active"] = int(flags["active"].astype(bool).sum())
        out_circuit = circuit
    fh = floor_hits(hitA, As, kept, hitB).reindex(flags.index)
    return {"floor_hits": fh, "warmup_feature_late": late["per_site"], "A_raw": A_raw, "A_scaled": As, "A_final": A_final, "B_raw": B_raw, "B_ref": B_ref, "B_final": B_final,
            "B_pca": B_pca, "fan_off": fan_off, "flags": flags, "meta": meta, "report_A": rep_A,
            "report_B": rep_B, "q5_dropped": q5_dropped, "per_site": per_site, "circuit": out_circuit}
