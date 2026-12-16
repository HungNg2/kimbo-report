"""AP3/AP4 scoring of the AHU unit-days with the four methods on the default representation (Q4), plus
Isolation Forest on the other representation for RQ1 (AP2.8, strategy A), and the top-N candidate flags.
run() returns one row per unit-day; it never prints or reports a candidate list itself.

Decided 11.12.2026 after the advisor review of PR #9:
- `no_reference` rows (no earlier valid day: every value 0 after filling, so all identical) are left out of every
  fit and score; their score columns are NaN. They are never candidates anyway; their number goes into meta.
- The primary LOF score is LOF on the unique rows, mapped back (`lof`); per-row LOF is kept as the sensitivity
  column `lof_per_row`.
- An AP2 output with a window other than the pre-registered one (the 56-day appendix run) is scored with
  Isolation Forest only, on both representations; its lists never replace the main ones.
- The same holds for an AP2 output built with an RQ1 reference branch (daytype_centre, whole_window_per_unit; C-12,
  D-69, 14.12.2026), and for the AP2 output of the cleaning-off AP1 run (C-13, D-70): Isolation Forest only,
  appendix / RQ1 rows, never the main lists, never the package.
- D-71, C-14 (15.12.2026): AP2 takes the days of selection.not_eligible_if (gap_adjacent) out of the eligible set;
  they are still fitted and scored here. meta["not_eligible_if"] counts them per flag and, per method, how many
  score at or above the method's cut score (descriptive only: about how many the rule kept out of the list).
"""
import numpy as np
import pandas as pd

from .ap2 import eligible_before_rule, not_eligible_rule
from .detectors import choose_k, kmeans_rarity, iforest, lof, lof_unique_rows, hbos
from .select import select_top

METHODS = ["kmeans", "iforest", "lof", "hbos"]
SENSITIVITY_METHODS = ["iforest", "iforest_other"]


def matrices(ap2_out: dict, representation: str) -> np.ndarray:
    return (ap2_out["A_final"] if representation == "A" else ap2_out["B_pca"]).to_numpy(dtype=float)


def _full(values, fit: np.ndarray) -> np.ndarray:
    """Scores of the fitted rows placed into a column over all rows (NaN for rows left out)."""
    out = np.full(len(fit), np.nan)
    out[fit] = values
    return out


def is_sensitivity_run(ap2_out: dict, P: dict) -> bool:
    """True for the 56-day window, an RQ1 reference branch and the cleaning-off branch: Isolation Forest only."""
    other_window = int(ap2_out["meta"].get("window_days", P["scaling"]["window"]["days"])) != int(
        P["scaling"]["window"]["days"])
    return (other_window or ap2_out["meta"].get("reference", "d29") != "d29"
            or ap2_out["meta"].get("cleaning", "on") != "on")


def run(ap2_out: dict, P: dict):
    rep = ap2_out["meta"]["default_representation"]
    other = "A" if rep == "B" else "B"
    fl = ap2_out["flags"]
    fit = ~fl.no_reference.to_numpy(dtype=bool)
    assert not (fl.eligible.to_numpy(dtype=bool) & ~fit).any(), "a no_reference day can never be eligible"
    X, Xo = matrices(ap2_out, rep)[fit], matrices(ap2_out, other)[fit]
    C, D, I = P["clustering"], P["detectors"], P["detectors"]["iforest"]
    sensitivity = is_sensitivity_run(ap2_out, P)
    methods = SENSITIVITY_METHODS if sensitivity else METHODS + ["iforest_other"]

    cols = {"site": fl.site, "eligible": fl.eligible}
    meta = {"representation": rep, "other_representation": other, "n_rows": int(len(fl)),
            "n_no_reference_excluded": int((~fit).sum()), "n_fitted": int(fit.sum()),
            "n_eligible": int(fl.eligible.sum()), "sensitivity_run": sensitivity, "methods": methods,
            "window_days": int(ap2_out["meta"].get("window_days", P["scaling"]["window"]["days"])),
            "reference": ap2_out["meta"].get("reference", "d29"), "cleaning": ap2_out["meta"].get("cleaning", "on")}
    cols["iforest"] = _full(iforest(X, I["n_estimators"], I["max_samples"], range(I["seeds"])), fit)
    cols["iforest_other"] = _full(iforest(Xo, I["n_estimators"], I["max_samples"], range(I["seeds"])), fit)
    if not sensitivity:
        k, votes = choose_k(X, C["k_range"], C["n_init"], C["vote_seed"])
        s_km, per_seed, small = kmeans_rarity(X, k, range(C["seeds"]), C["n_init"], C["alpha"], C["beta"],
                                              C["split_rule"])
        s_lof, lof_info = lof_unique_rows(X, D["lof"]["min_pts"])
        s_lof_row, row_info = lof(X, D["lof"]["min_pts"])
        s_hb = hbos(X, D["hbos"]["bins"], D["hbos"]["max_value_bins"])
        from pyod.models.hbos import HBOS
        ref = HBOS(n_bins=D["hbos"]["bins"]).fit(X).decision_scores_
        cols.update({"kmeans": _full(s_km, fit), "lof": _full(s_lof, fit), "hbos": _full(s_hb, fit),
                     "lof_per_row": _full(s_lof_row, fit), "small_cluster_seeds": _full(small, fit)})
        meta.update({"k": k, "votes": votes.to_dict("records"),
                     "per_seed": per_seed.assign(sizes_sorted=per_seed.sizes_sorted.astype(str)).to_dict("records"),
                     "lof": {**lof_info, "primary": "unique_rows", "sensitivity": "lof_per_row",
                             "zero_distance_neighbours_per_row": row_info["zero_distance_neighbours"]},
                     "hbos_vs_pyod_spearman": float(pd.Series(s_hb).corr(pd.Series(ref), method="spearman"))})
    s = pd.DataFrame(cols, index=fl.index)
    units = s.index.get_level_values(0).to_numpy()
    dates = s.index.get_level_values(1).to_numpy()
    for m in methods:
        s[f"cand_{m}"] = select_top(s[m].to_numpy(), units, dates, s.eligible.to_numpy())
    meta["not_eligible_if"] = removed_above_cut(s, fl, not_eligible_rule(P), methods)
    return s, meta


def removed_above_cut(s: pd.DataFrame, fl: pd.DataFrame, rule: list, methods: list) -> dict:
    """D-71, C-14: per flag of selection.not_eligible_if, the unit-days it removed from the eligible set (eligible by
    the scaling flags alone, C-1, C-2, C-8) and, per method, how many of them score at or above the method's cut
    score (the lowest score in its top-N). Stops when the AP2 eligible set does not follow the registered rule."""
    base = eligible_before_rule(fl).to_numpy()
    flagged = np.zeros(len(fl), bool)
    out = {}
    for f in rule:
        if f not in fl.columns:
            raise ValueError(f"the AP2 flags carry no {f!r} column (selection.not_eligible_if); rerun run_ap2.py")
        hit = fl[f].astype(bool).to_numpy()
        flagged |= hit
        removed = base & hit
        above = {}
        for m in methods:
            c = s[f"cand_{m}"].to_numpy(dtype=bool)
            sc = s[m].to_numpy(dtype=float)
            above[m] = int((removed & (sc >= sc[c].min())).sum()) if c.any() else 0
        out[f] = {"removed": int(removed.sum()), "at_or_above_cut": above}
    if not np.array_equal(fl.eligible.to_numpy(dtype=bool), base & ~flagged):
        raise ValueError("the AP2 eligible set does not follow selection.not_eligible_if of these parameters; "
                         "rerun run_ap2.py with the same pre-registration file")
    return out


def _lag_days(s: pd.DataFrame, first_day: dict) -> np.ndarray:
    """Days from the site's first heating day to each row's local_date (NaN for sites without one)."""
    first = pd.to_datetime(s["site"].astype(str).map({str(k): v for k, v in first_day.items()}))
    return np.asarray((pd.to_datetime(s.index.get_level_values("local_date")) - first.to_numpy()).days, dtype=float)


def _in_span(s: pd.DataFrame, first_day: dict, days: int) -> np.ndarray:
    lag = _lag_days(s, first_day)
    return (lag >= 0) & (lag < days)


def share_within_days(s: pd.DataFrame, method: str, first_day: dict, days: int = 14) -> float:
    """Share of a method's candidate days that lie 0..days-1 days after the site's first heating day (heating
    measure H-8; first heating days are fixed in config/preregistration_heating.yaml). Candidates of sites without
    a first heating day count in the denominator only. NaN without candidates. Read it next to base_rate_within_days."""
    c = s[s[f"cand_{method}"]]
    if c.empty:
        return float("nan")
    return float(_in_span(c, first_day, days).mean())


def base_rate_within_days(s: pd.DataFrame, first_day: dict, days: int = 14) -> dict:
    """Base rate of share_within_days (advisor 11.12): the share of ALL eligible days of the class inside the same
    0..days-1 span, overall and per site, i.e. what a random pick of eligible days would give. Returns
    {"overall": float, "per_site": DataFrame(site -> eligible_days, in_span, share)}."""
    e = s[s["eligible"].astype(bool)]
    if e.empty:
        return {"overall": float("nan"),
                "per_site": pd.DataFrame(columns=["eligible_days", "in_span", "share"]).rename_axis("site")}
    inside = pd.Series(_in_span(e, first_day, days), index=e.index)
    g = pd.DataFrame({"site": e["site"].astype(str).to_numpy(), "in": inside.to_numpy()})
    per = g.groupby("site").agg(eligible_days=("in", "size"), in_span=("in", "sum"))
    per["in_span"] = per["in_span"].astype(int)
    per["share"] = per.in_span / per.eligible_days
    return {"overall": float(inside.mean()), "per_site": per}


def method_representation(method: str, default: str) -> str:
    """The representation a method scores: iforest_other the other one, every other method the default (Q4)."""
    return ("A" if default == "B" else "B") if method == "iforest_other" else default


def clipped_share(s: pd.DataFrame, mask, M: pd.DataFrame, clip: float) -> float:
    """Share of the days in mask with at least one value at the clip (|x| = clip) in M, a clipped matrix as scored
    (A_final after Q5, or B_final before PCA). No uncapped recomputation. NaN for an empty mask."""
    c = s.index[np.asarray(mask, dtype=bool)]
    if len(c) == 0:
        return float("nan")
    rows = M.reindex(c)
    if rows.isna().all(axis=1).any():
        raise ValueError("days missing from the clipped matrix")
    return float((rows.abs() >= clip).any(axis=1).mean())       # clipped values never exceed the clip


def clipped_candidate_share(s: pd.DataFrame, method: str, M: pd.DataFrame, clip: float) -> float:
    """Heating H-11: share of a method's candidate days with a clipped value in the matrix of its representation."""
    return clipped_share(s, s[f"cand_{method}"], M, clip)


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def season_start_sensitivity(s: pd.DataFrame, methods: list, first_day: dict, days: int = 14):
    """Descriptive appendix only (heating H-12): same scores, no refit, only a new selection. eligible' = eligible
    minus days 0..days-1 after the site's first heating day; N = N_stat over eligible' (top_n_size), same tie_key.
    Two Jaccards per method: (i) main list vs this list; (ii) main list without its in-span days vs this list.
    Returns (table per method, mask frame). Never in scores.parquet cand_*, never in the package."""
    inside = _in_span(s, first_day, days)
    el = s["eligible"].to_numpy(dtype=bool) & ~inside
    units = s.index.get_level_values(0).to_numpy()
    dates = s.index.get_level_values(1).to_numpy()
    rows, masks = {}, {}
    for m in methods:
        main = s[f"cand_{m}"].to_numpy(dtype=bool)
        sens = select_top(s[m].to_numpy(), units, dates, el)       # N_stat over eligible'
        rows[m] = {"n_main": int(main.sum()), f"main_in_days_0_{days - 1}": int((main & inside).sum()),
                   "eligible_without_span": int(el.sum()), "n_without_season_start": int(sens.sum()),
                   "jaccard_main": _jaccard(main, sens),
                   "jaccard_main_outside_span": _jaccard(main & ~inside, sens)}
        masks[f"season_sens_{m}"] = sens
    return pd.DataFrame(rows).T.rename_axis("method"), pd.DataFrame(masks, index=s.index)
