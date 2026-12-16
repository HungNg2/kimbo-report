"""AP5.2-AP5.6: comparison of the four methods without labels, and the RQ1 global-z ARI (Methodology Plan v2,
AP5 and AP2.8 under strategy A; D-38). Input is the scores output of run_scores.py (one row per unit-day, index
(unit_id, local_date), columns site, eligible, one score column per method, cand_<method>) and its episodes.
Every function returns aggregates; none prints or writes a unit-day list.

AP5.2  spearman_pair, episode_jaccard, expected_overlap, shift_scores, circular_shift_reference, agreement_table
AP5.3  pairwise_jaccard_summary, stability (seeds for k-means and Isolation Forest, MinPts for LOF)
AP5.4  consensus, tie_bounds
AP5.5  day_kinds, kinds_table
AP5.6  cliffs_delta, trailing_anomaly, site_days, context_table, calendar_shares, monthly_counts
AP5.7  event_days, events_table (descriptive; AP5.7 was cut on 11.11 by D-30 and is back on the advisor's request)
RQ1    global_z, global_z_shape, unit_identity_ari, ari_table, rq1_table

Implementation choices where the plan is silent (12.12.2026, for the advisor):
- Spearman within unit: units with >= 3 eligible days on which both scores vary; plain mean over those units.
- Circular shift (AP5.2 reference): per unit, the eligible scores are placed on the unit's calendar from its first
  to its last eligible day, padded with empty days to whole weeks (so a wrap keeps the weekday), and rolled by
  whole weeks. A day that receives an empty slot (padding, invalid or not-eligible day) ranks last. Shift k uses
  7 * (1 + (k - 1) mod (W_u - 1)) days for a unit with W_u weeks, so a unit is never left in place; units with one
  week cannot shift and are counted. k = 1 .. max_u W_u - 1. The shifted list is the top-N_stat (same N, same tie
  key). Only the day Jaccard is shifted; the expected overlap sum_u a_u b_u / n_u is analytic.
- Stability: the per-seed (per-MinPts) top-N lists are rebuilt from the AP2 matrix with the registered settings;
  the median over the seeds is compared with the stored score as a check that the same AP2 output is used.
  HBOS has no seed: reported as deterministic.
- Consensus tie bounds: lower = days with a score above the method's cut score, upper = at or above it.
- Kinds (AP5.5): exclusive, priority site-wide > run > single. Site-wide: >= 2 flagged units of the site that
  day and >= 50 % of the site's units with an eligible day that day (one flagged unit is never "site-wide"; with
  two units 1 of 2 would otherwise always count). Run: the same unit is a candidate on the calendar day before or
  after (equivalently: its episode has >= 2 days). Episodes: site-wide if any day is, else run if >= 2 days.
- AP5.7: a unit-day has an event of a category when an AP1 event of that unit (AHU channels only: AP1 sets unit_id
  for AHU plants) touches the local day; candidate = eligible top-N day, other = the remaining eligible days.
- AP5.6: universe = site-days with >= 1 eligible unit-day of the class; flagged = >= 1 candidate unit-day.
  Temperature anomaly = the day's value minus the mean of the site's 28 calendar days before it (needs >= 14
  values). Cliff's delta is computed whenever both groups have a day; the n of both groups is reported next to it.
- Global z (RQ1, ARI only): A = every kept descriptor (A_final columns) z-scored over all unit-days of the class
  (population sd), B = one centre and scale per channel pooled over the 24 hours, fan-off temperature hours left
  out and set to 0, as for per-unit scaling. Then the same clip (+-8) and fill (0); B gets its own PCA with the
  registered rule. Rows = the rows the methods were fitted on (no no_reference rows). ARI of k-means with
  k = number of units (registered n_init, seed 0) against the unit label.
- RQ1 floor_share: share of a method's candidates with floor_any_<representation> (AP2 floor_hits: >= 1 used value
  whose scale sat at the floor). Share within 14 days after a regime switch (C-11, D-67, author's choice 12.12):
  regime switch = the site's first heating day (provider dates, preregistration_heating.yaml
  measures.first_heating_day); share of candidates with 0 <= lag <= 13 days, next to the eligible-day base rate.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from .detectors import iforest, kmeans_rarity, lof_unique_rows
from .match import pair_matches, rank_episodes
from .scaling import clip_and_fill, pca_fit
from .select import select_top

METHODS = ["kmeans", "iforest", "lof", "hbos"]


# ---------------------------------------------------------------- helpers
def jaccard(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def _units(s: pd.DataFrame) -> np.ndarray:
    return s.index.get_level_values(0).to_numpy()


def _dates(s: pd.DataFrame) -> np.ndarray:
    return s.index.get_level_values(1).to_numpy()


def select_top_frame(s: pd.DataFrame, method: str, score=None) -> np.ndarray:
    """top-N_stat mask of a score column (or of a given score array) over the eligible days, as run_scores."""
    sc = s[method].to_numpy(dtype=float) if score is None else np.asarray(score, float)
    return select_top(sc, _units(s), _dates(s), s["eligible"].to_numpy(dtype=bool))


# ---------------------------------------------------------------- AP5.2 agreement
def spearman_pair(s: pd.DataFrame, a: str, b: str) -> dict:
    """Spearman rho between two methods' scores on the eligible days: overall and mean within unit."""
    e = s[s["eligible"].astype(bool)][[a, b]].dropna()
    overall = float(e[a].corr(e[b], method="spearman")) if len(e) > 2 else float("nan")
    within = []
    for _, g in e.groupby(level=0):
        if len(g) >= 3 and g[a].nunique() > 1 and g[b].nunique() > 1:
            within.append(g[a].corr(g[b], method="spearman"))
    return {"rho_overall": overall, "rho_within_unit_mean": float(np.mean(within)) if within else float("nan"),
            "units_within": len(within)}


def _eps(eps: pd.DataFrame) -> pd.DataFrame:
    e = eps.copy()
    if "method" not in e:
        e["method"] = "_"
    return rank_episodes(e)


def episode_jaccard(a: pd.DataFrame, b: pd.DataFrame, iou_min: float = 0.5) -> dict:
    """J_E = M / (E_A + E_B - M), M = one-to-one matches (same unit, IoU of the day ranges >= iou_min; AP6.1)."""
    ea, eb = _eps(a), _eps(b)
    m = len(pair_matches(ea, eb, iou_min))
    den = len(ea) + len(eb) - m
    return {"jaccard_episode": float(m / den) if den else float("nan"), "matched": m,
            "episodes_a": len(ea), "episodes_b": len(eb)}


def expected_overlap(s: pd.DataFrame, a: str, b: str) -> float:
    """Expected number of shared candidate days of two independent lists: sum_u a_u * b_u / n_u (n_u = eligible
    days of unit u)."""
    e = s[s["eligible"].astype(bool)]
    g = pd.DataFrame({"a": e[f"cand_{a}"].astype(int), "b": e[f"cand_{b}"].astype(int)}).groupby(level=0)
    t = g.agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    return float((t.a * t.b / t.n).sum())


def _weeks(dates) -> int:
    span = (max(dates) - min(dates)).days + 1
    return int(np.ceil(span / 7))


def shift_scores(s: pd.DataFrame, method: str, k: int) -> np.ndarray:
    """The method's eligible scores rolled within each unit by whole weeks (see the module docstring); NaN where
    the day receives an empty slot or is not eligible."""
    out = np.full(len(s), np.nan)
    el = s["eligible"].to_numpy(dtype=bool)
    sc = s[method].to_numpy(dtype=float)
    pos = pd.Series(np.arange(len(s)), index=s.index)
    for u, g in pos.groupby(level=0, sort=False):
        rows = g.to_numpy()
        rows = rows[el[rows]]
        if not len(rows):
            continue
        dates = [s.index[r][1] for r in rows]
        W = _weeks(dates)
        if W < 2:
            continue
        d0 = min(dates)
        cal = np.full(7 * W, np.nan)
        off = np.array([(d - d0).days for d in dates])
        cal[off] = sc[rows]
        step = 7 * (1 + (k - 1) % (W - 1))
        out[rows] = np.roll(cal, step)[off]
    return out


def units_unshiftable(s: pd.DataFrame) -> int:
    e = s[s["eligible"].astype(bool)]
    return int(sum(_weeks(list(g.index.get_level_values(1))) < 2 for _, g in e.groupby(level=0)))


def circular_shift_reference(s: pd.DataFrame, a: str, b: str) -> dict:
    """Descriptive reference for the day Jaccard of a and b: a's scores shifted by whole weeks within each unit,
    top-N_stat again, Jaccard with b's list; distribution over the shifts. Not a test, no p-value (D-38)."""
    e = s[s["eligible"].astype(bool)]
    W = max((_weeks(list(g.index.get_level_values(1))) for _, g in e.groupby(level=0)), default=1)
    vals = []
    for k in range(1, W):
        sh = shift_scores(s, a, k)
        sh = np.where(np.isnan(sh), -np.inf, sh)
        vals.append(jaccard(select_top_frame(s, a, sh), s[f"cand_{b}"]))
    v = np.array(vals, float)
    f = (lambda fn: float(fn(v)) if len(v) else float("nan"))
    return {"shifts": len(v), "units_unshifted": units_unshiftable(s), "null_jaccard_day_median": f(np.median),
            "null_jaccard_day_min": f(np.min), "null_jaccard_day_max": f(np.max)}


def agreement_table(s: pd.DataFrame, eps: pd.DataFrame, methods=METHODS, iou_min: float = 0.5,
                    shift_reference: bool = True) -> pd.DataFrame:
    """AP5.2: one row per method pair."""
    rows = []
    for a, b in combinations(methods, 2):
        r = {"method_a": a, "method_b": b, **spearman_pair(s, a, b),
             "jaccard_day": jaccard(s[f"cand_{a}"], s[f"cand_{b}"]),
             "shared_days": int((s[f"cand_{a}"] & s[f"cand_{b}"]).sum())}
        r.update(episode_jaccard(eps[eps.method == a], eps[eps.method == b], iou_min))
        ex = expected_overlap(s, a, b)
        na, nb = int(s[f"cand_{a}"].sum()), int(s[f"cand_{b}"].sum())
        r["expected_overlap_days"] = ex
        r["expected_jaccard_day"] = ex / (na + nb - ex) if (na + nb - ex) > 0 else float("nan")
        if shift_reference:
            r.update(circular_shift_reference(s, a, b))
        rows.append(r)
    return pd.DataFrame(rows).set_index(["method_a", "method_b"])


# ---------------------------------------------------------------- AP5.3 stability
def pairwise_jaccard_summary(masks: list) -> dict:
    """Distribution of the Jaccard over every pair of top-N lists; 'stable' when the median >= 0.8 (declared
    convention, AP5.3)."""
    v = np.array([jaccard(x, y) for x, y in combinations(masks, 2)], float)
    if not len(v):
        return {"lists": len(masks), "pairs": 0, "median": float("nan"), "q25": float("nan"),
                "q75": float("nan"), "min": float("nan"), "max": float("nan"), "stable": None}
    med = float(np.median(v))
    return {"lists": len(masks), "pairs": int(len(v)), "median": med, "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max()),
            "stable": bool(med >= 0.8)}


def stability(X, index: pd.MultiIndex, fit, eligible, method: str, P: dict, k: int | None = None,
              stored=None) -> dict:
    """AP5.3 for one method. X: the matrix of the fitted rows (as scores.run fits it); index, fit, eligible: over
    all rows. Rebuilds one top-N per seed (k-means, Isolation Forest) or per MinPts (LOF). stored: the stored
    score over the fitted rows, compared with the median over the seeds."""
    X = np.asarray(X, float)
    fit, eligible = np.asarray(fit, bool), np.asarray(eligible, bool)
    units, dates = index.get_level_values(0).to_numpy(), index.get_level_values(1).to_numpy()

    def top(score_fit):
        full = np.full(len(fit), np.nan)
        full[fit] = score_fit
        return select_top(full, units, dates, eligible)

    I, Cl = P["detectors"]["iforest"], P["clustering"]
    if method in ("iforest", "iforest_other"):
        per = [iforest(X, I["n_estimators"], I["max_samples"], [seed]) for seed in range(I["seeds"])]
        over = "seeds"
    elif method == "kmeans":
        if k is None:
            raise ValueError("k-means stability needs the chosen k (scores_meta k)")
        per = [kmeans_rarity(X, k, [seed], Cl["n_init"], Cl["alpha"], Cl["beta"], Cl["split_rule"])[0]
               for seed in range(Cl["seeds"])]
        over = "seeds"
    elif method == "lof":
        per = [lof_unique_rows(X, [m])[0] for m in P["detectors"]["lof"]["min_pts"]]
        over = "min_pts"
    elif method == "hbos":
        return {"method": method, "over": "deterministic", "lists": 1, "pairs": 0, "median": float("nan"),
                "q25": float("nan"), "q75": float("nan"), "min": float("nan"), "max": float("nan"), "stable": None,
                "max_abs_diff_to_stored": float("nan")}
    else:
        raise ValueError(f"unknown method {method!r}")
    r = {"method": method, "over": over, **pairwise_jaccard_summary([top(p) for p in per])}
    diff = float("nan")
    if stored is not None and over == "seeds":
        diff = float(np.nanmax(np.abs(np.median(np.vstack(per), axis=0) - np.asarray(stored, float))))
    r["max_abs_diff_to_stored"] = diff
    return r


# ---------------------------------------------------------------- AP5.4 consensus
def tie_bounds(s: pd.DataFrame, method: str):
    """(lower, upper, tied): eligible days with a score above / at or above the method's cut score (the lowest
    score in its top-N), and the number of eligible days at the cut score."""
    el = s["eligible"].to_numpy(dtype=bool)
    sc = s[method].to_numpy(dtype=float)
    cand = s[f"cand_{method}"].to_numpy(dtype=bool)
    if not cand.any():
        z = np.zeros(len(s), bool)
        return z, z, 0
    cut = sc[cand].min()
    return el & (sc > cut), el & (sc >= cut), int((el & (sc == cut)).sum())


def consensus(s: pd.DataFrame, methods=METHODS, min_methods: int = 3) -> dict:
    """AP5.4: days flagged by >= min_methods of the methods (a consensus label, not ground truth), with the tie
    sensitivity at the cut."""
    el = s["eligible"].to_numpy(dtype=bool)
    cnt = sum(s[f"cand_{m}"].to_numpy(dtype=int) for m in methods) * el
    lo = sum(tie_bounds(s, m)[0].astype(int) for m in methods)
    hi = sum(tie_bounds(s, m)[1].astype(int) for m in methods)
    con = cnt >= min_methods
    per_site = pd.Series(con, index=s.index).groupby(s["site"].to_numpy()).sum().astype(int)
    return {"min_methods": min_methods, "consensus_days": int(con.sum()),
            "consensus_units": int(len(set(_units(s)[con]))),
            "days_by_methods": {j: int((cnt == j).sum()) for j in range(1, len(methods) + 1)},
            "consensus_days_lower": int((lo >= min_methods).sum()),
            "consensus_days_upper": int((hi >= min_methods).sum()),
            "tied_at_cut": {m: tie_bounds(s, m)[2] for m in methods},
            "per_site": {str(k): int(v) for k, v in per_site.items()}}


# ---------------------------------------------------------------- AP5.5 kinds
def day_kinds(s: pd.DataFrame, method: str) -> pd.Series:
    """Kind of each candidate day of a method: site_wide, run or single (module docstring)."""
    el = s["eligible"].astype(bool)
    cand = s[f"cand_{method}"].astype(bool)
    site, date = s["site"].astype(str).to_numpy(), _dates(s)
    key = pd.MultiIndex.from_arrays([site, date])
    n_el = pd.Series(el.to_numpy().astype(int), index=key).groupby(level=[0, 1]).sum()
    n_fl = pd.Series(cand.to_numpy().astype(int), index=key).groupby(level=[0, 1]).sum()
    c = s[cand]
    cset = set(c.index)
    out = {}
    one = pd.Timedelta(days=1)
    for (u, d0), st in zip(c.index, c["site"].astype(str)):
        f, n = n_fl[(st, d0)], n_el[(st, d0)]
        if f >= 2 and f >= 0.5 * n:
            out[(u, d0)] = "site_wide"
        elif (u, (pd.Timestamp(d0) - one).date()) in cset or (u, (pd.Timestamp(d0) + one).date()) in cset:
            out[(u, d0)] = "run"
        else:
            out[(u, d0)] = "single"
    return pd.Series(out, dtype=object)


def kinds_table(s: pd.DataFrame, eps: pd.DataFrame, methods=METHODS) -> pd.DataFrame:
    """AP5.5: counts per method by day and by episode."""
    rows = {}
    for m in methods:
        k = day_kinds(s, m)
        r = {f"days_{x}": int((k == x).sum()) for x in ("single", "run", "site_wide")}
        e = eps[eps.method == m]
        ek = []
        for row in e.itertuples():
            days = pd.date_range(row.start, row.end).date
            if any(k.get((row.unit_id, dd)) == "site_wide" for dd in days):
                ek.append("site_wide")
            else:
                ek.append("run" if row.n_days >= 2 else "single")
        ek = pd.Series(ek, dtype=object)
        r.update({f"episodes_{x}": int((ek == x).sum()) for x in ("single", "run", "site_wide")})
        rows[m] = r
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("method")


# ---------------------------------------------------------------- AP5.6 weather and calendar
def cliffs_delta(x, y) -> float:
    """Cliff's delta of x against y: P(x > y) - P(x < y). NaN when a group is empty."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if not len(x) or not len(y):
        return float("nan")
    d = np.sign(x[:, None] - y[None, :])
    return float(d.mean())


def trailing_anomaly(ctx: pd.DataFrame, col: str, days: int = 28, min_days: int = 14) -> pd.Series:
    """Per site: the day's value minus the mean of the site's `days` calendar days before it (>= min_days values,
    else NaN). Aligned with ctx's rows."""
    out = pd.Series(np.nan, index=ctx.index)
    for _, g in ctx.groupby("site"):
        v = pd.Series(g[col].to_numpy(dtype=float), index=pd.to_datetime(g["local_date"]))
        v = v[~v.index.duplicated()].sort_index()
        full = v.reindex(pd.date_range(v.index.min(), v.index.max(), freq="D"))
        prev = full.shift(1).rolling(days, min_periods=min_days).mean()
        out.loc[g.index] = (full - prev).reindex(pd.to_datetime(g["local_date"])).to_numpy()
    return out


def site_days(s: pd.DataFrame, ctx: pd.DataFrame, method: str) -> pd.DataFrame:
    """AP5.6 unit: one row per site and calendar day with >= 1 eligible unit-day; flagged = >= 1 candidate."""
    e = s[s["eligible"].astype(bool)]
    g = pd.DataFrame({"site": e["site"].astype(str).to_numpy(), "local_date": _dates(e),
                      "c": e[f"cand_{method}"].to_numpy(dtype=bool)})
    sd = g.groupby(["site", "local_date"], as_index=False).agg(flagged=("c", "any"))
    c = ctx.copy()
    c["site"] = c["site"].astype(str)
    c["local_date"] = [pd.Timestamp(x).date() for x in c["local_date"]]
    c = c.sort_values(["site", "local_date"]).reset_index(drop=True)
    c["dT_out_mean_28"] = trailing_anomaly(c, "T_out_mean")
    c["dT_out_min_28"] = trailing_anomaly(c, "T_out_min")
    keep = ["site", "local_date", "T_out_mean", "T_out_min", "dT_out_mean_28", "dT_out_min_28", "is_weekend",
            "is_holiday", "possible_regional_holiday"]
    sd = sd.merge(c[[k for k in keep if k in c.columns]], on=["site", "local_date"], how="left")
    sd["month"] = [pd.Timestamp(x).strftime("%Y-%m") for x in sd["local_date"]]
    return sd


TEMP_STATS = ["T_out_mean", "T_out_min", "dT_out_mean_28", "dT_out_min_28"]


def context_table(sd: pd.DataFrame, large: float = 0.474) -> pd.DataFrame:
    """Per site and month: n flagged / other site-days, Cliff's delta of each temperature statistic (flagged vs
    other) and the descriptive label tracks_context (|delta| >= large for at least one statistic)."""
    rows = {}
    for (st, mo), g in sd.groupby(["site", "month"]):
        f, o = g[g.flagged], g[~g.flagged]
        r = {"flagged": int(len(f)), "other": int(len(o))}
        for c in TEMP_STATS:
            r[f"delta_{c}"] = cliffs_delta(f[c], o[c]) if c in g else float("nan")
        ds = np.array([r[f"delta_{c}"] for c in TEMP_STATS], float)
        r["tracks_context"] = bool(np.nanmax(np.abs(ds)) >= large) if (~np.isnan(ds)).any() else False
        rows[(st, mo)] = r
    t = pd.DataFrame.from_dict(rows, orient="index")
    if t.empty:
        cols = ["flagged", "other"] + [f"delta_{c}" for c in TEMP_STATS] + ["tracks_context"]
        return pd.DataFrame(columns=cols, index=pd.MultiIndex.from_arrays([[], []], names=["site", "month"]))
    t.index = pd.MultiIndex.from_tuples(list(t.index), names=["site", "month"])
    return t


def calendar_shares(sd: pd.DataFrame) -> dict:
    """Share of weekend, holiday and possible regional holiday among flagged and other site-days."""
    out = {"flagged_days": int(sd.flagged.sum()), "other_days": int((~sd.flagged).sum())}
    for grp, part in (("flagged", sd[sd.flagged]), ("other", sd[~sd.flagged])):
        for c, name in (("is_weekend", "weekend"), ("is_holiday", "holiday"),
                        ("possible_regional_holiday", "possible_regional_holiday")):
            v = part[c].astype(float) if c in part else pd.Series(dtype=float)
            out[f"{grp}_{name}"] = float(v.mean()) if len(v.dropna()) else float("nan")
    return out


def monthly_counts(sd_by_method: dict) -> pd.DataFrame:
    """Flagged site-days per month and method, next to the site-days with an eligible unit-day."""
    first = next(iter(sd_by_method.values()))
    t = pd.DataFrame({"site_days": first.groupby("month").size()})
    for m, sd in sd_by_method.items():
        t[m] = sd[sd.flagged].groupby("month").size().reindex(t.index).fillna(0).astype(int)
    return t.rename_axis("month")


# ---------------------------------------------------------------- AP5.7 events
def event_days(events: pd.DataFrame, tz: str, last_date) -> pd.DataFrame:
    """AP1 events (unit_id, start_utc, end_utc, category) to one row per unit, local day and category the event
    touches (from the local day of its start to the local day just before its end; an open event, end NaT, runs
    to last_date). Events without a unit (not an AHU channel) are left out."""
    rows = set()
    e = events[events["unit_id"].notna()] if len(events) else events
    for r in e.itertuples():
        start = pd.Timestamp(r.start_utc).tz_convert(tz).date()
        end = last_date if pd.isna(r.end_utc) else (pd.Timestamp(r.end_utc) - pd.Timedelta(1)).tz_convert(tz).date()
        for dd in pd.date_range(start, max(start, min(end, last_date))).date:
            rows.add((r.unit_id, dd, r.category))
    return pd.DataFrame(sorted(rows), columns=["unit_id", "local_date", "category"])


def events_table(s: pd.DataFrame, days: pd.DataFrame, methods=METHODS) -> pd.DataFrame:
    """AP5.7, descriptive only (events are not labels): per method and event category (and 'any'), the share of
    candidate unit-days with an event against the share of the other eligible unit-days."""
    el = s["eligible"].to_numpy(dtype=bool)
    keys = list(s.index)
    cats = ["any"] + sorted(set(days["category"])) if len(days) else ["any"]
    has = {}
    for c in cats:
        part = days if c == "any" else days[days["category"] == c]
        hit = set(zip(part["unit_id"], part["local_date"]))
        has[c] = np.array([k in hit for k in keys], bool)
    rows = {}
    for m in methods:
        cand = s[f"cand_{m}"].to_numpy(dtype=bool) & el
        other = el & ~cand
        for c in cats:
            nc, no = int(cand.sum()), int(other.sum())
            hc, ho = int((cand & has[c]).sum()), int((other & has[c]).sum())
            rows[(m, c)] = {"candidate_days": nc, "candidates_with_event": hc,
                            "candidate_share": hc / nc if nc else float("nan"),
                            "other_days": no, "other_with_event": ho, "other_share": ho / no if no else float("nan")}
    t = pd.DataFrame.from_dict(rows, orient="index")
    t.index = pd.MultiIndex.from_tuples(list(t.index), names=["method", "category"])
    return t


AFTER_OUTAGE_DAYS = (2, 7)      # C-14 / D-71 check: days after the last day a >= 6 h gap of the unit touches


def days_after_outage(unit_day: pd.DataFrame) -> pd.Series:
    """Per AP1 unit-day (unit_id, local_date): days since the last day touched by the unit's most recent outage
    (a gap of >= 6 h in a required channel, D-16), read from the AP1 gap_adjacent flag. A run of gap_adjacent days
    covers the day before the gap to the day after it, so its last day L is 1 day after the gap and day L + j is
    j + 1 days after it. 0 on the other days of a run; NaN before the unit's first outage. A run that starts on the unit's first
    AP1 day is the start of the export, not an outage, and is skipped."""
    d = unit_day[["unit_id", "local_date", "gap_adjacent"]].copy()
    d["local_date"] = [pd.Timestamp(x).date() for x in d.local_date]
    d = d.sort_values(["unit_id", "local_date"])
    out = []
    for u, g in d.groupby("unit_id", sort=False):
        o = np.array([x.toordinal() for x in g.local_date], dtype=float)
        gap = g.gap_adjacent.astype(bool).to_numpy().copy()
        if gap[0]:                                       # export start: drop the leading run
            gap[:np.argmin(gap) if not gap.all() else len(gap)] = False
        end = gap & ~np.append(gap[1:], False)           # last day L of each run
        last = pd.Series(np.where(end, o, np.nan)).ffill().to_numpy()
        lag = o - last + 1                               # day L + j is j + 1 days after the gap
        lag[gap & ~end] = 0.0
        out.append(pd.Series(lag, index=pd.MultiIndex.from_arrays([[u] * len(g), list(g.local_date)],
                                                                 names=["unit_id", "local_date"])))
    return pd.concat(out) if out else pd.Series(dtype=float)


def after_outage_table(s: pd.DataFrame, unit_day: pd.DataFrame, methods=METHODS,
                       span: tuple = AFTER_OUTAGE_DAYS) -> pd.DataFrame:
    """C-14 / D-71 check, descriptive only: gap_adjacent catches only the day before, during and after an outage.
    Per method, the candidates lying span[0]..span[1] days after an outage of their unit (days_after_outage),
    their share, the count per day, and the base rate: the share of all eligible unit-days in the same span."""
    lo, hi = span
    lag = days_after_outage(unit_day).reindex(s.index).to_numpy(dtype=float)
    inside = (lag >= lo) & (lag <= hi)
    el = s["eligible"].to_numpy(dtype=bool)
    n_el = int(el.sum())
    rows = {}
    for m in methods:
        cand = s[f"cand_{m}"].to_numpy(dtype=bool)
        n, k = int(cand.sum()), int((cand & inside).sum())
        rows[m] = {"candidates": n, f"candidates_{lo}_{hi}_days_after": k, "share": k / n if n else float("nan"),
                   f"eligible_{lo}_{hi}_days_after": int((el & inside).sum()),
                   "base_rate": float((el & inside).sum() / n_el) if n_el else float("nan"),
                   **{f"day_{j}": int((cand & (lag == j)).sum()) for j in range(lo, hi + 1)}}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("method")


# ---------------------------------------------------------------- RQ1
def global_z(df: pd.DataFrame) -> pd.DataFrame:
    """Each column z-scored over all rows (population sd; a constant column becomes 0; NaN stays NaN)."""
    a = df.to_numpy(dtype=float)
    mu, sd = np.nanmean(a, axis=0), np.nanstd(a, axis=0)
    z = (a - mu) / np.where(sd > 0, sd, 1.0)            # constant column: a - mu = 0
    return pd.DataFrame(z, index=df.index, columns=df.columns)


def global_z_shape(B: pd.DataFrame, fan_off: pd.DataFrame, temperature: list, clip: float) -> pd.DataFrame:
    """Shape B, global z: one centre and scale per channel over all unit-days and the 24 hours; temperature hours
    with the fan off are left out and become 0; then clip and fill as AP2."""
    off = fan_off.reindex(B.index).to_numpy(dtype=bool)
    parts = {}
    for c in dict.fromkeys(B.columns.get_level_values(0)):
        X = B[c].to_numpy(dtype=float).copy()
        if c in temperature:
            X[off] = np.nan
        mu, sd = np.nanmean(X), np.nanstd(X)
        parts[c] = (X - mu) / (sd if sd > 0 else 1.0)
    Z = pd.DataFrame(np.hstack([parts[c] for c in parts]), index=B.index,
                     columns=pd.MultiIndex.from_tuples([(c, h) for c in parts for h in range(parts[c].shape[1])]))
    return clip_and_fill(Z, clip)[0]


def unit_identity_ari(Z, units, n_init: int = 50, seed: int = 0) -> float:
    """ARI between k-means with k = number of units and the unit label (device-identity leakage, AP2.8 item 3)."""
    units = np.asarray(units)
    k = len(np.unique(units))
    lab = KMeans(n_clusters=k, n_init=n_init, algorithm="lloyd", random_state=seed).fit_predict(np.asarray(Z, float))
    return float(adjusted_rand_score(units, lab))


def ari_table(ap2: dict, P: dict) -> pd.DataFrame:
    """RQ1: ARI per representation, per-unit scaling (the matrices the methods scored) vs global z. ap2: A_raw,
    A_final, B_raw (columns (channel, hour)), B_pca, fan_off, flags, meta (A_kept)."""
    fit = ~ap2["flags"]["no_reference"].reindex(ap2["A_final"].index).to_numpy(dtype=bool)
    idx = ap2["A_final"].index[fit]
    units = idx.get_level_values(0).to_numpy()
    clip, n_init = float(P["scaling"]["clip"]), int(P["clustering"]["n_init"])
    kept = list(ap2["meta"].get("A_kept") or ap2["A_final"].columns)
    A_g = clip_and_fill(global_z(ap2["A_raw"].loc[idx, kept]), clip)[0].to_numpy()
    B_g = global_z_shape(ap2["B_raw"].loc[idx], ap2["fan_off"].loc[idx],
                         P["features"]["B_temperature_channels"], clip).to_numpy()
    pc = P["pca"]
    Zg, kg, varg, _ = pca_fit(B_g, pc["variance_target"], pc["max_components"], pc["random_state"])
    rows = {"A": {"units": int(len(np.unique(units))), "unit_days": int(len(idx)),
                  "ari_per_unit": unit_identity_ari(ap2["A_final"].loc[idx].to_numpy(), units, n_init),
                  "ari_global_z": unit_identity_ari(A_g, units, n_init), "pca_components_global_z": np.nan},
            "B": {"units": int(len(np.unique(units))), "unit_days": int(len(idx)),
                  "ari_per_unit": unit_identity_ari(ap2["B_pca"].loc[idx].to_numpy(), units, n_init),
                  "ari_global_z": unit_identity_ari(Zg, units, n_init), "pca_components_global_z": kg}}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("representation")


def rq1_table(s: pd.DataFrame, eps: pd.DataFrame, methods=("iforest", "iforest_other"),
              iou_min: float = 0.5, representations: dict | None = None, first_heating_day: dict | None = None,
              regime_days: int = 14) -> pd.DataFrame:
    """RQ1 A vs B (strategy A): Isolation Forest on the default and on the other representation. Per method the
    share of weekend and gap_adjacent candidate days, the day and episode Jaccard against the other one, and the
    floor share: candidates whose scale sat at the floor in the method's representation (AP2 floor_any_A / _B;
    NaN when representations or the column is missing). share_14d_after_regime_switch (C-11, D-67): share of the
    candidates 0..regime_days-1 days after the site's first heating day (the H-8 lag rule), next to the base rate
    of all eligible days in that span; NaN without first_heating_day. Since D-71 (C-14) a gap_adjacent day is never
    eligible, so gap_adjacent_share is 0 for every list built under the registered rule."""
    from .scores import base_rate_within_days, share_within_days
    representations = representations or {}
    base = base_rate_within_days(s, first_heating_day, regime_days)["overall"] if first_heating_day else float("nan")
    a, b = methods
    ej = episode_jaccard(eps[eps.method == a], eps[eps.method == b], iou_min)["jaccard_episode"]
    jd = jaccard(s[f"cand_{a}"], s[f"cand_{b}"])
    rows = {}
    for m in methods:
        c = s[s[f"cand_{m}"].astype(bool)]
        wk = np.array([pd.Timestamp(x).dayofweek >= 5 for x in _dates(c)], bool)
        rp = representations.get(m)
        fcol = f"floor_any_{rp}" if rp else None
        floor = float(c[fcol].astype(bool).mean()) if fcol in c and len(c) else float("nan")
        rows[m] = {"representation": rp, "candidates": int(len(c)), "episodes": int((eps.method == m).sum()),
                   "jaccard_day_vs_other": jd, "jaccard_episode_vs_other": ej,
                   "weekend_share": float(wk.mean()) if len(c) else float("nan"),
                   "gap_adjacent_share": float(c["gap_adjacent"].astype(bool).mean())
                   if "gap_adjacent" in c and len(c) else float("nan"),
                   "floor_share": floor,
                   "share_14d_after_regime_switch": share_within_days(s, m, first_heating_day, regime_days)
                   if first_heating_day else float("nan"),
                   "base_rate_14d_after_regime_switch": base}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("method")


def window_jaccard(main: pd.DataFrame, main_eps: pd.DataFrame, w56: pd.DataFrame, w56_eps: pd.DataFrame,
                   methods=("iforest", "iforest_other"), iou_min: float = 0.5) -> pd.DataFrame:
    """Appendix column (56-day window): per method, day and episode Jaccard of the main list vs the W = 56 list."""
    rows = {}
    for m in methods:
        a = set(main.index[main[f"cand_{m}"].astype(bool)])
        b = set(w56.index[w56[f"cand_{m}"].astype(bool)])
        u = len(a | b)
        ej = episode_jaccard(main_eps[main_eps.method == m], w56_eps[w56_eps.method == m], iou_min)
        rows[m] = {"candidates_main": len(a), "candidates_w56": len(b),
                   "jaccard_day": len(a & b) / u if u else float("nan"),
                   "jaccard_episode": ej["jaccard_episode"]}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("method")



def reference_branch_table(main: pd.DataFrame, main_eps: pd.DataFrame, branches: dict,
                           methods=("iforest", "iforest_other"), iou_min: float = 0.5,
                           representations: dict | None = None, first_heating_day: dict | None = None,
                           regime_days: int = 14) -> pd.DataFrame:
    """RQ1 reference branches (AP2.8 item 2, C-12, D-69): per branch and Isolation Forest list the number of
    candidates, the day and episode Jaccard against the main (D-29) list of the same method, and the rq1 measures
    of rq1_table (weekend, gap_adjacent, floor and regime-switch shares). branches: name -> (scores frame with
    cand_<method>, gap_adjacent and the branch's own floor_any_A / _B; episodes). The main list comes first as row
    block 'd29' (Jaccard 1 by definition), so the table reads side by side. Rows (branch, method)."""
    rows = []
    for name, (s, eps) in [("d29", (main, main_eps))] + list(branches.items()):
        t = rq1_table(s, eps, methods, iou_min, representations, first_heating_day, regime_days)
        w = window_jaccard(main, main_eps, s, eps, methods, iou_min)
        for m in methods:
            r = t.loc[m]
            rows.append({"branch": name, "method": m, "representation": r["representation"],
                         "candidates": int(r["candidates"]), "episodes": int(r["episodes"]),
                         "jaccard_day_vs_main": float(w.loc[m, "jaccard_day"]),
                         "jaccard_episode_vs_main": float(w.loc[m, "jaccard_episode"]),
                         **{k: r[k] for k in ("weekend_share", "gap_adjacent_share", "floor_share",
                                              "share_14d_after_regime_switch", "base_rate_14d_after_regime_switch")}})
    return pd.DataFrame(rows).set_index(["branch", "method"])


def align_by_representation(s: pd.DataFrame, eps: pd.DataFrame, off_default: str, main_default: str):
    """C-13 (advisor 14.12): the cleaning-off run recomputes Q4. If its default representation differs from the main
    run's, its iforest scored the representation of the main iforest_other: swap the two Isolation Forest columns
    (scores, cand_) and the episode method names, so rows compare A with A and B with B. Unchanged otherwise."""
    if off_default == main_default:
        return s, eps
    sw = {"iforest": "iforest_other", "iforest_other": "iforest",
          "cand_iforest": "cand_iforest_other", "cand_iforest_other": "cand_iforest"}
    return s.rename(columns=sw), eps.assign(method=eps.method.map(lambda m: sw.get(m, m)))


def cleaning_off_table(main: pd.DataFrame, main_eps: pd.DataFrame, off: pd.DataFrame, off_eps: pd.DataFrame,
                       methods=("iforest", "iforest_other"), iou_min: float = 0.5, representations: dict | None = None,
                       first_heating_day: dict | None = None, regime_days: int = 14, counts_main: dict | None = None,
                       counts_off: dict | None = None) -> pd.DataFrame:
    """RQ1 cleaning-off branch (AP2.8 item 5, C-13, D-70): the main lists vs the lists of the AP1 run with sentinel,
    plausible ranges and Hampel off. The two runs hold different unit-days, so per method: valid AHU unit-days (AP2
    meta counts) and eligible days of each run, the day Jaccard on the unit-days eligible in both runs, the episode
    Jaccard of the two full lists, the shares of the cleaning-off candidates on days the MAIN run flags partial or
    gap_adjacent or does not hold as eligible (invalid in AP1, dropped in AP2, warm-up, and since D-71 / C-14 every
    gap_adjacent day: the gap_adjacent share is part of the not-eligible share), then the rq1 measures of
    the cleaning-off list (rq1_table; gap_adjacent and floor from its own AP2 output). main: main scores with
    eligible, cand_<method>, partial, gap_adjacent; off: the branch's scores with eligible, cand_<method>,
    gap_adjacent, floor_any_A / _B. Rows: method."""
    counts_main, counts_off = counts_main or {}, counts_off or {}
    std = rq1_table(off, off_eps, methods, iou_min, representations, first_heating_day, regime_days)
    el_main = set(main.index[main["eligible"].astype(bool)])
    el_off = set(off.index[off["eligible"].astype(bool)])
    both = el_main & el_off
    part = set(main.index[main["partial"].astype(bool)]) if "partial" in main else set()
    gap = set(main.index[main["gap_adjacent"].astype(bool)]) if "gap_adjacent" in main else set()
    nan = float("nan")
    rows = {}
    for m in methods:
        a = set(main.index[main[f"cand_{m}"].astype(bool)])
        b = set(off.index[off[f"cand_{m}"].astype(bool)])
        a2, b2 = a & both, b & both
        u = len(a2 | b2)
        ej = episode_jaccard(main_eps[main_eps.method == m], off_eps[off_eps.method == m], iou_min)
        n = len(b)
        r = std.loc[m]
        rows[m] = {"representation": r["representation"],
                   "valid_unit_days_main": counts_main.get("valid_unit_days"),
                   "valid_unit_days_off": counts_off.get("valid_unit_days"),
                   "unit_days_main": int(len(main)), "unit_days_off": int(len(off)),
                   "eligible_main": len(el_main), "eligible_off": len(el_off), "eligible_in_both": len(both),
                   "candidates_main": len(a), "candidates_off": n,
                   "jaccard_day_on_eligible_in_both": len(a2 & b2) / u if u else nan,
                   "jaccard_episode": ej["jaccard_episode"],
                   "off_share_on_main_partial": len(b & part) / n if n else nan,
                   "off_share_on_main_gap_adjacent": len(b & gap) / n if n else nan,
                   "off_share_not_eligible_in_main": len(b - el_main) / n if n else nan,
                   **{k: r[k] for k in ("weekend_share", "gap_adjacent_share", "floor_share",
                                        "share_14d_after_regime_switch", "base_rate_14d_after_regime_switch")}}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("method")
