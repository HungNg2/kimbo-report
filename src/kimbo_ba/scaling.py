"""AP2.5-AP2.6: per-unit robust scaling in a trailing window (D-29), clipping, redundancy pruning (Q5), PCA.

Scaling (Methodology Plan v2, AP2.5): x' = (x - median) / max(IQR / 1.349, floor), linear quantiles. Median and
IQR of a unit-day come from the valid days of the SAME unit in the 28 calendar days before it (trailing, the day
itself excluded). Fewer than 14 such days -> flag `warmup` (scored, never a candidate). Without any earlier
valid day the day has no reference (`no_reference`; its values stay undefined and become 0 after filling).
On-only features (D-34) take their reference only from running days in the window; a running day with fewer
than 14 running days in its window is flagged `warmup_feature`; so is a day whose ON_first / ON_last rest on
fewer than 14 running days (these exist on every day with any running bin). In the shape B the temperature hours while the
fan is off are left out of the reference and set to 0 after clipping.
Clipping at +-8 is a technical cap (R-02); the report keeps the uncapped tail.

RQ1 reference branches (AP2.8 item 2, prereg rq1.reference_branches, C-12, D-69): `reference` changes ONLY the centre
and scale a value is scaled with; n_days / n_values (and so every flag) stay those of the trailing D-29 window.
  daytype_centre        centre = median of the same-type days (weekend_or_holiday vs working_day) in the trailing
                        window when >= min_same_type of them have a value, else the pooled centre; scale = pooled D-29
  whole_window_per_unit centre and scale from every row of the unit (the day itself and later days included)
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

IQR_TO_SIGMA = 1.349
REFERENCES = ("d29", "daytype_centre", "whole_window_per_unit")
REFERENCE_SUFFIX = {"d29": "", "daytype_centre": "_daytype", "whole_window_per_unit": "_wholewin"}   # output folders


def _day_numbers(dates) -> np.ndarray:
    return np.array([pd.Timestamp(d).toordinal() for d in dates], dtype=np.int64)


def _robust(v: np.ndarray, floor: float):
    """(median, scale, floor_hit) of pooled values: scale = max(IQR / 1.349, floor), linear quantiles."""
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    s = (q75 - q25) / IQR_TO_SIGMA
    return q50, max(s, floor), s < floor


def trailing_scale(dates, X, floor: float, window_days: int = 28, min_days: int = 14, reference: str = "d29",
                   day_type=None, min_same_type: int = 4) -> dict:
    """Reference of every row of ONE unit from the rows in [date - window_days, date - 1].

    dates: sorted unique local dates of the unit's valid days; X: (n, m) values, NaN = not part of a reference
    (the m columns are pooled, e.g. the 24 hours of one channel). Returns arrays of length n:
      med, scale (NaN without any reference value), n_days (valid days in the window), n_values (window days
      with at least one value), floor_hit (the floor replaced IQR / 1.349), own_type_centre (daytype_centre: the
      centre came from the same-type days). min_days is applied by the callers.
    reference: d29 | daytype_centre (day_type: bool per row, True = weekend_or_holiday) | whole_window_per_unit
    (see the module docstring); n_days and n_values are always the trailing D-29 counts.
    """
    if reference not in REFERENCES:
        raise ValueError(f"unknown reference {reference!r}; registered: {REFERENCES}")
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    t = _day_numbers(dates)
    n = len(t)
    if reference == "daytype_centre":
        if day_type is None:
            raise ValueError("reference daytype_centre needs day_type (True = weekend_or_holiday)")
        day_type = np.asarray(day_type, dtype=bool)
        assert len(day_type) == n
    med, scale = np.full(n, np.nan), np.full(n, np.nan)
    n_days, n_values, floor_hit = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    own = np.zeros(n, bool)
    has = ~np.isnan(X).all(axis=1)
    lo_all = np.searchsorted(t, t - window_days, side="left")
    hi_all = np.searchsorted(t, t, side="left")            # excludes the day itself
    for i in range(n):
        lo, hi = lo_all[i], hi_all[i]
        n_days[i] = hi - lo
        n_values[i] = int(has[lo:hi].sum())
        v = X[lo:hi].ravel()
        v = v[~np.isnan(v)]
        if not len(v):
            continue
        med[i], scale[i], floor_hit[i] = _robust(v, floor)
        if reference == "daytype_centre":
            same = day_type[lo:hi] == day_type[i]
            if int((has[lo:hi] & same).sum()) >= min_same_type:
                vs = X[lo:hi][same].ravel()
                med[i] = np.percentile(vs[~np.isnan(vs)], 50)
                own[i] = True
    if reference == "whole_window_per_unit":
        v = X.ravel()
        v = v[~np.isnan(v)]
        if len(v):
            m, s, h = _robust(v, floor)
            med[:], scale[:], floor_hit[:] = m, s, h
    return {"med": med, "scale": scale, "n_days": n_days, "n_values": n_values, "floor_hit": floor_hit,
            "own_type_centre": own}


def _count(stats, r, values) -> None:
    """Adds to stats (if given) the values that had a reference and those scaled from their own-type centre."""
    if stats is None:
        return
    with_ref = ~np.isnan(np.asarray(values, dtype=float).reshape(len(r["med"]), -1)).all(axis=1) & ~np.isnan(r["med"])
    stats["with_reference"] = stats.get("with_reference", 0) + int(with_ref.sum())
    stats["own_type_centre"] = stats.get("own_type_centre", 0) + int((with_ref & r["own_type_centre"]).sum())


def _flags(index, n_days, min_days) -> pd.DataFrame:
    return pd.DataFrame({"n_ref_days": n_days, "warmup": n_days < min_days, "no_reference": n_days == 0},
                        index=index)


def scale_features(F: pd.DataFrame, floors: dict, on_only: list, window_days: int = 28, min_days: int = 14,
                   running_only: list = (), reference: str = "d29", day_type: pd.Series | None = None,
                   min_same_type: int = 4, stats: dict | None = None):
    """Representation A. F: index (unit_id, local_date) of valid unit-days, one column per feature (NaN where a
    feature is undefined, e.g. on-only features on days with < 2 h running).
    running_only: features defined on every day with any running bin (ON_first, ON_last); their reference also
    comes only from running days, so a day whose value is scaled from < min_days of them is warmup_feature too
    (advisor review 11.12.2026, finding 6).
    Returns (scaled, flags, floor_hit): scaled keeps NaN where undefined; flags has n_ref_days, warmup,
    no_reference, n_ref_running_days (on-only features), warmup_feature; floor_hit is True where the floor was used.
    reference / day_type (index as F, True = weekend_or_holiday) / min_same_type: RQ1 branches (trailing_scale);
    stats: dict that collects the counts with_reference and own_type_centre (unit-day x feature)."""
    F = F.sort_index()
    out, hit = F.copy() * np.nan, pd.DataFrame(False, index=F.index, columns=F.columns)
    flags = []
    running_only = [c for c in running_only if c in F.columns]
    for u, g in F.groupby(level=0, sort=False):
        dates = g.index.get_level_values(1)
        dt = None if day_type is None else day_type.reindex(g.index).to_numpy(dtype=bool)
        n_run, n_any = None, None
        for c in F.columns:
            r = trailing_scale(dates, g[c].to_numpy(), floors[c], window_days, min_days, reference, dt, min_same_type)
            _count(stats, r, g[c].to_numpy())
            out.loc[g.index, c] = (g[c].to_numpy() - r["med"]) / r["scale"]
            hit.loc[g.index, c] = r["floor_hit"]
            if c in on_only:
                n_run = r["n_values"] if n_run is None else np.minimum(n_run, r["n_values"])
            if c in running_only:
                n_any = r["n_values"] if n_any is None else np.minimum(n_any, r["n_values"])
        fl = _flags(g.index, r["n_days"], min_days)
        runs_today = g[on_only].notna().any(axis=1).to_numpy() if on_only else np.zeros(len(g), bool)
        fl["n_ref_running_days"] = n_run if n_run is not None else 0
        wf = runs_today & (fl.n_ref_running_days.to_numpy() < min_days)
        if running_only:
            wf |= g[running_only].notna().any(axis=1).to_numpy() & (n_any < min_days)
        fl["warmup_feature"] = wf
        flags.append(fl)
    return out, pd.concat(flags), hit


def scale_shape(P: pd.DataFrame, fan_off: pd.DataFrame, floors: dict, temperature: list, window_days: int = 28,
                min_days: int = 14, return_ref: bool = False, reference: str = "d29",
                day_type: pd.Series | None = None, min_same_type: int = 4, stats: dict | None = None):
    """Representation B. P: index (unit_id, local_date), columns (channel, hour 0..23); fan_off: same index,
    columns hour -> True when the fan was off for the whole hour. One centre and scale per unit and channel,
    pooled over the 24 hourly positions. Temperature hours with the fan off are left out of the reference and
    stay NaN (0 after clip_and_fill). Returns (scaled, flags, floor_hit per channel); with return_ref also the
    reference table: index as P, columns <channel>_med and <channel>_scale (NaN without a reference value), the
    median and scale each day of each channel was scaled with (B_ref, for the D-29 band of the review pages).
    reference, day_type, min_same_type, stats: as scale_features (counts per unit-day x channel)."""
    P = P.sort_index()
    fan_off = fan_off.reindex(P.index)
    channels = list(dict.fromkeys(P.columns.get_level_values(0)))
    out = P.copy() * np.nan
    hit = pd.DataFrame(False, index=P.index, columns=channels)
    flags = []
    ref = pd.DataFrame(np.nan, index=P.index, columns=[f"{c}_{k}" for c in channels for k in ("med", "scale")])
    for u, g in P.groupby(level=0, sort=False):
        dates = g.index.get_level_values(1)
        off = fan_off.loc[g.index].to_numpy(dtype=bool)
        dt = None if day_type is None else day_type.reindex(g.index).to_numpy(dtype=bool)
        for c in channels:
            X = g[c].to_numpy(dtype=float).copy()
            if c in temperature:
                X[off] = np.nan
            r = trailing_scale(dates, X, floors[c], window_days, min_days, reference, dt, min_same_type)
            _count(stats, r, X)
            out.loc[g.index, c] = (X - r["med"][:, None]) / r["scale"][:, None]
            hit.loc[g.index, c] = r["floor_hit"]
            ref.loc[g.index, f"{c}_med"] = r["med"]
            ref.loc[g.index, f"{c}_scale"] = r["scale"]
        flags.append(_flags(g.index, r["n_days"], min_days))
    if return_ref:
        return out, pd.concat(flags), hit, ref
    return out, pd.concat(flags), hit


def clip_and_fill(s: pd.DataFrame, clip: float):
    """Clip at +-clip, then set undefined values to 0 (= the unit's reference centre). Returns (values, report)
    with, per column, the share of defined values beyond the cap and the uncapped tail."""
    a = s.to_numpy(dtype=float)
    defined = ~np.isnan(a)
    absa = np.abs(np.where(defined, a, 0.0))
    n = np.maximum(defined.sum(axis=0), 1)
    rep = pd.DataFrame({"defined": defined.sum(axis=0),
                        "clip_share": ((absa > clip) & defined).sum(axis=0) / n,
                        "p99_abs_uncapped": [np.percentile(absa[defined[:, j], j], 99) if defined[:, j].any()
                                             else np.nan for j in range(a.shape[1])],
                        "max_abs_uncapped": [absa[defined[:, j], j].max() if defined[:, j].any() else np.nan
                                             for j in range(a.shape[1])]},
                       index=s.columns)
    z = np.clip(np.where(defined, a, 0.0), -clip, clip)
    return pd.DataFrame(z, index=s.index, columns=s.columns), rep


def q5_prune(df: pd.DataFrame, sites, threshold: float):
    """Q5 (AP2.6): go through the features in list order (= 'simpler meaning first'); drop a feature if
    |Spearman rho| >= threshold with an already kept feature at EVERY site where both vary (pairwise complete)."""
    sites = np.asarray(sites)
    kept, dropped = [], []
    for f in df.columns:
        hit = None
        for k in kept:
            rhos = []
            for s in np.unique(sites):
                a, b = df.loc[sites == s, f], df.loc[sites == s, k]
                ok = a.notna() & b.notna()
                if a[ok].nunique() > 1 and b[ok].nunique() > 1:
                    rhos.append(abs(a[ok].corr(b[ok], method="spearman")))
            if rhos and min(rhos) >= threshold:
                hit = (k, min(rhos))
                break
        if hit:
            dropped.append({"feature": f, "redundant_with": hit[0], "min_abs_rho_over_sites": round(hit[1], 3)})
        else:
            kept.append(f)
    return kept, pd.DataFrame(dropped, columns=["feature", "redundant_with", "min_abs_rho_over_sites"])


def pca_fit(X, variance: float, max_components: int, random_state: int):
    """PCA fitted once (full SVD, no whitening); keep the smallest number of components reaching `variance`,
    at most max_components. Returns (scores, k, explained variance reached, fitted PCA)."""
    p = PCA(svd_solver="full", whiten=False, random_state=random_state).fit(X)
    cum = np.cumsum(p.explained_variance_ratio_)
    k = int(min(np.searchsorted(cum, variance) + 1, max_components, X.shape[1]))
    return p.transform(X)[:, :k], k, float(cum[k - 1]), p
