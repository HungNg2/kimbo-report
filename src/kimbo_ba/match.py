"""AP6.1 items 3-4: which episodes enter the review package and how matched episodes of different methods become
one review item (rules in config/preregistration_review.yaml, block `items.group`).

1. Selection: per method the N best episodes by score (ties by tie_key of unit and peak day). N is the registered
   number per class (AHU 5, heating 3); if any method has fewer episodes, every method uses that smaller N.
2. Pairwise matching, only among the selected episodes: two episodes of the same unit match when the IoU of
   their calendar-day ranges is >= 0.5; per pair of methods a one-to-one matching with the largest total IoU.
   (Episodes of one method are separated by at least one non-candidate day, so an episode can reach IoU >= 0.5
   with at most one episode of another method: the one-to-one rule never has to choose. The assignment solver is
   kept so that the rule holds by construction, not by this argument.)
3. Item = connected component of the match graph over all method pairs. It is rated once; every member episode
   takes the rating, and every method is credited per own episode (rate_once_credit_all).
4. Representative = the member with the best rank within its own method; ties by tie_key of (unit, peak day),
   then by the registered method order. Its peak day is the day shown in peak_day mode.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .select import tie_key


def _d(x) -> date:
    return pd.Timestamp(x).date()


def iou(s1, e1, s2, e2) -> float:
    """IoU of two inclusive calendar-day ranges."""
    s1, e1, s2, e2 = (_d(x).toordinal() for x in (s1, e1, s2, e2))
    inter = max(0, min(e1, e2) - max(s1, s2) + 1)
    union = (e1 - s1 + 1) + (e2 - s2 + 1) - inter
    return inter / union if union else 0.0


def rank_episodes(eps: pd.DataFrame) -> pd.DataFrame:
    """Add rank_in_method (1 = highest score; ties by tie_key of unit and peak day) unless it is already there."""
    out = eps.copy()
    for c in ("start", "end", "peak_date"):
        out[c] = [_d(x) for x in out[c]]
    out["tie"] = [tie_key(u, d) for u, d in zip(out.unit_id, out.peak_date)]
    if "rank_in_method" not in out:
        out = out.sort_values(["method", "score", "tie"], ascending=[True, False, True])
        out["rank_in_method"] = out.groupby("method").cumcount() + 1
    return out.reset_index(drop=True)


def select_episodes(eps: pd.DataFrame, methods: list, n_per_method: int):
    """The episodes that enter the package and the N used: min(registered N, fewest episodes of any method)."""
    r = rank_episodes(eps[eps.method.isin(methods)])
    counts = {m: int((r.method == m).sum()) for m in methods}
    n = min([n_per_method] + list(counts.values()))
    if n == 0:
        empty = [m for m, c in counts.items() if c == 0]
        raise ValueError(f"no episode at all for method(s) {empty}: nothing to review")
    sel = r[r.rank_in_method <= n].sort_values(["method", "rank_in_method"]).reset_index(drop=True)
    return sel, n, counts


def pair_matches(a: pd.DataFrame, b: pd.DataFrame, iou_min: float) -> list:
    """One-to-one matching between the episodes of two methods (row labels of a and b) with the largest total IoU
    among pairs with IoU >= iou_min; rows are ordered by tie_key first so the solver's choice is reproducible."""
    a = a.sort_values("tie")
    b = b.sort_values("tie")
    if not len(a) or not len(b):
        return []
    W = np.zeros((len(a), len(b)))
    for i, ra in enumerate(a.itertuples()):
        for j, rb in enumerate(b.itertuples()):
            if ra.unit_id == rb.unit_id:
                v = iou(ra.start, ra.end, rb.start, rb.end)
                W[i, j] = v if v >= iou_min else 0.0
    rows, cols = linear_sum_assignment(-W)
    return [(a.index[i], b.index[j]) for i, j in zip(rows, cols) if W[i, j] > 0]


def group_items(sel: pd.DataFrame, methods: list, iou_min: float = 0.5) -> pd.DataFrame:
    """One row per review item (connected component). Columns: item, unit_id, start, end (union of the members),
    peak_date and rep_method / rep_rank (representative), members (list of (method, rank_in_method)),
    ranks (dict method -> list of ranks), n_methods."""
    parent = list(range(len(sel)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for x, ma in enumerate(methods):
        for mb in methods[x + 1:]:
            for i, j in pair_matches(sel[sel.method == ma], sel[sel.method == mb], iou_min):
                parent[find(i)] = find(j)
    order = {m: k for k, m in enumerate(methods)}
    comps = {}
    for i in range(len(sel)):
        comps.setdefault(find(i), []).append(i)
    rows = []
    for members in comps.values():
        g = sel.loc[members]
        rep = g.assign(_mo=g.method.map(order)).sort_values(["rank_in_method", "tie", "_mo"]).iloc[0]
        ranks = {m: sorted(int(r) for r in g.rank_in_method[g.method == m]) for m in methods}
        rows.append({"unit_id": rep.unit_id, "start": min(g.start), "end": max(g.end), "peak_date": rep.peak_date,
                     "rep_method": rep.method, "rep_rank": int(rep.rank_in_method), "rep_tie": int(rep.tie),
                     "members": sorted(zip(g.method, g.rank_in_method.astype(int)), key=lambda t: (order[t[0]], t[1])),
                     "ranks": {m: r for m, r in ranks.items() if r},
                     "n_methods": int(g.method.nunique())})
    items = pd.DataFrame(rows).sort_values(["rep_rank", "rep_tie"]).reset_index(drop=True)
    items.insert(0, "item", [f"I{i + 1:03d}" for i in range(len(items))])
    return items.drop(columns="rep_tie")


def days_shown(start, end, peak, mode: str, max_days: int = 7, around: int = 3) -> list:
    """Days on the page: the peak day (peak_day mode) or the item's days within peak +- around (episode mode)."""
    peak = _d(peak)
    if mode == "peak_day":
        return [peak]
    lo = max(_d(start), peak - timedelta(days=around))
    hi = min(_d(end), peak + timedelta(days=around))
    out = [lo + timedelta(days=k) for k in range((hi - lo).days + 1)]
    assert len(out) <= max_days, "page cap exceeded"
    return out


def credit(items: pd.DataFrame, methods: list) -> pd.DataFrame:
    """Episodes credited to each method by each item (rate_once_credit_all): item x method -> count."""
    return pd.DataFrame([{m: len(r.get(m, [])) for m in methods} for r in items.ranks], index=items.item)
