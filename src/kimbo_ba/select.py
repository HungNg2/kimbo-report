"""AP4 top-N and AP6.1 episodes.

top-N:    N_stat = max(5, floor(0.05 * n + 0.5)) over the eligible unit-days (not warm-up); ties at the cut are
          broken by a fixed hash of (unit_id, local_date), so the list never depends on row order.
episodes: per unit, a run of consecutive CALENDAR days that are all candidates; any calendar day that is not a
          candidate (also an invalid day, which is not in the table at all) ends the run. Score = maximum day score.
"""
import hashlib

import numpy as np
import pandas as pd


def top_n_size(n: int) -> int:
    return max(5, int(np.floor(0.05 * n + 0.5)))


def tie_key(unit, d) -> int:
    return int(hashlib.sha256(f"{unit}|{pd.Timestamp(d).date().isoformat()}".encode()).hexdigest()[:15], 16)


def select_top(score, units, dates, eligible) -> np.ndarray:
    """Boolean mask of the N_stat highest-scoring eligible unit-days."""
    score = np.asarray(score, float)
    eligible = np.asarray(eligible, bool)
    s = np.where(eligible & ~np.isnan(score), score, -np.inf)
    keys = np.array([tie_key(u, d) for u, d in zip(units, dates)])
    order = np.lexsort((keys, -s))                   # last key sorts first: score descending, then hash
    n = top_n_size(int(eligible.sum()))
    sel = np.zeros(len(score), bool)
    sel[order[:n]] = True
    return sel & eligible


def episodes(cand: pd.DataFrame) -> pd.DataFrame:
    """cand: candidate unit-days with columns unit_id, local_date, score. One row per episode."""
    rows = []
    for u, g in cand.sort_values(["unit_id", "local_date"]).groupby("unit_id", sort=False):
        t = pd.to_datetime(pd.Series(g.local_date.to_numpy()))
        run = (t.diff() != pd.Timedelta(days=1)).cumsum().to_numpy()
        for _, e in g.assign(_run=run).groupby("_run"):
            peak = e.loc[e.score.idxmax()]
            rows.append({"unit_id": u, "start": e.local_date.iloc[0], "end": e.local_date.iloc[-1],
                         "n_days": len(e), "score": float(e.score.max()), "peak_date": peak.local_date})
    return pd.DataFrame(rows, columns=["unit_id", "start", "end", "n_days", "score", "peak_date"])


def rank_in_method(eps: pd.DataFrame) -> pd.Series:
    """Rank (1 = most anomalous) of each episode within its method: score descending, ties by the fixed hash of
    (unit_id, peak_date). eps: episodes with columns method, unit_id, score, peak_date."""
    key = [tie_key(u, d) for u, d in zip(eps.unit_id, eps.peak_date)]
    d = eps.assign(_neg=-eps.score.astype(float), _key=key)
    order = d.sort_values(["method", "_neg", "_key"], kind="mergesort")
    r = order.groupby("method").cumcount() + 1
    return r.reindex(eps.index).astype(int)
