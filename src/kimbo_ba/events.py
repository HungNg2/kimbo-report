"""AP1.13: turn fault / alarm / maintenance channels into a debounced event list.

1. An event starts at a 0->1 edge and ends at the next 1->0 edge (or at the end of the data).
   A channel that is already 1 at its first sample yields one event flagged 'left_censored' (start unknown).
2. Events on the same channel less than `merge_gap_minutes` apart are merged.
3. A local day with more than `chattering_events_per_day` raw edges on one channel is a 'chattering' day:
   it yields one event of category 'chattering channel' instead of many.
Events are never detector inputs; they are only used for comparison (AP5.7) and in review packages (AP6).
"""
import numpy as np
import pandas as pd

CATEGORY = [("Ventilator", "fan"), ("Volumenstromregler", "airflow controller"),
            ("Rauchmelde-Einheit", "smoke detector"), ("Filter", "filter"),
            ("Frostschutzwächter", "frost protection"), ("Sicherheitstemperatur", "safety temperature limiter"),
            ("Brandschutzklappe", "fire damper"), ("Pumpe", "pump"), ("Klappe", "damper")]


def category_of(aggregate: str, prop: str) -> str:
    a = aggregate or ""
    for k, name in CATEGORY:
        if k in a:
            return name
    if "Maintenance" in prop:
        return "maintenance"
    return "unspecified"


def events_for_channel(s: pd.Series, tz: str, merge_gap_min: int, chatter_per_day: int) -> pd.DataFrame:
    """s: 0/1 samples indexed by UTC time (sorted)."""
    s = (s > 0.5).astype(int)
    first_ts = s.index[0] if len(s) else None
    s = s[s.ne(s.shift())]                 # keep only changes (the first sample is always kept)
    pos = np.flatnonzero(s.to_numpy() == 1)
    if len(pos) == 0:
        return pd.DataFrame(columns=["start_utc", "end_utc", "edges", "chattering", "left_censored"])
    # after keeping only changes the states alternate, so an event ends at the next kept sample (a 0)
    nxt = s.index.to_series().shift(-1).reset_index(drop=True)
    ev = pd.DataFrame({"start_utc": s.index[pos], "end_utc": nxt.iloc[pos].reset_index(drop=True)})
    ev["local_date"] = ev.start_utc.dt.tz_convert(tz).dt.date
    per_day = ev.groupby("local_date").size()
    chatter_days = set(per_day[per_day > chatter_per_day].index)
    out = []
    for d, g in ev.groupby("local_date"):
        if d in chatter_days:
            out.append({"start_utc": g.start_utc.min(), "end_utc": g.end_utc.max(), "edges": len(g), "chattering": True})
            continue
        cur = None
        for r in g.itertuples():
            if cur is not None and pd.notna(cur["end_utc"]) and \
                    (r.start_utc - cur["end_utc"]) < pd.Timedelta(minutes=merge_gap_min):
                cur["end_utc"] = r.end_utc
                cur["edges"] += 1
            else:
                if cur is not None:
                    out.append(cur)
                cur = {"start_utc": r.start_utc, "end_utc": r.end_utc, "edges": 1, "chattering": False}
        if cur is not None:
            out.append(cur)
    out = pd.DataFrame(out)
    # an event that is already active at the first sample started before the export window (start unknown)
    out["left_censored"] = out.start_utc == first_ts
    return out
