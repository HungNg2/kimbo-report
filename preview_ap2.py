"""AP2 preview (not the final AP2): turn the AP1 tables into comparable daily profiles and check them.

Follows Methodology Plan v2, AP2.1-AP2.6, for the three main classes:
  AP2.3 Representation B: hourly means on the local 24-hour grid, per-unit robust scaling, PCA (>= 90 %, max 10)
  AP2.2 Representation A: descriptors (AHU: schedule + air temperatures while the fan runs; loops: F/R/dT statistics)
  AP2.4 Q4: share of flat days on the main channel -> default representation
  AP2.6 Q5: Spearman redundancy pruning, only if redundant at every site with data
Checks for comparability:
  (1) unit identity: do k-means (k = number of units) or the 5 nearest neighbours just recover the unit?
      per-unit robust scaling (methodology default) vs global z-score
  (2) near-duplicate units: two units that carry practically the same signal
  (3) AHU: weight of fan-off hours in B, and the variant 'B_gated' (air temperatures neutral while the fan is off)
The rarity score used here (mean distance to the 5 nearest neighbours) is only a neutral preview proxy;
the study's detectors (IF, LOF, HBOS) come in AP4. Parameters are NOT frozen (freeze 23.10.2026).
Outputs: <work>/ap2_preview/*.parquet and <reports>/ap2_preview/ (markdown + figures).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from sklearn.cluster import KMeans                    # noqa: E402
from sklearn.decomposition import PCA                 # noqa: E402
from sklearn.metrics import adjusted_rand_score       # noqa: E402
from sklearn.neighbors import NearestNeighbors        # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba.config import WORK, REPORTS, TZ, require_vault   # noqa: E402

require_vault()

REP, DAT = REPORTS / "ap2_preview", WORK / "ap2_preview"
REP.mkdir(parents=True, exist_ok=True)
DAT.mkdir(parents=True, exist_ok=True)

CLASSES = {"ahu": (["T_sup", "T_ext", "FAN"], "T_sup"),
           "cooling_loop": (["F", "R"], "F"),
           "heating_loop": (["F", "R"], "F")}
FLOOR_B = {"T_sup": 0.5, "T_ext": 0.5, "FAN": 5.0, "F": 0.5, "R": 0.5}
FLOOR_A = {"ON_hours": 1, "ON_first": 1, "ON_last": 1, "ON_night": 1, "FAN_starts": 1, "FAN_mean_on": 5,
           "SUP_mean_on": 0.5, "SUP_std_on": 0.2, "SUP_p95_on": 0.5, "EXT_mean_on": 0.5,
           "DIF_mean_on": 0.5, "DIF_std_on": 0.2,
           "F_mean": 0.5, "F_std": 0.2, "F_p05": 0.5, "F_p95": 0.5, "F_ramp": 0.2, "F_daynight": 0.5,
           "R_mean": 0.5, "R_std": 0.2, "R_p05": 0.5, "R_p95": 0.5, "R_ramp": 0.2,
           "D_std": 0.2, "D_p95": 0.5, "D_low": 0.05}
ON_PCT, FLAT_K, MAX_GAP_H, K_NN, TOP_SHARE, RHO_MAX = 5.0, 1.0, 3, 5, 0.05, 0.8
NIGHT, DAY = [22, 23, 0, 1, 2, 3, 4, 5], list(range(6, 22))

ts = pd.read_parquet(WORK / "ap1" / "unit_ts.parquet")
ud = pd.read_parquet(WORK / "ap1" / "unit_day.parquet")
cat = pd.read_parquet(WORK / "ap1" / "unit_catalog.parquet")
loc = ts.ts_utc.dt.tz_convert(TZ)
ts["local_date"], ts["hour"] = loc.dt.date, loc.dt.hour


# ------------------------------------------------------------------ helpers
def max_nan_run(a: np.ndarray) -> np.ndarray:
    best, run = np.zeros(len(a), int), np.zeros(len(a), int)
    for j in range(a.shape[1]):
        run = np.where(np.isnan(a[:, j]), run + 1, 0)
        best = np.maximum(best, run)
    return best


def hourly_profiles(cls: str, channels: list) -> tuple:
    """Valid unit-days of units with status 'ok' -> one row per unit-day, columns (channel, local hour 0..23)."""
    units = cat[(cat.cls == cls) & (cat.status == "ok")].unit_id
    days = ud[ud.unit_id.isin(units) & ud.valid]
    x = ts[ts.unit_id.isin(units) & ts.role.isin(channels)]
    # a repeated hour (25-h day) is averaged by the groupby; a missing hour (23-h day) stays NaN and is interpolated
    h = x.groupby(["unit_id", "local_date", "role", "hour"]).value.mean().unstack(["role", "hour"])
    h = h.reindex(columns=pd.MultiIndex.from_product([channels, range(24)]))
    h = h[h.index.isin(pd.MultiIndex.from_frame(days[["unit_id", "local_date"]]))]
    runs = np.max([max_nan_run(h[c].to_numpy(dtype=float)) for c in channels], axis=0)
    dropped = int((runs > MAX_GAP_H).sum())
    h = h[runs <= MAX_GAP_H]
    h = pd.concat([h[c].interpolate(axis=1, limit_direction="both") for c in channels], axis=1, keys=channels)
    return h, len(days), dropped


def robust_per_unit(df: pd.DataFrame, floor: float) -> pd.DataFrame:
    """x' = (x - median) / max(IQR / 1.349, floor); median and IQR per unit, pooled over all its days and columns."""
    a = df.to_numpy(dtype=float).copy()
    units = df.index.get_level_values(0).to_numpy()
    for u in np.unique(units):
        m = units == u
        if np.isnan(a[m]).all():
            continue
        med = np.nanmedian(a[m])
        q75, q25 = np.nanpercentile(a[m], [75, 25])
        a[m] = (a[m] - med) / max((q75 - q25) / 1.349, floor)
    return pd.DataFrame(a, index=df.index, columns=df.columns)


def global_z(df: pd.DataFrame) -> pd.DataFrame:
    a = df.to_numpy(dtype=float)
    mu, sd = np.nanmean(a), np.nanstd(a)
    return pd.DataFrame((a - mu) / (sd if sd > 0 else 1.0), index=df.index, columns=df.columns)


def scale_B(h: pd.DataFrame, channels: list, how: str) -> pd.DataFrame:
    f = (lambda c: robust_per_unit(h[c], FLOOR_B[c])) if how == "unit" else (lambda c: global_z(h[c]))
    return pd.concat([f(c) for c in channels], axis=1, keys=channels)


def scale_A(A: pd.DataFrame, how: str) -> pd.DataFrame:
    cols = [robust_per_unit(A[[c]], FLOOR_A[c]) if how == "unit" else global_z(A[[c]]) for c in A.columns]
    return pd.concat(cols, axis=1).fillna(0.0)          # unit without any operating day: neutral value


def pca_k(X: np.ndarray, var=0.90, kmax=10) -> tuple:
    p = PCA().fit(X)
    cum = np.cumsum(p.explained_variance_ratio_)
    k = min(int(np.searchsorted(cum, var) + 1), kmax, X.shape[1])
    return PCA(n_components=k).fit_transform(X), k, float(cum[k - 1])


def unit_identity(Z: np.ndarray, units: np.ndarray) -> tuple:
    """ARI(k-means with k = number of units, unit label) and share of the 5 nearest neighbours from the same unit."""
    n_u = len(np.unique(units))
    lab = KMeans(n_clusters=n_u, n_init=10, random_state=0).fit_predict(Z)
    _, idx = NearestNeighbors(n_neighbors=K_NN + 1).fit(Z).kneighbors(Z)
    return adjusted_rand_score(units, lab), float((units[idx[:, 1:]] == units[:, None]).mean())


def base_rate(units: np.ndarray) -> float:
    """Expected same-unit share among neighbours if days were mixed at random."""
    n = pd.Series(units).value_counts().to_numpy()
    return float((n * (n - 1)).sum() / (len(units) * (len(units) - 1)))


def knn_score(Z: np.ndarray) -> np.ndarray:
    d, _ = NearestNeighbors(n_neighbors=K_NN + 1).fit(Z).kneighbors(Z)
    return d[:, 1:].mean(axis=1)


def top_set(score: np.ndarray, index) -> set:
    n = max(1, int(round(TOP_SHARE * len(score))))
    return set(index[np.argsort(-score)[:n]])


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else np.nan


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def q5_prune(As: pd.DataFrame, sites: np.ndarray) -> tuple:
    """Greedy in list order (the order encodes 'simpler meaning first'); drop a feature only if |rho| >= 0.8
    with an already kept feature at EVERY site where both features vary."""
    kept, dropped = [], []
    for f in As.columns:
        hit = None
        for k in kept:
            rhos = [abs(spearman(As.loc[sites == s, f], As.loc[sites == s, k])) for s in np.unique(sites)
                    if As.loc[sites == s, f].nunique() > 1 and As.loc[sites == s, k].nunique() > 1]
            if rhos and min(rhos) >= RHO_MAX:
                hit = (k, min(rhos))
                break
        if hit:
            dropped.append({"feature": f, "redundant_with": hit[0], "min_abs_rho_over_sites": round(hit[1], 2)})
        else:
            kept.append(f)
    return kept, pd.DataFrame(dropped)


def descriptors_ahu(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (u, d), r in h.iterrows():
        fan, sup, ext = (r[c].to_numpy(dtype=float) for c in ("FAN", "T_sup", "T_ext"))
        on = fan > ON_PCT
        n_on, run = int(on.sum()), on.sum() >= 2
        dif = ext - sup
        rows.append({"unit_id": u, "local_date": d, "ON_hours": n_on,
                     "ON_first": float(np.argmax(on)) if n_on else np.nan,
                     "ON_last": float(23 - np.argmax(on[::-1])) if n_on else np.nan,
                     "ON_night": int(on[NIGHT].sum()), "FAN_starts": int((~on[:-1] & on[1:]).sum()),
                     "FAN_mean_on": fan[on].mean() if run else np.nan,
                     "SUP_mean_on": sup[on].mean() if run else np.nan,
                     "SUP_std_on": sup[on].std() if run else np.nan,
                     "SUP_p95_on": np.percentile(sup[on], 95) if run else np.nan,
                     "EXT_mean_on": ext[on].mean() if run else np.nan,
                     "DIF_mean_on": dif[on].mean() if run else np.nan,
                     "DIF_std_on": dif[on].std() if run else np.nan})
    A = pd.DataFrame(rows).set_index(["unit_id", "local_date"])
    # days with < 2 operating hours (and no start at all for ON_first/ON_last): the unit's own median (neutral)
    return A.groupby(level=0).transform(lambda c: c.fillna(c.median()))


def descriptors_loop(h: pd.DataFrame, sign: np.ndarray) -> pd.DataFrame:
    F, R = h["F"].to_numpy(dtype=float), h["R"].to_numpy(dtype=float)
    D = (F - R) * sign[:, None]
    stats = {}
    for n, X in (("F", F), ("R", R)):
        stats.update({f"{n}_mean": X.mean(1), f"{n}_std": X.std(1), f"{n}_p05": np.percentile(X, 5, axis=1),
                      f"{n}_p95": np.percentile(X, 95, axis=1), f"{n}_ramp": np.abs(np.diff(X, axis=1)).max(1)})
        if n == "F":
            stats["F_daynight"] = X[:, DAY].mean(1) - X[:, NIGHT].mean(1)
    stats.update({"D_std": D.std(1), "D_p95": np.percentile(D, 95, axis=1), "D_low": (D < 1.0).mean(1)})
    order = ["F_mean", "F_std", "F_p05", "F_p95", "F_ramp", "F_daynight",
             "R_mean", "R_std", "R_p05", "R_p95", "R_ramp", "D_std", "D_p95", "D_low"]
    return pd.DataFrame(stats, index=h.index)[order]


def near_duplicates(h: pd.DataFrame, channels: list, tol=0.1) -> list:
    """Pairs of units (same site) whose hourly values differ by < tol (median abs. difference) in EVERY channel."""
    out = []
    units = list(h.index.get_level_values(0).unique())
    site = cat.set_index("unit_id").site.to_dict()
    for i, u in enumerate(units):
        for v in units[i + 1:]:
            if site[u] != site[v]:
                continue
            a, b = h.loc[u], h.loc[v]
            common = a.index.intersection(b.index)
            if len(common) < 5:
                continue
            meds = [float(np.median(np.abs(a.loc[common, c].to_numpy() - b.loc[common, c].to_numpy())))
                    for c in channels]
            if max(meds) < tol:
                out.append(f"{u} = {v} ({len(common)} common days, max median |diff| {max(meds):.2f})")
    return out


# ------------------------------------------------------------------ per class
summary, identity, sens, q5_tables, dup_lines, profiles = [], [], [], {}, {}, {}
for cls, (channels, main) in CLASSES.items():
    h, n_valid, n_gap = hourly_profiles(cls, channels)
    units = h.index.get_level_values(0).to_numpy()
    sites = np.array([cat.set_index("unit_id").site[u] for u in units])
    profiles[cls] = h
    # Q4: flat day = within-day range of the main channel (hourly means) < 1 K
    rng = h[main].max(axis=1) - h[main].min(axis=1)
    flat_share = float((rng < FLAT_K).mean())
    default = "A (descriptors)" if flat_share > 0.5 else "B (shape)"
    # B
    Bu, Bg = scale_B(h, channels, "unit"), scale_B(h, channels, "global")
    Zu, k_u, var_u = pca_k(Bu.to_numpy())
    Zg, k_g, var_g = pca_k(Bg.to_numpy())
    # A
    if cls == "ahu":
        A = descriptors_ahu(h)
    else:
        sign = np.array([-1.0 if cat.set_index("unit_id").dT_sign.get(u, 1) == -1 else 1.0 for u in units])
        A = descriptors_loop(h, sign)
    Au, Ag = scale_A(A, "unit"), scale_A(A, "global")
    kept, dropped = q5_prune(Au, sites)
    q5_tables[cls] = (kept, dropped)
    Au_k, Ag_k = Au[kept].to_numpy(), Ag[kept].to_numpy()
    # unit identity
    br = base_rate(units)
    for rep, Zx_u, Zx_g in (("B", Zu, Zg), ("A", Au_k, Ag_k)):
        ari_g, nn_g = unit_identity(Zx_g, units)
        ari_u, nn_u = unit_identity(Zx_u, units)
        identity.append({"class": cls, "representation": rep, "ARI_unit_global_z": round(ari_g, 2),
                         "ARI_unit_per_unit": round(ari_u, 2), "same_unit_NN_global_z": round(nn_g, 2),
                         "same_unit_NN_per_unit": round(nn_u, 2), "same_unit_NN_random": round(br, 2)})
    # sensitivity of the top 5 % (kNN proxy)
    idx = h.index
    s_Bu, s_Bg, s_Au = knn_score(Zu), knn_score(Zg), knn_score(Au_k)
    t_u, t_g = top_set(s_Bu, idx), top_set(s_Bg, idx)
    top_units = lambda t: pd.Series([u for u, _ in t]).value_counts()   # noqa: E731
    row = {"class": cls, "top_n": len(t_u),
           "units_in_top B per unit": f"{top_units(t_u).size} (max {top_units(t_u).iloc[0]} days)",
           "units_in_top B global": f"{top_units(t_g).size} (max {top_units(t_g).iloc[0]} days)",
           "J(B unit, B global)": round(jaccard(t_u, t_g), 2),
           "J(A, B) per unit": round(jaccard(top_set(s_Au, idx), t_u), 2)}
    if cls == "ahu":
        off = h["FAN"].to_numpy() <= ON_PCT
        T = np.concatenate([Bu["T_sup"].to_numpy(), Bu["T_ext"].to_numpy()], axis=1)
        off2 = np.concatenate([off, off], axis=1)
        w_off = float((T[off2] ** 2).sum() / (T ** 2).sum())
        Bgate = Bu.copy()
        for c in ("T_sup", "T_ext"):
            Bgate[c] = np.where(off, 0.0, Bu[c].to_numpy())
        Zgate, k_gate, _ = pca_k(Bgate.to_numpy())
        row["J(B, B_gated)"] = round(jaccard(top_set(s_Bu, idx), top_set(knn_score(Zgate), idx)), 2)
        ahu_off = {"share_off_hours": float(off.mean()), "weight_off_hours_in_B_temperatures": w_off,
                   "k_gated": k_gate}
    sens.append(row)
    dup_lines[cls] = near_duplicates(h, channels)
    summary.append({"class": cls, "units": int(len(np.unique(units))), "valid_unit_days": n_valid,
                    "complete_24h_profiles": len(h), "dropped_gap>3h": n_gap,
                    "flat_share_Q4": round(flat_share, 2), "default_Q4": default,
                    "B_dims": Bu.shape[1], "B_PCA_k90": k_u, "B_PCA_var": round(var_u, 2),
                    "A_features": A.shape[1], "A_after_Q5": len(kept)})
    # save (work data, not Dropbox)
    for name, df in (("B_raw", h), ("B_per_unit", Bu), ("A_raw", A), ("A_per_unit", Au)):
        out = df.copy()
        out.columns = ["_".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in out.columns]
        out.reset_index().to_parquet(DAT / f"{cls}_{name}.parquet", index=False)

S, I, J = pd.DataFrame(summary), pd.DataFrame(identity), pd.DataFrame(sens)


# ------------------------------------------------------------------ figures
def wk_mask(index) -> np.ndarray:
    return np.array([pd.Timestamp(d).dayofweek >= 5 for d in index.get_level_values(-1)])


h = profiles["ahu"]
med_on = h["FAN"].gt(ON_PCT).sum(axis=1).groupby(level=0).median().sort_values()
pick = [med_on.index[int(round(q * (len(med_on) - 1)))] for q in (0.0, 0.35, 0.7, 1.0)]
pick = list(dict.fromkeys(pick))
fig, axes = plt.subplots(2, len(pick), figsize=(3.3 * len(pick), 5.2), sharex=True)
for j, u in enumerate(pick):
    g = h.loc[u]
    we = wk_mask(g.index)
    for (d, r), w in zip(g.iterrows(), we):
        col = "#e6550d" if w else "#3182bd"
        axes[0, j].plot(range(24), r["T_sup"].values, lw=0.7, alpha=0.6, color=col)
        axes[1, j].plot(range(24), r["FAN"].values, lw=0.7, alpha=0.6, color=col)
    axes[0, j].set_title(f"{u}\nmedian {med_on[u]:.0f} h fan on", fontsize=8)
axes[0, 0].set_ylabel("supply air T_sup (°C)")
axes[1, 0].set_ylabel("supply fan FAN (%)")
for a in axes[1]:
    a.set_xlabel("local hour")
    a.set_xticks(range(0, 25, 6))
fig.suptitle("AHU: one line per valid day on the same local 24-hour grid (blue = weekday, orange = weekend)",
             fontsize=9)
fig.tight_layout()
fig.savefig(REP / "ahu_daily_profiles.png", dpi=130)
plt.close(fig)

# raw vs per-unit scaled: median weekday T_sup profile of every AHU
Bu_ahu = scale_B(h, CLASSES["ahu"][0], "unit")
wd = ~wk_mask(h.index)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for u in h.index.get_level_values(0).unique():
    m = (h.index.get_level_values(0) == u) & wd
    if m.sum() == 0:
        continue
    axes[0].plot(range(24), h.loc[m, "T_sup"].median().values, lw=1, alpha=0.8)
    axes[1].plot(range(24), Bu_ahu.loc[m, "T_sup"].median().values, lw=1, alpha=0.8)
axes[0].set_title("raw: level differs by unit (setpoint, location)", fontsize=9)
axes[1].set_title("per-unit robust scaling: shape kept, unit level removed", fontsize=9)
axes[0].set_ylabel("T_sup (°C)")
axes[1].set_ylabel("T_sup scaled (unit median = 0)")
for a in axes:
    a.set_xlabel("local hour")
    a.set_xticks(range(0, 25, 6))
fig.suptitle("Median weekday supply-air profile, one line per AHU", fontsize=9)
fig.tight_layout()
fig.savefig(REP / "ahu_scaling_raw_vs_unit.png", dpi=130)
plt.close(fig)

# water loops: one active heating loop, one mostly inactive heating loop, one cooling loop
act = ud[ud.valid & (ud.status == "ok")].groupby("unit_id").active.mean()
hl = [u for u in act.index if u in set(profiles["heating_loop"].index.get_level_values(0))]
cl = [u for u in act.index if u in set(profiles["cooling_loop"].index.get_level_values(0))]
show = [("heating, mostly active", act[hl].idxmax(), "heating_loop"),
        ("heating, mostly inactive", act[hl].idxmin(), "heating_loop"),
        ("cooling", act[cl].idxmax(), "cooling_loop")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
for a, (lab, u, c) in zip(axes, show):
    g = profiles[c].loc[u]
    for _, r in g.iterrows():
        a.plot(range(24), r["F"].values, lw=0.7, alpha=0.5, color="#de2d26")
        a.plot(range(24), r["R"].values, lw=0.7, alpha=0.5, color="#3182bd")
    a.set_title(f"{lab}: {u}\nactive on {act[u]:.0%} of valid days", fontsize=8)
    a.set_xlabel("local hour")
    a.set_xticks(range(0, 25, 6))
axes[0].set_ylabel("°C  (red = flow F, blue = return R)")
fig.tight_layout()
fig.savefig(REP / "loop_daily_profiles.png", dpi=130)
plt.close(fig)

# unit identity
fig, ax = plt.subplots(figsize=(8, 3.2))
lab = [f"{r['class']}\n{r['representation']}" for _, r in I.iterrows()]
xx = np.arange(len(I))
ax.bar(xx - 0.2, I.same_unit_NN_global_z, 0.4, label="global z-score", color="#bdbdbd")
ax.bar(xx + 0.2, I.same_unit_NN_per_unit, 0.4, label="per-unit robust scaling", color="#3182bd")
ax.scatter(xx, I.same_unit_NN_random, marker="_", s=400, color="k", label="random mixing", zorder=3)
ax.set_xticks(xx)
ax.set_xticklabels(lab, fontsize=8)
ax.set_ylabel("share of 5 nearest\nneighbours from same unit")
ax.set_ylim(0, 1)
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(REP / "unit_identity.png", dpi=130)
plt.close(fig)

# weekday vs weekend fan schedule
fig, ax = plt.subplots(figsize=(7, 3))
we_all = wk_mask(h.index)
for flag, lab_ in ((False, "weekday"), (True, "weekend")):
    ax.plot(range(24), h.loc[we_all == flag, "FAN"].median().values, marker="o", ms=3,
            label=f"{lab_} (median of all AHU-days)")
ax.set_xlabel("local hour")
ax.set_ylabel("supply fan (%)")
ax.set_xticks(range(0, 25, 3))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(REP / "ahu_schedule_weekday_weekend.png", dpi=130)
plt.close(fig)


# ------------------------------------------------------------------ markdown
def md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    return "\n".join([head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


L = ["# AP2 preview — comparable daily profiles\n",
     "Preview for the status meeting; parameters follow Methodology Plan v2 (AP2.1–AP2.6) but are not frozen. "
     "Input: AP1 tables (valid unit-days of units with status 'ok').\n",
     "## 1. Profiles per class\n", md(S),
     "\n'flat_share_Q4' = share of days whose main channel (AHU: T_sup, loops: F) varies < 1 K within the day "
     "(hourly means). Q4: > 50 % flat → default A, else B. Both representations are computed for RQ1.\n",
     "## 2. Does the profile compare days, or just units?\n", md(I),
     "\nARI between k-means (k = number of units) and the unit label; 'same_unit_NN' = share of a day's 5 nearest "
     "neighbours that come from the same unit ('random' = expected share if days were mixed at random). "
     "High values mean the representation mostly encodes *which unit* a day belongs to.\n",
     "![identity](unit_identity.png)\n",
     "## 3. How much do the choices change the top 5 %? (kNN-distance proxy, not a study detector)\n", md(J),
     "\n'units_in_top' = number of distinct units among the top 5 % (and the most days from one unit). "
     "Jaccard = overlap of the 5 % most isolated unit-days between two variants (1 = same days).\n"]
a_ = ahu_off
L.append(f"AHU fan-off hours: {a_['share_off_hours']:.0%} of all hours on valid AHU-days. They carry "
         f"{a_['weight_off_hours_in_B_temperatures']:.0%} of the squared (scaled) air-temperature deviations in B. "
         "'B_gated' sets the scaled air temperatures to the unit median while the fan is off (same logic as the "
         "'on-only' descriptors of A).\n")
L.append("## 4. Q5 — redundant descriptors (|ρ| ≥ 0.8 at every site)\n")
for cls, (kept, dropped) in q5_tables.items():
    L.append(f"**{cls}**: kept {len(kept)} — {', '.join(kept)}\n")
    L.append((md(dropped) if len(dropped) else "nothing dropped") + "\n")
L.append("## 5. Near-duplicate units (same site, every channel differs by < 0.1 in median)\n")
for cls, lines in dup_lines.items():
    L.append(f"- {cls}: " + ("; ".join(lines) if lines else "none"))
L += ["\n## 6. Figures\n", "![ahu](ahu_daily_profiles.png)\n", "![scaling](ahu_scaling_raw_vs_unit.png)\n",
      "![loops](loop_daily_profiles.png)\n", "![schedule](ahu_schedule_weekday_weekend.png)\n"]
(REP / "AP2_preview.md").write_text("\n".join(L), encoding="utf-8")
print(S.to_string(index=False))
print(I.to_string(index=False))
print(J.to_string(index=False))
print(ahu_off)
for cls, (kept, dropped) in q5_tables.items():
    print(cls, "kept", kept)
    print(dropped.to_string(index=False) if len(dropped) else "  nothing dropped")
for cls, lines in dup_lines.items():
    print(cls, "duplicates:", lines)
print("report:", REP / "AP2_preview.md")
