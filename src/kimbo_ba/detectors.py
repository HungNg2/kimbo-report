"""AP3/AP4: the four detectors. Every function returns scores where HIGHER means MORE anomalous.

AP3 (Methodology Plan v2, AP3.1-AP3.3; D-36)
  choose_k       k in 2..8, KMeans(n_init=50, lloyd), seed 0; silhouette (max), Calinski-Harabasz (max),
                 Davies-Bouldin (min) vote; k with >= 2 votes, three different picks -> smallest of them
  ucblof         rarity criterion of uCBLOF [11] on a fixed partition: clusters sorted by size; large = the first
                 b clusters, small = the rest; score = distance to the own centre (large) or to the nearest large
                 centre (small); no valid split -> every cluster is large (no frequency-based rarity)
  kmeans_rarity  k fixed, seeds 0..19, final score = median over seeds of the per-seed uCBLOF score
AP4 (D-36)
  iforest        100 trees, psi = 256, all features, no bootstrap, median over seeds of -score_samples
  lof            LOF on the training set, maximum over MinPts in {10, 20, 30, 40}; duplicates reported
  lof_unique_rows  the same on the unique rows, mapped back: the primary LOF score (decided 11.12.2026)
  hbos           own implementation: <= 10 distinct values -> one bin per value, else 10 equal-width bins over
                 the observed range (right end included); constant features dropped;
                 score = -sum_j log((c_j + 1) / (n + B_j))
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors


def _kmeans(k: int, n_init: int, seed: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=n_init, algorithm="lloyd", random_state=seed)


def choose_k(X, k_range, n_init: int = 50, seed: int = 0):
    """AP3.1. Returns (k, table with the three indices per k and the pick of each index)."""
    rows = []
    for k in range(k_range[0], k_range[1] + 1):
        lab = _kmeans(k, n_init, seed).fit_predict(X)
        rows.append({"k": k, "silhouette": silhouette_score(X, lab), "calinski_harabasz": calinski_harabasz_score(X, lab),
                     "davies_bouldin": davies_bouldin_score(X, lab)})
    t = pd.DataFrame(rows)
    picks = [int(t.k[t.silhouette.idxmax()]), int(t.k[t.calinski_harabasz.idxmax()]),
             int(t.k[t.davies_bouldin.idxmin()])]
    k, n = Counter(picks).most_common(1)[0]
    if n < 2:
        k = min(picks)
    t["pick"] = ["".join(x for x, p in zip(("S", "C", "D"), picks) if p == kk) for kk in t.k]
    return int(k), t


def cluster_split(sizes, alpha: float, beta: float, rule: str = "pyod"):
    """Number b of large clusters for cluster sizes (sorted here in decreasing order) and the condition met.
    alpha condition: the b largest clusters hold >= alpha * n days; beta condition: |C_b| / |C_b+1| >= beta.
    rule 'pyod' (as PyOD CBLOF): the first b meeting both, else the first meeting alpha, else the first meeting
    beta; rule 'first': the first b meeting either. No b < k meets a condition -> (k, 'none'): all large."""
    s = np.sort(np.asarray(sizes, dtype=float))[::-1]
    n, k = s.sum(), len(s)
    a = [i for i in range(1, k) if s[:i].sum() >= alpha * n]
    b = [i for i in range(1, k) if s[i] > 0 and s[i - 1] / s[i] >= beta]
    if rule == "first":
        both = sorted(set(a) | set(b))
        if both:
            i = both[0]
            return i, "alpha+beta" if (i in a and i in b) else ("alpha" if i in a else "beta")
        return k, "none"
    if rule != "pyod":
        raise ValueError(f"unknown split rule {rule!r}")
    inter = sorted(set(a) & set(b))
    if inter:
        return inter[0], "alpha+beta"
    if a:
        return a[0], "alpha"
    if b:
        return b[0], "beta"
    return k, "none"


def ucblof(X, labels, centers, alpha: float, beta: float, rule: str = "pyod"):
    """AP3.2 on one partition. Returns (scores, info)."""
    X, labels, centers = np.asarray(X, float), np.asarray(labels), np.asarray(centers, float)
    sizes = np.bincount(labels, minlength=len(centers))
    order = np.argsort(-sizes, kind="stable")
    b, cond = cluster_split(sizes, alpha, beta, rule)
    large, small = order[:b], order[b:]
    s = np.linalg.norm(X - centers[labels], axis=1)
    in_small = np.isin(labels, small)
    if in_small.any():
        d = np.linalg.norm(X[in_small][:, None, :] - centers[large][None, :, :], axis=2)
        s[in_small] = d.min(axis=1)
    info = {"sizes_sorted": sizes[order].tolist(), "b": int(b), "condition": cond,
            "small_labels": small.tolist(), "n_small_members": int(in_small.sum())}
    return s, info


def kmeans_rarity(X, k: int, seeds, n_init: int, alpha: float, beta: float, rule: str):
    """AP3.3. Returns (median score over seeds, one row per seed, number of seeds in which a day sat in a small
    cluster)."""
    scores, rows = [], []
    small_count = np.zeros(len(X), int)
    for seed in seeds:
        km = _kmeans(k, n_init, seed).fit(X)
        s, info = ucblof(X, km.labels_, km.cluster_centers_, alpha, beta, rule)
        scores.append(s)
        small_count += np.isin(km.labels_, info["small_labels"])
        rows.append({"seed": seed, "sizes_sorted": info["sizes_sorted"], "b": info["b"],
                     "condition": info["condition"], "n_small_members": info["n_small_members"]})
    return np.median(np.vstack(scores), axis=0), pd.DataFrame(rows), small_count


def iforest(X, n_estimators: int, max_samples: int, seeds):
    """AP4 Isolation Forest [6]: median over seeds of -score_samples (higher = more anomalous)."""
    X = np.asarray(X, float)
    out = [-IsolationForest(n_estimators=n_estimators, max_samples=min(max_samples, len(X)), bootstrap=False,
                            random_state=seed).fit(X).score_samples(X) for seed in seeds]
    return np.median(np.vstack(out), axis=0)


def lof(X, min_pts):
    """AP4 LOF [16]: maximum over MinPts of the LOF of each training row. info: duplicate rows and neighbour
    pairs at distance 0 among the max(MinPts) nearest neighbours ([16] discusses duplicates)."""
    X = np.asarray(X, float)
    n = len(X)
    per_k = []
    for k in min_pts:
        kk = min(k, n - 1)
        per_k.append(-LocalOutlierFactor(n_neighbors=kk, metric="euclidean").fit(X).negative_outlier_factor_)
    kmax = min(max(min_pts), n - 1)
    d, _ = NearestNeighbors(n_neighbors=kmax + 1).fit(X).kneighbors(X)
    info = {"duplicate_rows": int(n - len(np.unique(X, axis=0))),
            "zero_distance_neighbours": int((d == 0).sum() - n)}
    return np.max(np.vstack(per_k), axis=0), info


def lof_unique_rows(X, min_pts):
    """Primary LOF (decided 11.12.2026 after the advisor review): LOF of lof() on the unique rows, mapped back, so
    identical rows share one score. Per-row LOF breaks with >= MinPts identical rows: their neighbours get
    lrd = 1/(0 + 1e-10) and an LOF of about 1e10 although they sit near the centre ([16] discusses duplicates).
    info: duplicate_rows, unique_rows, and the per-row diagnostics of lof() on the unique rows."""
    X = np.asarray(X, float)
    U, inv = np.unique(X, axis=0, return_inverse=True)
    s, info_u = lof(U, min_pts)
    info = {"duplicate_rows": int(len(X) - len(U)), "unique_rows": int(len(U)),
            "zero_distance_neighbours_unique": info_u["zero_distance_neighbours"]}
    return s[inv.ravel()], info


def hbos(X, n_bins: int = 10, max_value_bins: int = 10):
    """AP4 HBOS, own implementation (see the module docstring)."""
    X = np.asarray(X, float)
    n = len(X)
    score = np.zeros(n)
    for j in range(X.shape[1]):
        col = X[:, j]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        if len(uniq) <= max_value_bins:
            B = len(uniq)
            idx = np.searchsorted(uniq, col)
        else:
            B = n_bins
            edges = np.linspace(col.min(), col.max(), B + 1)
            idx = np.clip(np.searchsorted(edges, col, side="right") - 1, 0, B - 1)
        c = np.bincount(idx, minlength=B)
        score += -np.log((c[idx] + 1.0) / (n + B))
    return score
