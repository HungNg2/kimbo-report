"""AP3/AP4 detector tests and the AP4/AP6.1 selection rules, on synthetic data only.
Run with `python tests/test_ap34.py`."""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kimbo_ba.detectors import (choose_k, cluster_split, ucblof, kmeans_rarity, iforest, lof,  # noqa: E402
                                lof_unique_rows, hbos)
from kimbo_ba.select import top_n_size, select_top, episodes                                   # noqa: E402


def blobs(seed=0, sizes=(120, 100, 80), centers=((0, 0), (8, 0), (0, 8)), sd=0.6):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, sd, (n, 2)) for n, c in zip(sizes, centers)])


def with_outlier(X, point=(30.0, 30.0)):
    return np.vstack([X, np.asarray(point)[None, :]])


# ---------------------------------------------------------------- AP3.1 choice of k
def test_three_indices_vote_for_three_clear_clusters():
    k, votes = choose_k(blobs(), (2, 8), n_init=10, seed=0)
    assert k == 3, votes
    assert set(votes.columns) >= {"k", "silhouette", "calinski_harabasz", "davies_bouldin"}


# ---------------------------------------------------------------- AP3.2 rarity criterion
def test_split_prefers_the_index_meeting_both_conditions_like_pyod():
    assert cluster_split([50, 45, 3, 2], 0.95, 5, "pyod") == (2, "alpha+beta")
    assert cluster_split([60, 10, 9, 1], 0.95, 5, "pyod") == (3, "alpha+beta")


def test_split_rule_first_takes_the_first_index_meeting_either_condition():
    assert cluster_split([60, 10, 9, 1], 0.95, 5, "first") == (1, "beta")


def test_no_valid_split_makes_every_cluster_large():
    assert cluster_split([30, 30, 30], 0.95, 5, "pyod") == (3, "none")


def test_ucblof_matches_pyod_cblof_on_the_same_partition():
    from sklearn.cluster import KMeans
    from pyod.models.cblof import CBLOF
    X = blobs(sizes=(200, 150, 6), centers=((0, 0), (10, 0), (5, 9)))
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    own, info = ucblof(X, km.labels_, km.cluster_centers_, 0.95, 5, "pyod")
    ref = CBLOF(n_clusters=3, alpha=0.95, beta=5, use_weights=False,
                clustering_estimator=KMeans(n_clusters=3, n_init=10, random_state=0)).fit(X).decision_scores_
    assert np.allclose(own, ref), np.abs(own - ref).max()
    assert info["n_small_members"] == 6


def test_ucblof_without_small_clusters_is_distance_to_own_centre():
    X = blobs(sizes=(100, 100, 100))
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    s, info = ucblof(X, km.labels_, km.cluster_centers_, 0.95, 5, "pyod")
    own = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    assert info["condition"] == "none" and np.allclose(s, own)


def test_kmeans_rarity_is_the_median_over_seeds_and_ranks_an_outlier_first():
    X = with_outlier(blobs())
    s, per_seed, small_count = kmeans_rarity(X, 3, seeds=range(3), n_init=10, alpha=0.95, beta=5, rule="pyod")
    assert int(np.argmax(s)) == len(X) - 1
    assert len(per_seed) == 3 and len(small_count) == len(X)


# ---------------------------------------------------------------- AP4
def test_iforest_is_deterministic_and_ranks_an_outlier_first():
    X = with_outlier(blobs())
    a, b = iforest(X, 100, 256, seeds=range(3)), iforest(X, 100, 256, seeds=range(3))
    assert np.array_equal(a, b) and int(np.argmax(a)) == len(X) - 1


def test_lof_takes_the_maximum_over_minpts_and_reports_duplicates():
    from sklearn.neighbors import LocalOutlierFactor
    X = with_outlier(blobs())
    X = np.vstack([X, np.repeat(X[:1], 4, axis=0)])           # four copies of the first row
    s, info = lof(X, (10, 20))
    single = -LocalOutlierFactor(n_neighbors=10).fit(X).negative_outlier_factor_
    assert np.all(s >= single - 1e-12) and int(np.argmax(s)) == 300
    assert info["duplicate_rows"] == 4 and info["zero_distance_neighbours"] > 0


def central_cloud_with_identical_rows(n_dup=40, seed=0):
    """600 N(0,1) rows, three planted outliers (rows 600-602) and n_dup identical rows at the centre."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(size=(600, 2)), [[7, 7], [-7, 7], [7, -7]], np.zeros((n_dup, 2))])


def test_lof_on_unique_rows_keeps_identical_rows_from_pushing_central_rows_into_top_n():
    """Regression (advisor review 11.12, finding 1): with >= MinPts identical rows, per-row LOF gives the rows
    next to them lrd = 1/(0 + 1e-10) and an LOF of about 1e10, so the most normal days head the top-N."""
    X = central_cloud_with_identical_rows()
    r = np.linalg.norm(X, axis=1)
    n = top_n_size(len(X))
    per_row, _ = lof(X, (10, 20, 30, 40))
    assert (r[np.argsort(-per_row)[:n]] < 1).sum() > 5, "the synthetic case must show the flaw"
    s, info = lof_unique_rows(X, (10, 20, 30, 40))
    top = np.argsort(-s)[:n]
    assert (r[top] < 1).sum() == 0, "no near-centre row may enter the LOF top-N"
    assert set(range(600, 603)) <= set(top.tolist())
    assert np.allclose(s[-40:], s[-1]), "identical rows share the score of their unique row"
    assert info["duplicate_rows"] == 39 and info["unique_rows"] == len(X) - 39


def test_lof_on_unique_rows_equals_per_row_lof_without_duplicates():
    X = with_outlier(blobs())
    a, _ = lof(X, (10, 20))
    b, info = lof_unique_rows(X, (10, 20))
    assert np.allclose(a, b) and info["duplicate_rows"] == 0


def test_hbos_formula_with_one_bin_per_value():
    X = np.array([[0.0], [0.0], [0.0], [1.0]])               # 2 distinct values -> 2 value bins
    s = hbos(X, n_bins=10, max_value_bins=10)
    assert np.allclose(s, [-np.log(4 / 6)] * 3 + [-np.log(2 / 6)])


def test_hbos_ignores_constant_features():
    X = blobs()
    a = hbos(X, 10, 10)
    b = hbos(np.hstack([X, np.full((len(X), 1), 3.0)]), 10, 10)
    assert np.allclose(a, b)


def test_hbos_ranks_like_pyod_on_continuous_features():
    from pyod.models.hbos import HBOS
    rng = np.random.default_rng(3)
    X = np.hstack([rng.normal(size=(800, 3)), rng.gamma(2.0, size=(800, 2))])
    own = hbos(X, 10, 10)
    ref = HBOS(n_bins=10).fit(X).decision_scores_
    rho = pd.Series(own).corr(pd.Series(ref), method="spearman")
    assert rho >= 0.95, rho


# ---------------------------------------------------------------- top-N and episodes
def test_top_n_size():
    assert top_n_size(40) == 5 and top_n_size(100) == 5 and top_n_size(300) == 15 and top_n_size(2292) == 115


def test_select_top_skips_ineligible_days_and_breaks_ties_by_a_fixed_key():
    n = 100                                              # 99 eligible -> N = max(5, 5)
    units = np.array([f"u{i % 4}" for i in range(n)])
    dates = np.array([date(2026, 6, 1) + timedelta(days=i // 4) for i in range(n)])
    score = np.zeros(n)
    score[:3] = 10.0                                     # three clear winners
    eligible = np.ones(n, bool)
    eligible[0] = False                                  # warm-up day: never a candidate
    sel = select_top(score, units, dates, eligible)
    assert sel.sum() == 5 and not sel[0] and sel[1] and sel[2]
    perm = np.random.default_rng(0).permutation(n)
    sel2 = select_top(score[perm], units[perm], dates[perm], eligible[perm])
    assert set(zip(units[sel], dates[sel])) == set(zip(units[perm][sel2], dates[perm][sel2])), \
        "ties must not depend on row order"


def test_episodes_break_at_every_calendar_day_that_is_not_a_candidate():
    d = lambda i: date(2026, 6, i)                       # noqa: E731
    cand = pd.DataFrame({"unit_id": ["u", "u", "u", "u", "u", "v"],
                         "local_date": [d(1), d(2), d(3), d(5), d(7), d(2)],
                         "score": [1.0, 3.0, 2.0, 4.0, 1.5, 9.0]})
    e = episodes(cand)
    assert len(e) == 4
    first = e[(e.unit_id == "u") & (e.start == d(1))].iloc[0]
    assert first.end == d(3) and first.n_days == 3 and first.score == 3.0 and first.peak_date == d(2)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                           # report every failure, not only the first
            failed += 1
            print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
