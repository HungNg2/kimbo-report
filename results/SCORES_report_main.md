# Scores report — class `ahu`, run `student`

Pre-registration commit `95f8e9d8ec`. Default representation **B**; `iforest_other` = Isolation Forest on representation A (RQ1). Aggregates only; the candidate list stays in scores.parquet on K: and goes into the review package.

Unit-days in the AP2 output: 2614; left out of every fit and score because they have no reference (`no_reference`, all 0 after filling): **23**; scored: 2591; eligible: 2038; N_stat = max(5, ⌊0.05·n + 0.5⌋) = **102** per method.

Not eligible because of `gap_adjacent` (selection.not_eligible_if, C-14, D-71; scored, never a candidate): **24** unit-days; of them at or above each method's cut score (they rank among the top-N scores, about what the rule kept out of the list; descriptive only): kmeans 0, iforest 0, lof 0, hbos 0, iforest_other 0.

Unit-days and eligible days per site (fits, N_stat and top-N are per class: only this class's days):

| site | units | unit_days | eligible |
|---|---|---|---|
| 10018 | 13 | 1792 | 1374 |
| 10026 | 8 | 752 | 631 |
| 10028 | 2 | 70 | 33 |

## 1. AP3.1 — choice of k

| k | silhouette | calinski_harabasz | davies_bouldin | pick |
|---|---|---|---|---|
| 2 | 0.708 | 1765.773 | 0.618 | CD |
| 3 | 0.717 | 1364.507 | 0.693 | S |
| 4 | 0.322 | 1188.826 | 1.164 |  |
| 5 | 0.282 | 1019.415 | 1.243 |  |
| 6 | 0.297 | 908.649 | 1.177 |  |
| 7 | 0.291 | 831.246 | 1.197 |  |
| 8 | 0.294 | 781.134 | 1.105 |  |

Chosen k = **2** (S = silhouette, C = Calinski–Harabasz, D = Davies–Bouldin pick).

## 2. AP3.2–AP3.3 — rarity criterion over the seeds

| condition | seeds | small_members_min | small_members_median | small_members_max |
|---|---|---|---|---|
| beta | 20 | 163 | 163.0 | 163 |

Cluster sizes at seed 0: [2428, 163]; large clusters b = 1.

Each seed runs k-means with n_init = 50 restarts, so the seed-to-seed stability (AP3.3, AP5.3) is high almost by construction; the text says so.

## 3. AP4 checks

- LOF: primary score on the 2036 unique rows, mapped back (555 rows identical to another row); per-row LOF (column `lof_per_row`, sensitivity) has 21738 neighbour pairs at distance 0.
- HBOS (own) vs PyOD HBOS(n_bins=10): Spearman ρ = 0.991.

## 4. Candidates and episodes per method

| method | candidates | episodes | units_with_candidates | max_candidates_one_unit |
|---|---|---|---|---|
| kmeans | 102 | 45 | 16 | 18 |
| iforest | 102 | 50 | 13 | 20 |
| lof | 102 | 59 | 17 | 18 |
| hbos | 102 | 53 | 14 | 20 |
| iforest_other | 102 | 40 | 18 | 10 |

Candidates per site:

| site | kmeans | iforest | lof | hbos | iforest_other |
|---|---|---|---|---|---|
| 10018 | 39 | 26 | 40 | 29 | 67 |
| 10026 | 63 | 76 | 62 | 73 | 35 |

## 5. Overlap (AP5.2, preview)

Jaccard of the top-N sets (days):

| method | kmeans | iforest | lof | hbos | iforest_other |
|---|---|---|---|---|---|
| kmeans | 1.0 | 0.619 | 0.468 | 0.606 | 0.146 |
| iforest | 0.619 | 1.0 | 0.489 | 0.838 | 0.166 |
| lof | 0.468 | 0.489 | 1.0 | 0.489 | 0.153 |
| hbos | 0.606 | 0.838 | 0.489 | 1.0 | 0.153 |
| iforest_other | 0.146 | 0.166 | 0.153 | 0.153 | 1.0 |

Spearman ρ between the scores (eligible days):

| method | kmeans | iforest | lof | hbos | iforest_other |
|---|---|---|---|---|---|
| kmeans | 1.0 | 0.92 | 0.602 | 0.853 | 0.495 |
| iforest | 0.92 | 1.0 | 0.711 | 0.946 | 0.51 |
| lof | 0.602 | 0.711 | 1.0 | 0.689 | 0.462 |
| hbos | 0.853 | 0.946 | 0.689 | 1.0 | 0.474 |
| iforest_other | 0.495 | 0.51 | 0.462 | 0.474 | 1.0 |

## 6. What to send back

This report as it is (counts and overlap only).
