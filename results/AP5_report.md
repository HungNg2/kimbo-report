# AP5 comparison report — class `ahu`, run `student`

Scores of pre-registration commit `95f8e9d8ec`; default representation **B**; eligible unit-days 2038; N_stat per method from run_scores.py. Aggregates only: no unit id, no unit-day, no date. No p-values (D-38); every reference below is descriptive.

## 1. AP5.2 — agreement and overlap

Spearman ρ on the eligible days: overall, and the mean of the within-unit ρ (units with ≥ 3 eligible days on which both scores vary). Jaccard of the top-N_stat lists by day and by episode (J_E = M / (E_A + E_B − M), M = one-to-one matches with IoU ≥ 0.5). `expected_overlap_days` = Σ_u a_u·b_u / n_u (two independent lists), `expected_jaccard_day` the Jaccard it implies. `null_jaccard_day_*`: method A's scores shifted within each unit by whole weeks (circular, calendar padded to whole weeks), top-N again, Jaccard with B's list, over all shifts.

| method_a | method_b | rho_overall | rho_within_unit_mean | units_within | jaccard_day | shared_days | jaccard_episode | matched | expected_overlap_days | expected_jaccard_day | shifts | units_unshifted | null_jaccard_day_median | null_jaccard_day_min | null_jaccard_day_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kmeans | iforest | 0.92 | 0.918 | 23 | 0.619 | 78 | 0.532 | 33 | 13.186 | 0.069 | 21 | 0 | 0.057 | 0.036 | 0.133 |
| kmeans | lof | 0.602 | 0.566 | 23 | 0.468 | 65 | 0.333 | 26 | 11.865 | 0.062 | 21 | 0 | 0.041 | 0.025 | 0.103 |
| kmeans | hbos | 0.853 | 0.832 | 23 | 0.606 | 77 | 0.485 | 32 | 13.123 | 0.069 | 21 | 0 | 0.057 | 0.03 | 0.121 |
| iforest | lof | 0.711 | 0.66 | 23 | 0.489 | 67 | 0.329 | 27 | 12.696 | 0.066 | 21 | 0 | 0.041 | 0.025 | 0.121 |
| iforest | hbos | 0.946 | 0.914 | 23 | 0.838 | 93 | 0.717 | 43 | 14.579 | 0.077 | 21 | 0 | 0.062 | 0.041 | 0.146 |
| lof | hbos | 0.689 | 0.638 | 23 | 0.489 | 67 | 0.333 | 28 | 12.886 | 0.067 | 21 | 0 | 0.046 | 0.025 | 0.115 |

## 2. AP5.3 — stability

Jaccard between the top-N lists of every pair of seeds (k-means, Isolation Forest) or of MinPts values (LOF). 'stable' = median ≥ 0.8, a declared convention (two sets of equal size: about 89 % shared), not a statistical result. HBOS has no seed. `max_abs_diff_to_stored`: median over the rebuilt seeds minus the stored score (0 = the same AP2 output and settings).

| method | over | lists | pairs | median | q25 | q75 | min | max | stable | max_abs_diff_to_stored |
|---|---|---|---|---|---|---|---|---|---|---|
| kmeans | seeds | 20 | 190 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | True | 0.0 |
| iforest | seeds | 20 | 190 | 0.838 | 0.805 | 0.855 | 0.714 | 0.943 | True | 0.0 |
| lof | min_pts | 4 | 6 | 0.45 | 0.261 | 0.585 | 0.207 | 0.838 | False | nan |
| hbos | deterministic | 1 | 0 | nan | nan | nan | nan | nan | None | nan |
| iforest_other | seeds | 20 | 190 | 0.821 | 0.789 | 0.838 | 0.7 | 0.907 | True | 0.0 |

k-means uses n_init = 50 restarts per seed, so its seed-to-seed stability is high almost by construction; the text says so.

## 3. AP5.4 — consensus label

Days flagged by ≥ 3 of the four methods: **81** (14 units). This is a consensus label, not ground truth: the four methods share the preprocessing and are not four independent votes [7].

Eligible days by number of methods that flag them: 1: 62, 2: 21, 3: 20, 4: 61.

Tie sensitivity at the cut: 81 consensus days if days tied at a method's cut score are left out, 81 if they are all taken in. Eligible days at the cut score per method: kmeans 1, iforest 1, lof 1, hbos 1.

Consensus days per site: 10018 22, 10026 59, 10028 0

## 4. AP5.5 — kinds of anomaly

Each candidate day is single, run (same unit flagged on the calendar day before or after) or site-wide (≥ 2 flagged units and ≥ 50 % of the site's units with an eligible day that day); exclusive, in the order site-wide > run > single. Episodes: site-wide if one of its days is, else run if ≥ 2 days.

| method | days_single | days_run | days_site_wide | episodes_single | episodes_run | episodes_site_wide |
|---|---|---|---|---|---|---|
| kmeans | 22 | 80 | 0 | 22 | 23 | 0 |
| iforest | 25 | 62 | 15 | 25 | 13 | 12 |
| lof | 44 | 58 | 0 | 44 | 15 | 0 |
| hbos | 24 | 59 | 19 | 24 | 12 | 17 |
| iforest_other | 19 | 30 | 53 | 19 | 9 | 12 |

## 5. AP5.6 — weather and calendar

Unit = site and calendar day with ≥ 1 eligible unit-day; flagged = ≥ 1 candidate unit-day of the method. Cliff's δ (flagged vs other) within site and month; 'tracks context' when |δ| ≥ 0.474 for at least one of the four temperature statistics (daily mean, daily minimum, and each minus the mean of the site's 28 days before). A δ from 1 or 2 flagged days is ±1 easily: read it with the n next to it.

Site-months labelled per method:

| method | site_months | tracks_context | site_months_without_flag |
|---|---|---|---|
| kmeans | 9 | 3 | 2 |
| iforest | 9 | 3 | 2 |
| lof | 9 | 3 | 2 |
| hbos | 9 | 1 | 2 |
| iforest_other | 9 | 4 | 1 |

Weekend, public holiday and possible regional holiday among flagged and other site-days:

| method | flagged_days | other_days | flagged_weekend | flagged_holiday | flagged_possible_regional_holiday | other_weekend | other_holiday | other_possible_regional_holiday |
|---|---|---|---|---|---|---|---|---|
| kmeans | 76 | 159 | 0.211 | 0.013 | 0.0 | 0.333 | 0.006 | 0.0 |
| iforest | 65 | 170 | 0.185 | 0.015 | 0.0 | 0.335 | 0.006 | 0.0 |
| lof | 76 | 159 | 0.303 | 0.026 | 0.0 | 0.289 | 0.0 | 0.0 |
| hbos | 69 | 166 | 0.203 | 0.014 | 0.0 | 0.331 | 0.006 | 0.0 |
| iforest_other | 50 | 185 | 0.32 | 0.0 | 0.0 | 0.286 | 0.011 | 0.0 |

Flagged site-days per month (did the trailing window stop the flags from piling up in the season change?):

| month | site_days | kmeans | iforest | lof | hbos | iforest_other |
|---|---|---|---|---|---|---|
| 2026-06 | 16 | 0 | 0 | 0 | 0 | 1 |
| 2026-07 | 31 | 4 | 4 | 1 | 3 | 6 |
| 2026-08 | 51 | 20 | 15 | 16 | 15 | 12 |
| 2026-09 | 60 | 21 | 17 | 22 | 21 | 13 |
| 2026-10 | 77 | 31 | 29 | 37 | 30 | 18 |

<details><summary>Cliff's δ per site and month — kmeans</summary>

| site | month | flagged | other | delta_T_out_mean | delta_T_out_min | delta_dT_out_mean_28 | delta_dT_out_min_28 | tracks_context |
|---|---|---|---|---|---|---|---|---|
| 10018 | 2026-06 | 0 | 16 | nan | nan | nan | nan | False |
| 10018 | 2026-07 | 4 | 27 | -0.241 | 0.185 | -0.241 | 0.167 | False |
| 10018 | 2026-08 | 15 | 16 | -0.142 | -0.133 | -0.192 | -0.208 | False |
| 10018 | 2026-09 | 7 | 23 | -0.366 | -0.516 | -0.093 | -0.491 | True |
| 10018 | 2026-10 | 11 | 19 | -0.072 | -0.139 | 0.1 | 0.072 | False |
| 10026 | 2026-08 | 5 | 15 | -0.227 | -0.507 | -0.307 | -0.52 | True |
| 10026 | 2026-09 | 14 | 16 | 0.259 | -0.192 | 0.571 | 0.062 | True |
| 10026 | 2026-10 | 20 | 10 | 0.03 | -0.25 | -0.03 | -0.31 | False |
| 10028 | 2026-10 | 0 | 17 | nan | nan | nan | nan | False |

</details>

<details><summary>Cliff's δ per site and month — iforest</summary>

| site | month | flagged | other | delta_T_out_mean | delta_T_out_min | delta_dT_out_mean_28 | delta_dT_out_min_28 | tracks_context |
|---|---|---|---|---|---|---|---|---|
| 10018 | 2026-06 | 0 | 16 | nan | nan | nan | nan | False |
| 10018 | 2026-07 | 4 | 27 | 0.148 | 0.481 | 0.167 | 0.463 | True |
| 10018 | 2026-08 | 10 | 21 | -0.8 | -0.733 | -0.876 | -0.829 | True |
| 10018 | 2026-09 | 2 | 28 | 0.107 | 0.286 | 0.071 | 0.393 | False |
| 10018 | 2026-10 | 9 | 21 | -0.058 | -0.016 | 0.111 | 0.153 | False |
| 10026 | 2026-08 | 5 | 15 | 0.68 | 0.2 | 0.52 | 0.093 | True |
| 10026 | 2026-09 | 15 | 15 | 0.156 | -0.284 | 0.467 | -0.022 | False |
| 10026 | 2026-10 | 20 | 10 | 0.15 | -0.28 | 0.07 | -0.36 | False |
| 10028 | 2026-10 | 0 | 17 | nan | nan | nan | nan | False |

</details>

<details><summary>Cliff's δ per site and month — lof</summary>

| site | month | flagged | other | delta_T_out_mean | delta_T_out_min | delta_dT_out_mean_28 | delta_dT_out_min_28 | tracks_context |
|---|---|---|---|---|---|---|---|---|
| 10018 | 2026-06 | 0 | 16 | nan | nan | nan | nan | False |
| 10018 | 2026-07 | 1 | 30 | -0.533 | -0.667 | -0.533 | -0.467 | True |
| 10018 | 2026-08 | 10 | 21 | -0.8 | -0.743 | -0.857 | -0.848 | True |
| 10018 | 2026-09 | 6 | 24 | -0.375 | -0.125 | -0.403 | -0.153 | False |
| 10018 | 2026-10 | 17 | 13 | -0.222 | -0.222 | -0.321 | -0.249 | False |
| 10026 | 2026-08 | 6 | 14 | 0.143 | 0.345 | 0.214 | 0.31 | False |
| 10026 | 2026-09 | 16 | 14 | 0.223 | -0.049 | 0.562 | 0.196 | True |
| 10026 | 2026-10 | 20 | 10 | 0.26 | 0.07 | 0.22 | 0.05 | False |
| 10028 | 2026-10 | 0 | 17 | nan | nan | nan | nan | False |

</details>

<details><summary>Cliff's δ per site and month — hbos</summary>

| site | month | flagged | other | delta_T_out_mean | delta_T_out_min | delta_dT_out_mean_28 | delta_dT_out_min_28 | tracks_context |
|---|---|---|---|---|---|---|---|---|
| 10018 | 2026-06 | 0 | 16 | nan | nan | nan | nan | False |
| 10018 | 2026-07 | 3 | 28 | -0.357 | 0.262 | -0.167 | 0.262 | False |
| 10018 | 2026-08 | 10 | 21 | -0.8 | -0.733 | -0.876 | -0.829 | True |
| 10018 | 2026-09 | 6 | 24 | 0.111 | -0.083 | 0.458 | 0.153 | False |
| 10018 | 2026-10 | 9 | 21 | -0.058 | -0.016 | 0.111 | 0.153 | False |
| 10026 | 2026-08 | 5 | 15 | 0.413 | 0.013 | 0.173 | -0.147 | False |
| 10026 | 2026-09 | 15 | 15 | 0.156 | -0.284 | 0.467 | -0.022 | False |
| 10026 | 2026-10 | 21 | 9 | 0.016 | -0.344 | -0.058 | -0.418 | False |
| 10028 | 2026-10 | 0 | 17 | nan | nan | nan | nan | False |

</details>

<details><summary>Cliff's δ per site and month — iforest_other</summary>

| site | month | flagged | other | delta_T_out_mean | delta_T_out_min | delta_dT_out_mean_28 | delta_dT_out_min_28 | tracks_context |
|---|---|---|---|---|---|---|---|---|
| 10018 | 2026-06 | 1 | 15 | -0.333 | 0.6 | -0.333 | 0.067 | True |
| 10018 | 2026-07 | 6 | 25 | -0.267 | 0.693 | -0.173 | 0.533 | True |
| 10018 | 2026-08 | 8 | 23 | -0.75 | -0.63 | -0.826 | -0.739 | True |
| 10018 | 2026-09 | 5 | 25 | -0.952 | -0.984 | -0.744 | -1.0 | True |
| 10018 | 2026-10 | 5 | 25 | -0.152 | -0.104 | -0.376 | -0.136 | False |
| 10026 | 2026-08 | 4 | 16 | 0.125 | 0.266 | 0.062 | 0.25 | False |
| 10026 | 2026-09 | 8 | 22 | 0.011 | 0.102 | -0.114 | 0.08 | False |
| 10026 | 2026-10 | 13 | 17 | 0.176 | -0.24 | 0.059 | -0.348 | False |
| 10028 | 2026-10 | 0 | 17 | nan | nan | nan | nan | False |

</details>

The share of top-N unit-days with the fan running outside the current operating schedule is dropped (D-64: only the current schedules exist, context only).

## 6. AP5.7 — events (descriptive)

Share of candidate unit-days with an AP1 event (fault, alarm, maintenance channel) touching that local day, against the other eligible unit-days, per event category. Events are not labels; AHU channels only (D-65).

| method | category | candidate_days | candidates_with_event | candidate_share | other_days | other_with_event | other_share |
|---|---|---|---|---|---|---|---|
| kmeans | any | 102 | 55 | 0.539 | 1936 | 916 | 0.473 |
| kmeans | airflow controller | 102 | 4 | 0.039 | 1936 | 97 | 0.05 |
| kmeans | damper | 102 | 0 | 0.0 | 1936 | 0 | 0.0 |
| kmeans | fan | 102 | 0 | 0.0 | 1936 | 228 | 0.118 |
| kmeans | filter | 102 | 0 | 0.0 | 1936 | 13 | 0.007 |
| kmeans | fire damper | 102 | 4 | 0.039 | 1936 | 13 | 0.007 |
| kmeans | frost protection | 102 | 12 | 0.118 | 1936 | 21 | 0.011 |
| kmeans | maintenance | 102 | 1 | 0.01 | 1936 | 209 | 0.108 |
| kmeans | pump | 102 | 0 | 0.0 | 1936 | 111 | 0.057 |
| kmeans | smoke detector | 102 | 1 | 0.01 | 1936 | 17 | 0.009 |
| kmeans | unspecified | 102 | 51 | 0.5 | 1936 | 727 | 0.376 |
| iforest | any | 102 | 50 | 0.49 | 1936 | 921 | 0.476 |
| iforest | airflow controller | 102 | 3 | 0.029 | 1936 | 98 | 0.051 |
| iforest | damper | 102 | 0 | 0.0 | 1936 | 0 | 0.0 |
| iforest | fan | 102 | 1 | 0.01 | 1936 | 227 | 0.117 |
| iforest | filter | 102 | 0 | 0.0 | 1936 | 13 | 0.007 |
| iforest | fire damper | 102 | 3 | 0.029 | 1936 | 14 | 0.007 |
| iforest | frost protection | 102 | 13 | 0.127 | 1936 | 20 | 0.01 |
| iforest | maintenance | 102 | 1 | 0.01 | 1936 | 209 | 0.108 |
| iforest | pump | 102 | 0 | 0.0 | 1936 | 111 | 0.057 |
| iforest | smoke detector | 102 | 0 | 0.0 | 1936 | 18 | 0.009 |
| iforest | unspecified | 102 | 44 | 0.431 | 1936 | 734 | 0.379 |
| lof | any | 102 | 51 | 0.5 | 1936 | 920 | 0.475 |
| lof | airflow controller | 102 | 4 | 0.039 | 1936 | 97 | 0.05 |
| lof | damper | 102 | 0 | 0.0 | 1936 | 0 | 0.0 |
| lof | fan | 102 | 2 | 0.02 | 1936 | 226 | 0.117 |
| lof | filter | 102 | 0 | 0.0 | 1936 | 13 | 0.007 |
| lof | fire damper | 102 | 2 | 0.02 | 1936 | 15 | 0.008 |
| lof | frost protection | 102 | 11 | 0.108 | 1936 | 22 | 0.011 |
| lof | maintenance | 102 | 8 | 0.078 | 1936 | 202 | 0.104 |
| lof | pump | 102 | 0 | 0.0 | 1936 | 111 | 0.057 |
| lof | smoke detector | 102 | 1 | 0.01 | 1936 | 17 | 0.009 |
| lof | unspecified | 102 | 47 | 0.461 | 1936 | 731 | 0.378 |
| hbos | any | 102 | 54 | 0.529 | 1936 | 917 | 0.474 |
| hbos | airflow controller | 102 | 2 | 0.02 | 1936 | 99 | 0.051 |
| hbos | damper | 102 | 0 | 0.0 | 1936 | 0 | 0.0 |
| hbos | fan | 102 | 1 | 0.01 | 1936 | 227 | 0.117 |
| hbos | filter | 102 | 0 | 0.0 | 1936 | 13 | 0.007 |
| hbos | fire damper | 102 | 6 | 0.059 | 1936 | 11 | 0.006 |
| hbos | frost protection | 102 | 13 | 0.127 | 1936 | 20 | 0.01 |
| hbos | maintenance | 102 | 4 | 0.039 | 1936 | 206 | 0.106 |
| hbos | pump | 102 | 0 | 0.0 | 1936 | 111 | 0.057 |
| hbos | smoke detector | 102 | 0 | 0.0 | 1936 | 18 | 0.009 |
| hbos | unspecified | 102 | 49 | 0.48 | 1936 | 729 | 0.377 |
| iforest_other | any | 102 | 48 | 0.471 | 1936 | 923 | 0.477 |
| iforest_other | airflow controller | 102 | 7 | 0.069 | 1936 | 94 | 0.049 |
| iforest_other | damper | 102 | 0 | 0.0 | 1936 | 0 | 0.0 |
| iforest_other | fan | 102 | 1 | 0.01 | 1936 | 227 | 0.117 |
| iforest_other | filter | 102 | 1 | 0.01 | 1936 | 12 | 0.006 |
| iforest_other | fire damper | 102 | 0 | 0.0 | 1936 | 17 | 0.009 |
| iforest_other | frost protection | 102 | 1 | 0.01 | 1936 | 32 | 0.017 |
| iforest_other | maintenance | 102 | 9 | 0.088 | 1936 | 201 | 0.104 |
| iforest_other | pump | 102 | 0 | 0.0 | 1936 | 111 | 0.057 |
| iforest_other | smoke detector | 102 | 1 | 0.01 | 1936 | 17 | 0.009 |
| iforest_other | unspecified | 102 | 41 | 0.402 | 1936 | 737 | 0.381 |

### Candidates shortly after a data outage (C-14 / D-71 check, descriptive)

Since D-71 a `gap_adjacent` day (the day before, the days of and the day after a gap of >= 6 h in a required channel of the unit) is never eligible. `gap_adjacent_removed_at_or_above_cut`: such days that score at or above the method's cut (scores report; about what the rule kept out of the list). `candidates_2_7_days_after`: candidates 2-7 days after the last day an outage of their unit touches (the rule does not reach them; e.g. restarts), per day in `day_k`, read against `base_rate`, the share of all eligible days in the same span. A share well above the base rate means the outages still shape the list. A gap at the unit's first AP1 day (export start) does not count as an outage.

| method | gap_adjacent_removed_at_or_above_cut | candidates | candidates_2_7_days_after | share | eligible_2_7_days_after | base_rate | day_2 | day_3 | day_4 | day_5 | day_6 | day_7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kmeans | 0 | 102 | 6 | 0.059 | 92 | 0.045 | 1 | 1 | 1 | 1 | 1 | 1 |
| iforest | 0 | 102 | 7 | 0.069 | 92 | 0.045 | 1 | 1 | 1 | 2 | 1 | 1 |
| lof | 0 | 102 | 7 | 0.069 | 92 | 0.045 | 1 | 1 | 2 | 1 | 1 | 1 |
| hbos | 0 | 102 | 6 | 0.059 | 92 | 0.045 | 1 | 1 | 1 | 1 | 1 | 1 |
| iforest_other | 0 | 102 | 22 | 0.216 | 92 | 0.045 | 2 | 4 | 4 | 4 | 4 | 4 |

## 7. RQ1 — representation A vs B, global z (AHU, Isolation Forest)

Isolation Forest on the default representation (`iforest`) and on the other one (`iforest_other`). `floor_share`: share of candidates whose scale sat at the floor in at least one used value of the method's representation (AP2 `floor_hits`; NaN if the AP2 output predates it: rerun run_ap2.py). `share_14d_after_regime_switch` (C-11): share of candidates 0–13 days after the site's first heating day (provider dates in `preregistration_heating.yaml` measures.first_heating_day; H-8 lag rule), read against `base_rate_14d_after_regime_switch`, the share of all eligible days in that span. `gap_adjacent_share` is 0 by construction since D-71 (C-14): a gap_adjacent day is never eligible; the scores report gives how many such days score at or above each cut.

| method | representation | candidates | episodes | jaccard_day_vs_other | jaccard_episode_vs_other | weekend_share | gap_adjacent_share | floor_share | share_14d_after_regime_switch | base_rate_14d_after_regime_switch |
|---|---|---|---|---|---|---|---|---|---|---|
| iforest | B | 102 | 50 | 0.166 | 0.084 | 0.137 | 0.0 | 0.696 | 0.196 | 0.156 |
| iforest_other | A | 102 | 40 | 0.166 | 0.084 | 0.343 | 0.0 | 1.0 | 0.069 | 0.156 |

Device-identity leakage (AP2.8 item 3): ARI between k-means with k = number of units and the unit label, on the matrices the methods scored (per-unit trailing scaling) and after a global z-score (same clip and fill; B with its own PCA). Global z is used for this ARI only, never for a list.

| representation | units | unit_days | ari_per_unit | ari_global_z | pca_components_global_z |
|---|---|---|---|---|---|
| A | 23 | 2591 | 0.034 | 0.143 | nan |
| B | 23 | 2591 | 0.032 | 0.121 | 7.0 |

Appendix column, window 56 days (Isolation Forest only): main list vs the 56-day list.

| method | candidates_main | candidates_w56 | jaccard_day | jaccard_episode |
|---|---|---|---|---|
| iforest | 102 | 105 | 0.286 | 0.112 |
| iforest_other | 102 | 105 | 0.428 | 0.4 |

### Reference branches (AP2.8 item 2, C-12)

Each branch is a full AP2 run in which only the reference of the scaling changes: `daytype_centre` (centre from the same day type, weekend or holiday vs working day, when >= 4 such days in the window have a value; pooled D-29 scale) and `whole_window_per_unit` (centre and scale from all valid days of the unit). Flags, eligible set and N_stat are those of D-29, so the lists have the main size. Isolation Forest only; `d29` rows = the main lists (Jaccard 1 by definition). Secondary RQ1 rows, descriptive only; `floor_share` from the branch's own AP2 `floor_hits`.

| branch | method | representation | candidates | episodes | jaccard_day_vs_main | jaccard_episode_vs_main | weekend_share | gap_adjacent_share | floor_share | share_14d_after_regime_switch | base_rate_14d_after_regime_switch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d29 | iforest | B | 102 | 50 | 1.0 | 1.0 | 0.137 | 0.0 | 0.696 | 0.196 | 0.156 |
| d29 | iforest_other | A | 102 | 40 | 1.0 | 1.0 | 0.343 | 0.0 | 1.0 | 0.069 | 0.156 |
| daytype_centre | iforest | B | 102 | 50 | 0.925 | 0.887 | 0.127 | 0.0 | 0.706 | 0.206 | 0.156 |
| daytype_centre | iforest_other | A | 102 | 40 | 0.889 | 0.818 | 0.314 | 0.0 | 1.0 | 0.078 | 0.156 |
| whole_window_per_unit | iforest | B | 102 | 54 | 0.074 | 0.04 | 0.176 | 0.0 | 0.873 | 0.098 | 0.156 |
| whole_window_per_unit | iforest_other | A | 102 | 43 | 0.085 | 0.137 | 0.216 | 0.0 | 1.0 | 0.01 | 0.156 |

### Cleaning-off branch (AP2.8 item 5, C-13)

AP1 run once more with the sentinel rule, the plausible ranges and the Hampel filter off for the unit series (everything else unchanged), then AP2 (D-29) and Isolation Forest on both representations. The two runs hold different unit-days: `jaccard_day_on_eligible_in_both` compares the lists on the days eligible in both runs; `off_share_*`: share of the cleaning-off candidates on days the MAIN run flags partial or gap_adjacent, or does not hold as eligible (invalid in AP1, dropped in AP2, warm-up, and since D-71 gap_adjacent: so `off_share_on_main_gap_adjacent` is part of `off_share_not_eligible_in_main`). The other measures describe the cleaning-off list itself. Secondary RQ1 rows, descriptive only.

| method | representation | valid_unit_days_main | valid_unit_days_off | unit_days_main | unit_days_off | eligible_main | eligible_off | eligible_in_both | candidates_main | candidates_off | jaccard_day_on_eligible_in_both | jaccard_episode | off_share_on_main_partial | off_share_on_main_gap_adjacent | off_share_not_eligible_in_main | weekend_share | gap_adjacent_share | floor_share | share_14d_after_regime_switch | base_rate_14d_after_regime_switch | default_representation_off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iforest | B | 2614 | 2614 | 2614 | 2614 | 2038 | 2038 | 2038 | 102 | 102 | 0.981 | 0.98 | 0.029 | 0.0 | 0.0 | 0.137 | 0.0 | 0.696 | 0.196 | 0.156 | B |
| iforest_other | A | 2614 | 2614 | 2614 | 2614 | 2038 | 2038 | 2038 | 102 | 102 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.343 | 0.0 | 1.0 | 0.069 | 0.156 | B |

## 8. What to send back

This report as it is (aggregates only).
