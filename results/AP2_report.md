# AP2 report — class `ahu`, run `student`, window 28 days

Aggregates only (counts, shares, quantiles of scaled values). No unit-day list. Parameters: `config/preregistration.yaml` (status: locked).

## 1. Unit-days

AHUs in the matrices: 23; valid unit-days (AP1): 2614; valid days without fan/temperature data: 0; dropped because the hourly profile misses > 3 h: 0 (also out of A and out of every trailing window); unit-days in the matrices: **2614**.

| site | units | unit_days | warmup | no_reference | warmup_feature | eligible | short_run | gap_adjacent | removed_gap_adjacent |
|---|---|---|---|---|---|---|---|---|---|
| 10018 | 13 | 1792 | 182 | 13 | 269 | 1374 | 478 | 71 | 23 |
| 10026 | 8 | 752 | 112 | 8 | 114 | 631 | 120 | 8 | 0 |
| 10028 | 2 | 70 | 28 | 2 | 28 | 33 | 20 | 4 | 1 |

`warmup`: < 14 valid days in the 28 before (scored, never a candidate); `no_reference`: no earlier valid day; `warmup_feature`: a running day whose on-only descriptors or ON_first / ON_last rest on < 14 running days in its window; `eligible`: may become a candidate; `short_run`: < 2 h running (on-only descriptors undefined, 0 after scaling).

`gap_adjacent` (AP1, D-16: a gap of >= 6 h in a required channel of the unit touches the day or a neighbour day): 83 unit-days in the matrices; `removed_gap_adjacent`: **24** of them would be eligible by the flags above but are not, because selection.not_eligible_if names `gap_adjacent` (C-14, D-71). They stay in A, B, the trailing windows and the fits and are scored; they are never a candidate, control or calibration day. Eligible without the rule: 2062; with it: 2038 (N_stat follows).

### warmup_feature days after the first 28 days of each unit (C-2)

C-2 keeps these days out of the candidates of both representations, although only A needs the running-day reference. Counted from each unit's first unit-day; `units_over_half`: units for which more than half of their later days are warmup_feature.

Total: 137 of 2020 unit-days in 23 units; units with > 50 %: **0**.

| site | units | unit_days_after_first_window | warmup_feature_days_after_first_window | units_over_half |
|---|---|---|---|---|
| 10018 | 13 | 1476 | 137 | 0 |
| 10026 | 8 | 528 | 0 | 0 |
| 10028 | 2 | 16 | 0 | 0 |

## 2. Q4 — default representation

Flat share (T_sup varies < 1.0 K within the day): **0.310** → default representation **B** (hourly shape).

## 3. Q5 — redundant descriptors

Kept (12): ON_hours, ON_first, ON_last, ON_night, FAN_starts, FAN_mean_on, SUP_mean_on, SUP_std_on, SUP_p95_on, EXT_mean_on, DIF_mean_on, DIF_std_on

Nothing dropped.

## 4. Representation A — scaling diagnostics per descriptor

`floor_share`: share of eligible days whose scale is the floor; `clip_share`: share of values beyond ±8; uncapped tail of |x′|.

| descriptor | defined | clip_share | p99_abs_uncapped | max_abs_uncapped | floor_share | kept_after_Q5 |
|---|---|---|---|---|---|---|
| ON_hours | 2591 | 0.058 | 14.25 | 25.0 | 0.452 | True |
| ON_first | 1979 | 0.005 | 7.0 | 12.25 | 0.759 | True |
| ON_last | 1979 | 0.019 | 9.36 | 21.75 | 0.792 | True |
| ON_night | 2591 | 0.0 | 8.0 | 9.0 | 0.76 | True |
| FAN_starts | 2591 | 0.0 | 1.0 | 3.0 | 1.0 | True |
| FAN_mean_on | 1969 | 0.0 | 3.096 | 5.522 | 0.965 | True |
| SUP_mean_on | 1969 | 0.011 | 8.519 | 16.431 | 0.331 | True |
| SUP_std_on | 1969 | 0.005 | 6.396 | 14.145 | 0.108 | True |
| SUP_p95_on | 1969 | 0.014 | 10.436 | 25.767 | 0.117 | True |
| EXT_mean_on | 1969 | 0.003 | 4.299 | 10.743 | 0.504 | True |
| DIF_mean_on | 1969 | 0.01 | 7.646 | 22.751 | 0.212 | True |
| DIF_std_on | 1969 | 0.01 | 7.882 | 15.768 | 0.102 | True |

## 5. Representation B — scaling diagnostics per channel

Temperature hours with the fan off are not part of the reference and are 0 after scaling.

| channel | defined | floor_share | clip_share | p99_abs_uncapped | max_abs_uncapped |
|---|---|---|---|---|---|
| T_sup | 36492 | 0.247 | 0.003 | 5.464 | 17.067 |
| T_ext | 36492 | 0.392 | 0.005 | 4.352 | 18.984 |
| FAN | 62184 | 0.436 | 0.045 | 17.545 | 20.0 |

## 6. PCA of B

10 components reach 0.905 of the variance (target 0.9, max 10), fitted on the 2591 unit-days with a reference (the 23 `no_reference` days are all 0 and are only projected).

## 7. Duplicate rows (relevant for LOF)

Among the unit-days with a reference: A_final 489, B_pca 555 rows identical to another row. run_scores.py leaves the `no_reference` days out of every fit and score and uses LOF on the unique rows as the primary LOF score (per-row LOF as sensitivity).

## 8. What to send back

This report as it is (it holds no measured values per day). Before the lock, check: floor shares (AP2.5 warns about 43 % on the A3 test), clip shares, warm-up counts per site, Q4 decision, Q5 list.
