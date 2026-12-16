# Scores report — class `ahu`, run `student` — window 56 days, sensitivity run

**Sensitivity run, appendix only.** Window 56 days instead of 28: Isolation Forest only, on both representations. These lists never replace the main candidate lists and never go into the review package.

Pre-registration commit `95f8e9d8ec`. Default representation **B**; `iforest_other` = Isolation Forest on representation A (RQ1). Aggregates only; the candidate list stays in scores.parquet on K: and goes into the review package.

Unit-days in the AP2 output: 2614; left out of every fit and score because they have no reference (`no_reference`, all 0 after filling): **23**; scored: 2591; eligible: 2105; N_stat = max(5, ⌊0.05·n + 0.5⌋) = **105** per method.

Not eligible because of `gap_adjacent` (selection.not_eligible_if, C-14, D-71; scored, never a candidate): **26** unit-days; of them at or above each method's cut score (they rank among the top-N scores, about what the rule kept out of the list; descriptive only): iforest 1, iforest_other 1.

Unit-days and eligible days per site (fits, N_stat and top-N are per class: only this class's days):

| site | units | unit_days | eligible |
|---|---|---|---|
| 10018 | 13 | 1792 | 1441 |
| 10026 | 8 | 752 | 631 |
| 10028 | 2 | 70 | 33 |

## 4. Candidates and episodes per method

| method | candidates | episodes | units_with_candidates | max_candidates_one_unit |
|---|---|---|---|---|
| iforest | 105 | 39 | 13 | 20 |
| iforest_other | 105 | 44 | 17 | 13 |

Candidates per site:

| site | iforest | iforest_other |
|---|---|---|
| 10018 | 45 | 68 |
| 10026 | 60 | 37 |

## 5. Overlap (AP5.2, preview)

Jaccard of the top-N sets (days):

| method | iforest | iforest_other |
|---|---|---|
| iforest | 1.0 | 0.186 |
| iforest_other | 0.186 | 1.0 |

Spearman ρ between the scores (eligible days):

| method | iforest | iforest_other |
|---|---|---|
| iforest | 1.0 | 0.616 |
| iforest_other | 0.616 | 1.0 |

## 6. What to send back

This report as it is (counts and overlap only).
