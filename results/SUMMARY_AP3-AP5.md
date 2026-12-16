# AP3–AP5 workbook: summary for the supervisor (AHU class)

17.12.2026. Data: Student Datasets v2.0, run `student` (21.05.–30.10.2026). All results use the locked pre-registration. Every number below is descriptive: as registered, there are no p-values or significance tests (neighbouring days are not independent). The detailed tables are in the reports next to this file (AP1 and AP2 for the data and the representations).

## 1. Setup in one paragraph

23 AHUs at three sites (10018: 13 units, 10026: 8, 10028: 2) give 2,614 unit-days. 23 days have no earlier valid day to compare with and are not scored, so 2,591 are scored and 2,038 are eligible as candidates. Each method's candidate list is its top N_stat = max(5, ⌊0.05·n + 0.5⌋) = **102** unit-days. Since D-71, a day touching a data outage of ≥ 6 h (or the day before or after) is scored but never a candidate. This removed 24 unit-days, and none of them would have reached a top-102 list. The main representation is **B** (hourly shape); representation A (daily descriptors) is scored with Isolation Forest only, for RQ1.

## 2. What each step does and what came out

| Step | What it does | Main result |
|---|---|---|
| AP3: k-means + uCBLOF | Picks k in 2–8 by three indices, then scores each day by its distance to the large cluster(s) | **k = 2** (Calinski–Harabasz and Davies–Bouldin; silhouette prefers k = 3 by 0.717 vs 0.708). Clusters of 2,428 and 163 unit-days; the small cluster has 163 members in every one of the 20 seeds and the top-102 lists of all seeds are identical (Jaccard 1.0), which is expected with 50 restarts per seed. |
| AP4: Isolation Forest, LOF, HBOS | Three further unsupervised scores on the same matrix | IF stable over 20 seeds (median Jaccard 0.84). **LOF is not stable over MinPts 10–40** (median Jaccard 0.45, range 0.21–0.84); the registered LOF score is the maximum over the four MinPts values. Own HBOS vs PyOD HBOS: Spearman ρ = 0.99. |
| AP5.2: agreement | Overlap of the four top-102 lists | IF and HBOS give almost the same list (Jaccard 0.84); k-means is close to both (0.61–0.62); LOF differs most (0.47–0.49). Two independent lists would share about 0.06–0.08, and lists shifted by whole weeks share 0.04–0.06 (max 0.15). |
| AP5.4: consensus | Days flagged by ≥ 3 of 4 methods | **81 days** on 14 units (61 flagged by all four). By site: 10018 22, 10026 59, 10028 0. This is a consensus label, not ground truth: the methods share the preprocessing. |
| AP5.5: kinds | Single day, run of days on one unit, or site-wide | Most candidates belong to runs of consecutive days (k-means: 80 of 102). Site-wide days appear only for IF (15) and HBOS (19). |
| AP5.6: weather, calendar | Do flagged days follow the outdoor temperature or the calendar? | Candidates track the temperature in 1–3 of the 7 site-months with flagged days, per method (|Cliff's δ| ≥ 0.474; several of these rest on 1–4 flagged days). Flagged site-days are less often weekends than other site-days (about 0.2 vs 0.33; LOF 0.30 vs 0.29). |
| AP5.7: events | Share of candidates with a fault, alarm or maintenance event that day | **Frost protection** events: 11–13 % of candidates vs about 1 % of other days. Fan and maintenance events are *rarer* on candidate days (0–8 % vs 10–12 %). Events are context, not labels. |
| D-71 check | Do candidates pile up 2–7 days after an outage, which the one-day rule does not reach? | Main lists: 6–7 of 102 (6–7 %) vs a base rate of 4.5 %. |

## 3. RQ1: how much do representation, reference and cleaning change the list?

| Comparison (Isolation Forest) | Day Jaccard with the main list | Note |
|---|---|---|
| Representation A instead of B | **0.17** (episodes 0.08) | B's list holds fewer weekend days than the calendar (0.14 vs about 0.29); A's about as many (0.34). A's list holds many more days 2–7 days after an outage (22 % vs base rate 4.5 %), and 53 of its 102 days are site-wide. Every A candidate has a feature at the scale floor (`floor_share` 1.0; B 0.70). |
| Trailing window 56 days instead of 28 | 0.29 (A: 0.43) | Appendix column, kept at the meeting of 16.12; the 56-day list has 105 candidates. |
| Centre from the same day type | 0.93 (A: 0.89) | Almost no change. |
| Centre and scale from the whole window per unit | **0.07** (A: 0.09) | 5 outage-adjacent days (A: 4) would reach the list, against 0 in the main run. |
| Value rules of the cleaning off (placeholder zeros, plausible ranges, Hampel filter) | 0.98 (A: 1.0) | The value rules removed no valid day (2,614 in both runs). The validity, silent-hour and gap rules were on in both runs. |

In one sentence: **the value rules of the cleaning hardly change the list, while the representation and the reference of the scaling do.** Device identity hardly leaks into the scaled matrices: the ARI between a k-means with k = 23 and the unit label is 0.03 after per-unit scaling. After a global z-score it is also only 0.12–0.14, so on these numbers the gain of per-unit scaling against device identity is small.

Two notes on A. First, `floor_share` cannot separate A's candidates from ordinary days: the scale of `FAN_starts` sits at the floor on every eligible day, and that of the first and last ON hour and night operation on 76–79 % of them (AP2 report, §4), because these features hardly vary on a unit with a fixed schedule. Second, A's list depends on outages much more than B's. Both points support B as the main representation, as registered.

## 4. Questions for you

1. **LOF over MinPts.** The four MinPts lists agree only moderately (median 0.45). I plan to report LOF as registered (maximum over MinPts 10–40) and state this instability as a limitation. Is that enough, or would you like the per-MinPts lists in the appendix?
2. **k = 2.** The registered rule picks k = 2 (two of three indices). The silhouette for k = 3 is almost the same. The small cluster (163 unit-days, 6 %) has 163 members in every seed, and the top-102 lists of all seeds are identical. Is it acceptable to report k = 2 with the near-tie noted?
3. **A vs B.** The two lists are almost disjoint (0.17). I would present this as the main RQ1 finding and keep B as the main list. Do you agree, or do you see a reason to look at A's list in the expert review?
4. **Reference window.** The list depends strongly on the reference of the scaling (whole window 0.07, 56 days 0.29). I plan to state this as a limitation, with the 28-day trailing window as the registered choice. The outage rule (D-71) changes nothing in the main lists but would in the whole-window branch. Is that how you would frame it?

## 5. What comes next

- Expert review of the AHU candidates (review package sent separately; not in this repository).
- Heating class: lock of `config/preregistration_heating.yaml`, then the same steps on dataset v2.0 for now (v2.1 later).
- Chapters 2–4 to you on Monday 21.12.
