# Pipeline AP1 → AP5: what each step does

A one-page overview: the steps in the order they run, with the script, the main rule and where the result is. The registered parameters of AP2–AP4 and of the AP5 core (stability, chance reference, consensus, Cliff's δ cut) are in `config/preregistration.yaml` (locked 16.12); the AP5 table definitions that file does not name are fixed in `src/kimbo_ba/compare.py`. AP1's parameters are in `config/cleaning.yaml` and `config/unit_templates.yaml`. Numbers below are from the run `student` (AHU class).

## AP1: from the exports to clean unit-days (`run_ap1.py`, report `AP1_data_quality_report.md`)

1. **Read.** The provider's stitched bundles (one per site and trade) are read; each came as one stitched part (the merge and de-duplication step only acts on multi-part exports).
2. **Roles and units.** Each datapoint gets a semantic role (measurement, command, state, event, …) from its property type. Units are identified by content templates: an AHU needs a supply-air temperature `T_sup`, an extract-air temperature `T_ext` and a supply-fan command `FAN`. AHUs missing one of them are kept out (`ahu_incomplete`). Plants without an equipment code are named by a short hash.
3. **Cleaning (value rules).** Placeholder zeros: in a temperature series where ≥ 5 % of the values are exactly 0.00 but almost none lie near 0, the zeros are removed (in this run 22 heating-meter series, no AHU series). Values outside plausible ranges become missing, and a Hampel filter with spike confirmation removes single temperature spikes. The zero rule and the Hampel filter apply to temperatures only; commands and binary states are only range-checked (0–100 %).
4. **15-min grid.** Change-only and heartbeat series are held for a limited time; gaps of up to 1 h are filled (temperatures linearly, commands held) after validity is judged. An hour in which the whole bundle is silent (an outage) is never bridged.
5. **Day validity.** A unit-day is *valid* when every required channel has data (≥ 3 of 4 quarter-hours) in ≥ 20 local hours and no gap > 3 h. A day touching a gap of ≥ 6 h in a required channel of the same unit (or the day before or after it) is flagged `gap_adjacent`.
6. **Context and events.** Outdoor temperature per site (from a checked sensor group), weekends and nationwide holidays, and fault, alarm and maintenance events from the event channels.

Result: 23 AHUs at 3 sites with 2,614 valid unit-days (21.05.–30.10.2026; site 10026 starts 29.07., 10028 only 25.09.).

## AP2: two representations of a day, scaled per unit (`run_ap2.py`, report `AP2_report.md`)

1. **Representation A (12 daily descriptors).** Schedule features: running hours, night running hours (22:00–06:00) and fan starts on every day; first and last running hour on days with a running bin. On-only features over the running hours of days with ≥ 2 h running: mean fan command, mean / standard deviation / 95th percentile of the supply temperature, mean extract temperature, mean and standard deviation of extract minus supply. A bin runs when the fan command is > 5 %.
2. **Representation B (hourly shape).** 24 hourly means of `T_sup`, `T_ext` and `FAN` (72 values). Temperature hours with the fan off are set to 0 after scaling.
3. **Scaling (D-29).** Each value is compared with the valid days of the same unit in the 28 calendar days before that day (the day itself excluded): (value − median) / (IQR / 1.349), with a minimum scale (floor) per feature and a cap at ±8. A day with fewer than 14 valid days in its window is scored but cannot be a candidate (warm-up). This is meant to make the methods look for unusual days of a unit, not for unusual units.
4. **Rules decided on the data before the lock.** Q4 chooses the default representation: B, because 31 % of the days are flat (range of the hourly supply-temperature means < 1 K); the rule picks A only above 50 %. Q5 drops a descriptor only if |Spearman ρ| ≥ 0.8 at every site (none dropped). B is reduced by PCA to 10 components (90 % of the variance).
5. **Eligible days.** Not warm-up, with a reference, enough earlier running days for the on-only features, and not `gap_adjacent` (D-71): 2,038 of 2,614.

## AP3 and AP4: four unsupervised scores and the candidate lists (`run_scores.py`, report `SCORES_report_main.md`)

- **k-means + uCBLOF (AP3):** k chosen in 2–8 by silhouette, Calinski–Harabasz and Davies–Bouldin (k = 2); a day's score is its distance to its own centre if its cluster is large, else to the nearest large-cluster centre (α = 0.95, β = 5); 20 seeds, median.
- **Isolation Forest, LOF, HBOS (AP4):** IF with 100 trees and 20 seeds (median); LOF with MinPts 10, 20, 30, 40 (maximum of the four), on unique rows; HBOS with 10 bins (own code; Spearman ρ = 0.991 with PyOD).
- **Candidates:** per method the top N_stat = max(5, ⌊0.05·n + 0.5⌋) = 102 eligible days. Candidate days of one unit on consecutive calendar days form an *episode*.

## AP5: comparing the lists without labels (`run_ap5.py`, report `AP5_report.md`)

Agreement (Spearman ρ, Jaccard of days and episodes, against two chance references), stability over seeds or MinPts, a consensus label (≥ 3 of 4 methods), kinds of anomaly (single day, run, site-wide), weather (Cliff's δ within site and month) and calendar (weekend and holiday shares), events, and the check for candidates shortly after an outage. RQ1 compares representation A with B, checks unit identity (ARI after a global z-score) and adds the sensitivity runs (56-day window, other references, cleaning value rules off; reports `SCORES_report_*.md`); every RQ1 run is scored with Isolation Forest only. Everything is descriptive; there are no significance tests.

## AP6 (script included, output not)

`run_package.py` builds the blinded expert-review package from the candidate lists (rater workbook, plot pages, organiser key). Its output contains unit-days and stays on the author's machine.
