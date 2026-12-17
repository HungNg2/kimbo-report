# kimbo-ba: supervisor snapshot

Code and aggregate results of the Bachelor's thesis *Unsupervised Detection of Anomalous Building Operating Days* (FH Aachen, KIMBO project with ENTENDIX), prepared for supervisor review of work packages AP3–AP5 (AHU class).

**Start with [`results/SUMMARY_AP3-AP5.md`](results/SUMMARY_AP3-AP5.md)** (two pages: the main numbers of AP3–AP5 and open questions). [`results/PIPELINE_AP1-AP5.md`](results/PIPELINE_AP1-AP5.md) explains in one page what each step from AP1 to AP5 does and where its code and report are.

**No data is included.** The ENTENDIX building monitoring data is confidential customer data. Raw data, derived tables, candidate lists and the review package stay on the author's machine. The AP2–AP5 reports hold counts, shares and overlap measures only (no unit-day, no date, sites by number). The AP1 data-quality report is the one sent earlier: it names equipment codes and the dates of data outages, but no candidate days.

## Source

Snapshot of commit `4b4d1fa28cb4f33645e867dc39384a7e13f67de8` of the author's working repository, exported 2026-12-17; `MANIFEST.sha256` lists the sha256 of every file. The two pre-registration files are unchanged since the lock commit `95f8e9d8ec` named in the mail of 16.12.2026; `config/preregistration_heating.yaml` is still a draft (separate, later lock). `.gitattributes` keeps every file byte for byte on checkout, also on Windows.

## Results (run `student`: Student Datasets v2.0, 21.05.–30.10.2026; AP2–AP5 for the AHU class)

| File | Content |
|---|---|
| `results/SUMMARY_AP3-AP5.md` | Summary for the supervisor and open questions |
| `results/PIPELINE_AP1-AP5.md` | What each step AP1–AP5 does: script, main rules, report |
| `results/AP1_data_quality_report.md` | AP1: bundles, outages, units, cleaning counts, valid and active unit-days, events (both classes; the figures it links are not included) |
| `results/AP2_report.md` | AP2 (AHU): eligible days, Q4 (default representation), Q5, scaling diagnostics incl. floor shares per descriptor, PCA |
| `results/SCORES_report_main.md` | AP3/AP4: choice of k, rarity criterion, LOF/HBOS checks, candidates and episodes per method, overlap preview |
| `results/AP5_report.md` | AP5.2–AP5.7 (agreement, stability, consensus, kinds of anomaly, weather and calendar, events) and RQ1 (representation A vs B, 56-day window, reference branches, cleaning-off branch) |
| `results/SCORES_report_window56.md` | RQ1 appendix: trailing window 56 days, Isolation Forest only |
| `results/SCORES_report_cleaning_off.md` | RQ1 sensitivity run: value rules of the cleaning off, Isolation Forest only |
| `results/SCORES_report_daytype_centre.md` | RQ1 sensitivity run: reference centre from the same day type |
| `results/SCORES_report_whole_window.md` | RQ1 sensitivity run: centre and scale from the whole window per unit |

The reports are unchanged script output. Their last section ("What to send back") was a note to the author, who runs the scripts on the data.

## Structure

| Path | Content |
|---|---|
| `run_ap1.py`, `report_ap1.py` | AP1: read the exports, identify units (AHU, water loops), clean, 15-min grid, day validity, context and events; data-quality report |
| `run_ap2.py` | AP2 per class: representation A (daily descriptors) and B (hourly shape), trailing per-unit scaling (28 days, D-29), PCA |
| `run_scores.py` | AP3/AP4: k-means + uCBLOF, Isolation Forest, LOF, HBOS; top-N candidates and episodes. Runs only when the pre-registration files are locked and unchanged |
| `run_ap5.py` | AP5 comparison tables and RQ1, aggregates only |
| `run_package.py` | AP6: blinded expert-review package (not part of this snapshot's results) |
| `report_run_state.py`, `check_student_data.py`, `preview_ap2.py`, `framework_check.py` | Checks and older previews |
| `src/kimbo_ba/` | Library used by the scripts |
| `config/` | All parameters, including the three pre-registration files; `paths.yaml` holds the author's local data locations |
| `tests/` | Tests on synthetic data only |

## Run the tests (synthetic data, no access to the real data needed)

Python 3.11 or newer.

```
pip install -r requirements.txt
python tests/test_ap1.py; python tests/test_ap2.py; python tests/test_ap34.py; python tests/test_pipeline.py; python tests/test_scripts.py
python tests/test_heating.py; python tests/test_ahu_acceptance.py; python tests/test_package.py; python tests/test_unit_table.py; python tests/test_e2e.py; python tests/test_ap5.py
python tests/test_run_state.py; python tests/test_repo_hygiene.py; python tests/test_gap_adjacent.py
python tests/test_cleaning_off.py; python tests/test_reference_branches.py
```

All 270 tests pass on this snapshot (checked with Python 3.13 and `requirements.txt`); `tests/test_package.py` takes about 2–3 minutes.

Order of a run on the data (for reference; data locations in `config/paths.yaml`):

```
python run_ap1.py --run student
python run_ap2.py --run student
python run_scores.py --run student
python run_ap5.py --run student
```
