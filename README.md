# kimbo-ba: supervisor snapshot

Code and aggregate results of the Bachelor's thesis *Unsupervised Detection of Anomalous Building Operating Days* (FH Aachen, KIMBO project with ENTENDIX), prepared for supervisor review of work packages AP3–AP5 (AHU class).

**Start with [`results/SUMMARY_AP3-AP5.md`](results/SUMMARY_AP3-AP5.md)** (two pages: what each step does, the main numbers, open questions).

**No data is included.** The ENTENDIX building monitoring data is confidential customer data. Raw data, derived tables, candidate lists and the review package stay on the author's machine. The reports in `results/` hold counts, shares and overlap measures only: no unit-day and no date, sites by their number only.

## Provenance

| | |
|---|---|
| Snapshot of | commit `4b4d1fa28cb4f33645e867dc39384a7e13f67de8` of the author's working repository (`kimbo-ba`, private), exported 2026-12-16 |
| Code files | byte-identical to that commit; `MANIFEST.sha256` lists the sha256 of every file here |
| Pre-registration lock commit | `95f8e9d8ec` (`95f8e9d8ec9fbc6b32bc4aa5152d734c7b9015ca`), the commit named in the reports and in the mail of 16.12.2026 |
| `config/preregistration.yaml` (AHU and shared parameters, locked) | sha256 `389b581978b2130e99e4bfc6023eb0c66f63dd89617128a4ccb1712d79cea5c3` |
| `config/preregistration_review.yaml` (review presentation, locked) | sha256 `0de013a14baa30bfbea374d8da3ad4b651099465c8920dca79e781c4ad132030` |

Both locked files are unchanged since the lock commit; the export stops if a hash differs. Check on Windows with `certutil -hashfile config\preregistration.yaml SHA256`, elsewhere with `sha256sum config/preregistration*.yaml`. `.gitattributes` (`* -text`) keeps every file byte for byte on checkout, so Git for Windows does not turn line endings into CRLF and the hashes match.

What can be checked here: the two files match the sha256 above, and `95f8e9d8ec` is the commit named in the mail of 16.12.2026, before any candidate list existed. The link between that commit and these hashes lives in the private working repository; it can be shown on request (`git show 95f8e9d8ec:config/preregistration.yaml | sha256sum`). `config/preregistration_heating.yaml` is still a draft (the heating class has its own, later lock); it is here because the code loads it.

This repository has its own git history. The code's lock check (`src/kimbo_ba/prereg.py`) reads the lock commit from git history, so a run started from this snapshot would record this repository's first commit instead of `95f8e9d8ec`. The reports in `results/` were produced in the working repository with the hashes above.

## Results (AHU class, run `student`: Student Datasets v2.0, 21.05.–30.10.2026)

| File | Content |
|---|---|
| `results/SUMMARY_AP3-AP5.md` | Summary for the supervisor and open questions |
| `results/SCORES_report_main.md` | AP3/AP4: choice of k, rarity criterion, LOF/HBOS checks, candidates and episodes per method, overlap preview |
| `results/AP5_report.md` | AP5.2–AP5.7 (agreement, stability, consensus, kinds of anomaly, weather and calendar, events) and RQ1 (representation A vs B, 56-day window, reference branches, cleaning-off branch) |
| `results/SCORES_report_cleaning_off.md` | RQ1 sensitivity run: cleaning rules off (C-13), Isolation Forest only |
| `results/SCORES_report_daytype_centre.md` | RQ1 sensitivity run: reference centre from the same day type (C-12) |
| `results/SCORES_report_whole_window.md` | RQ1 sensitivity run: centre and scale from the whole window per unit (C-12) |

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
