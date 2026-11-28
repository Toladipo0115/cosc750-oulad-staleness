# Source-specific feature staleness in early withdrawal recognition (OULAD)

Code and results for *Classification Under Source-Specific Feature Staleness: A Freshness-Aware
Study of Early Student-Withdrawal Recognition* (Tolulope Oladipo, Sreenivasan Ramasamy
Ramamurthy and Avijoy Chakma, Bowie State University), ICICIP 2027.

The question: at day 28 of a course, how much does withdrawal recognition lose when
VLE activity and assessment submissions arrive late, each by 0, 1, 3, 7 or 14 days,
and does telling the model how old each source is help beyond training on delayed data?

## Download

The complete repository is in `oulad-staleness_ICICIP2027_complete.zip`, attached to the
latest release of this repository (see **Releases** on the right of this page). Unzip it
and work inside the `oulad-staleness` folder. That folder has its own `README.md` with the
full protocol, file layout, results and the mapping from each script to the paper's
tables and figures.

## Contents of the zip

| Folder or file | What it holds |
|---|---|
| `staleness/` | Cohort, day-28 features under each delay pair, models B0 to B3, nested evaluation, weighted average precision and the student-cluster bootstrap |
| `scripts/` | Training runs, bootstrap summaries, verification, diagnostics, Stage 4 experiments, figures and the reviewer checks |
| `tests/` | 13 checks: checksums, cohort, day-28 cutoff, delays, no shared students, SVM calibration |
| `results/` | Saved runs, test predictions, bootstrap intervals, tables and figures used in the paper |
| `stage4_plan.json` | The five delay pairs held out for RQ3 |
| `data_checksums.json` | SHA-256 of the seven OULAD CSV files |
| `README_reviewer_checks_2.md` | How to run the day-14 and day-42 cutoffs and the student-specific delays |

## Reproduce

```bash
pip install -r requirements.txt      # tested with Python 3.13
make data                            # downloads OULAD (or uses data/oulad/) and checks the checksums
make test                            # pipeline checks
make all                             # both training conditions, bootstrap summaries, tables, verification
make stage4                          # Stage 4 experiments, about 2.5 hours on 2 CPU cores
make figures                         # Fig. 2 surface and Fig. 3 missed-deadline chart
make reviewer                        # Section VI-D: source-consistent overdue feature and weighted scenarios
make heterogeneous                   # Section VI-E: record-specific, correlated and course-level delays
make cutoffs                         # Section VI-E: days 14 and 42 (run in a separate copy)
```

The saved predictions in `results/` let `make verify`, the bootstrap scripts and the
heterogeneous-delay check run without refitting any model.

## Data

Kuzilek, Hlosta and Zdrahal (2017), *Open University Learning Analytics Dataset*,
Scientific Data 4:170171, CC BY 4.0. The data are not redistributed here. If the UCI
download is blocked, unpack the dataset into `data/oulad/` yourself; `make data` still
verifies the checksums.
