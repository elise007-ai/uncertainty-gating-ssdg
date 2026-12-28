# Follow-up with source-validation checkpoints (release v1.3)

This folder holds the follow-up experiment and the error-retention audit reported in

> Kasereka Kiombwe Elise and Qingling Zhao, "Bounding pseudo-label error retention in mixed-domain medical image
> segmentation" (manuscript submitted to *Engineering Research Express*).

The earlier experiments of this repository (folders `BSPC_results/`, `RESULTS/`, `CODE/source/`) are unchanged from
release v1.2. Nothing here retrains a model; every table and figure of the article is recomputed from the training
logs below on a CPU in about two minutes.

## Contents

| Path | What it holds |
|---|---|
| `plan/ANALYSIS_PLAN_D36.md` | The written analysis plan, dated 12 December 2026, with addenda A1 to A6, each dated before the runs it concerns. Author-held; it was not deposited with a registry. |
| `code_v13/train_fourierfuse_v18_revision.py` | The trainer of all 78 follow-up runs (SHA-256 `12170d835b687166…`, recorded in every `run_config.json`). It imports `revision_modules.py`, `fourierfuse_v16_modules.py` and `utils/metrics.py` from `CODE/source/`, which are identical to the versions the runs used (hashes in each `run_config.json`). Copy it into `CODE/source/` to train. |
| `splits/val_split_s46.json` | The source-validation split of every benchmark and candidate source group (SHA-256 `29270686ae2af93e…`). |
| `jobs/` | The exact job lines: `jobs_D36p1.txt` (Phase 1, 54 runs, seed 1337), `jobs_D36p2.txt` (Phase 2 as planned), `jobs_D36p2a.txt` (batch a, 24 runs, seeds 42 and 2024, used) and `jobs_D36p2b.txt` (batch b, 48 runs, not finished at the data freeze and not used). |
| `tools/` | Scripts that built the split, the trainer patch, the job files, the scheduler and the run checks. |
| `runs/<job>/` | `log.txt`, `run_config.json`, `split.json` and `split_v13.json` of each of the 78 runs. The first lines of each log give the command line. Console captures and per-run copies of the code are not included. |
| `analysis/scripts/` | Analysis and figure scripts (see below). |
| `analysis/results/` | Their outputs, as used in the article. |
| `analysis/table_inputs/` | Aggregate CSV files from which the Results and Appendix B and C tables and Figure 1 are typeset. |
| `paper_figures/` | Figures 1 and 2 of the article as vector PDF. |

## Reproduce the article's numbers (CPU, no network)

Python 3.12 with numpy 2.3, scipy 1.17, pandas 2.2 and matplotlib 3.10 was used; any recent versions should work.
Run from this folder:

```
python -I analysis/scripts/ch3_s46_d36.py runs out/results
python -I analysis/scripts/audit_windows_indep.py runs runs analysis/results/runs.csv out/window_bounds.csv
python -I analysis/scripts/make_tables_rev.py analysis/results/window_bounds.csv analysis/results out/tables
python -I analysis/scripts/make_tables.py analysis/table_inputs out/tables
python -I analysis/scripts/fig2_retention_windows.py analysis/results/window_bounds.csv out/figures
python -I analysis/scripts/test_dice_scorer.py ../CODE/source/utils/metrics.py
```

1. `ch3_s46_d36.py` reads the 78 run folders, checks each log against its own configuration and split, and writes
   the paired contrasts, the per-run checkpoints, the test histories and the per-window acceptance records
   (`runs.csv`, `summary.csv`, `history.csv`, `acceptance.csv`, `error_bounds.csv`, `matched_time.csv`). The files in
   `analysis/results/` were produced by this script; a rerun reproduces them byte for byte.
2. `audit_windows_indep.py` is a second, separately written calculation of the error-retention bound from the
   `[accept]` lines of each log, for five windows (first 20%, start to the selected checkpoint, whole run, after 20%
   to the selected checkpoint, final 80%). Its final-80% values agree with `error_bounds.csv` to within 1e-4 points.
3. `make_tables_rev.py` writes Appendix tables C2 (windows), C3 (DAEP mean weight), B6 (thresholds 0.70/0.80/0.95)
   and B5 (matched iterations). `make_tables.py` writes Table 3 and Appendix tables B1 to B4 and C1.
   `figures_fig1.py`, run in `analysis/table_inputs/`, draws Figure 1; `fig2_retention_windows.py` draws Figure 2.
4. `test_dice_scorer.py` loads `dice_coefficient_numpy` from the scorer without importing the rest of the package
   and checks the empty-mask override and four other cases.

## What the logs can and cannot show

The acceptance logger records, per unlabelled group and 500-iteration window, the eligible pixel count outside the
pasted region, the accepted share and the correctness among accepted predictions, each to four decimals. It does not
record how many rejected predictions were wrong, so the article reports a lower bound on the share of errors retained,
not an exact value. The bound treats every rejected prediction as wrong and moves each rounded share by 0.00005 in the
conservative direction.

Implementation details that matter when re-running: the EMA teacher uses decay min(1 - 1/(t+1), 0.995) and copies the
student's batch-normalisation buffers; it is set to evaluation mode once before training, and the first periodic
evaluation (after 500 updates) returns it to training mode, so later pseudo-labels use current-batch statistics. This
is the behaviour of all 78 runs and is kept unchanged. Training is not bit-reproducible across hardware even with
fixed seeds.
