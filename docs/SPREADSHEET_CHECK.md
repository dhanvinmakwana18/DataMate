# Spreadsheet Check

Spreadsheet Check helps you find and fix common tabular-data problems without changing the original file.

## How it works

1. **Check the path.** `datamate check <file>` and `/check <file>` accept only regular files inside the workspace. Environment files, key files, symbolic links, and files over 50 MB are refused.
2. **Read a copy.** CSV, XLSX, and the supported protein text format are converted into a common table representation. No AI model is used.
3. **Find issues.** Deterministic rules find duplicates, missing or blank data, whitespace and casing problems, similar text, mixed date formats, formatted numbers, wrong-length IDs, impossible values, IQR outliers, and arithmetic mismatches.
4. **Report.** The CLI shows an issues table. Timestamped Markdown and JSON reports are written under `datamate/reports/`.
5. **Ask before fixing.** Nothing is fixed unless you confirm. Fixes run only on a copy and produce a change log containing file, row, column, before, after, and reason. Undo restores the original copy.

The quality score is `max(0, 100 − severity penalties)`. Its low/medium/high weights are **heuristic, not validated**. Use it to prioritize cleaning, not to judge whether a dataset is truthful or profitable.

## What it cannot do

- It does not understand your business or guarantee better decisions, insights, or profits.
- Ambiguous dates such as `01/02/2026` are skipped, never guessed.
- ID checks compare length only; they do not validate GSTIN or any government identifier.
- IQR outliers are statistical flags, not proof of bad data. In the current eight-file ground-truth evaluation, IQR produced all eight unplanted flags; see `SPREADSHEET_CHECK_EVALUATION.md`.
- Near-duplicate suggestions can be wrong. Distinct names may look similar, so review before merging.
- Automatic fixes currently support CSV copies only. XLSX can be checked but is not automatically fixed.
- Arithmetic checks support quantity, price, totals, and fractional discounts. Tax, returns, and other business rules may need separate logic.
- The score is not a calibrated probability or a scientific accuracy measure.
- Docker-backed sandbox tests require a running Docker Linux engine; they are not proof of local sandbox operation when Docker is unavailable.

## Evidence

`SPREADSHEET_CHECK_EVALUATION.md` contains the complete per-type precision/recall table and every miss and false alarm. README lists the commands, dates, and results.
