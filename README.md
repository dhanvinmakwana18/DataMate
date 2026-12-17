<div align="center">

# DataMate

**Ask a question about your data. Get a report worth sharing.**

Local-first analysis for people who want answers, not plumbing.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)

</div>

## Why you'll like it

You have a CSV and a question. DataMate turns that into a readable analysis and a polished PDF — no notebook setup, no dashboard build, no report-formatting marathon.

| You want to… | DataMate helps you… |
| --- | --- |
| Understand a new file | Preview its columns, types, nulls, and sample values |
| Ask a real question | Write it in plain English, including the messy punctuation |
| Check a database | Run read-only SQL and see the result as a clean table |
| Share the answer | Export a professional PDF with the findings and charts |
| Stay in control | Keep your files local and use your own provider/key for AI features |

## Save time

**From question to report in one command.** No boilerplate notebook, no chart styling, no PDF layout work.

```text
DataMate ❯ /analyze energy.csv How did the energy mix change over time?
```

DataMate resolves the dataset, preserves your full question, runs the analysis, and saves the report to `~/DataMate/reports/`.

## Save cost

- **Open source** — no DataMate subscription.
- **Local analysis** — descriptive work runs on your machine.
- **Your provider, your choice** — model-backed features use the provider and key you configure; there is no separate DataMate AI bill.
- **No unnecessary AI** — descriptive questions do not force predictive model training.

## Your first minute

Requires Python 3.9+.

```bash
pip install -r requirements.txt
pip install -e .
datamate
```

Then try:

```text
DataMate ❯ /schema energy.csv
DataMate ❯ /analyze energy.csv What changed over time?
```

Want SQL instead?

```text
DataMate ❯ /query --db sqlite:///sales.db "SELECT region, COUNT(*) AS orders FROM your_table GROUP BY region"
```

Queries are read-only: `SELECT` and `WITH` statements are allowed; mutations are refused.

## Tiny details that feel good

- **`/an` + Enter** expands to `/analyze` when the prefix is unambiguous.
- **`?`** opens the command guide.
- **Ctrl+C** exits cleanly.
- **Your goal stays intact** — spaces, quotes, backticks, and `&` are not mistaken for extra files or shell commands.
- **Reports don't invent numbers** — the PDF renders analysis outputs; the report generator does not add metrics.

## Why not just use a notebook or a BI suite?

Use a notebook when you want to build a custom workflow. Use a BI suite when you need shared dashboards and ongoing reporting.

**Use DataMate when you want a fast first answer from a file, without turning that question into a project.**

## Who it's for

Analysts, students, founders, and teams with tabular data who need to inspect, understand, query, and share findings quickly.

DataMate is under active development. It is useful today, but it is not a full BI platform or a replacement for every data workflow.

## Commands worth knowing

| Command | What it does |
| --- | --- |
| `/schema <file>` | Preview a CSV, Parquet, Excel, or SQLite schema |
| `/analyze <file> <goal>` | Analyze data and create the executive PDF |
| `/query --db <connection> "SELECT …"` | Run read-only SQL |
| `/help` or `?` | Show all commands |
| `/model` | Switch the configured model |
| `/doctor` | Check environment and dependencies |

## Privacy in one sentence

Your data files stay on your machine; when AI features are used, inference goes to your configured provider with your key. Keep secrets in `.env` — never commit them.

## Contributing

Issues and focused pull requests are welcome. Please run the relevant tests before submitting changes.

If DataMate saves you an afternoon, a ⭐ helps someone else find it.

## Verification

Spreadsheet-check documentation: [How it works and its limits](docs/SPREADSHEET_CHECK.md). The [ground-truth report](docs/SPREADSHEET_CHECK_EVALUATION.md) lists every miss and false alarm.

| Check | Evidence (command) | Date | Result |
|---|---|---|---|
| Ground-truth evaluator tests | `python -m pytest tests/backend/test_ground_truth_evaluation.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 2 passed, 0 failed, 0 skipped |
| Eight-file ground-truth comparison | `python scripts/evaluate_ground_truth.py C:\Users\TONY\AppData\Local\Temp\opencode\ground_truth_eval_0un1dcn0 --output docs/SPREADSHEET_CHECK_EVALUATION.md` | 2026-12-15 | 15 problem types; 0 misses and 8 false alarms, all IQR. IQR precision 0.111 and recall 1.000; every other type scored 1.000 for both |
| CLI safety and normal runs | `python -m pytest tests/backend/test_check_command.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 5 passed, 1 skipped (symlink unavailable), 0 failed |
| Docker sandbox runner | `python -m pytest tests/backend/test_sandbox_runner.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 31 passed, 0 failed, 0 skipped in 82.44s with Docker running |

## Known issues

- **IQR needs review:** outliers are statistical flags, not proof of bad data. In the eight-file ground-truth comparison, IQR produced all 8 unplanted flags (precision 0.111); every other detector had no misses or false alarms.
- **Heuristic score:** severity weights are labeled “heuristic, not validated.” The score prioritizes cleaning and is not a probability of data accuracy.
- **Limited automatic fixes:** copy-only fixes currently support CSV. XLSX is supported for checking, not automatic fixing.
- **Dates and IDs:** ambiguous dates are skipped rather than guessed. ID checks compare length only and do not validate government identifiers.
- **Platform-dependent symlink test:** one CLI safety test skipped because the system could not create a symlink.

---

## License

[MIT](LICENSE)

<details>
<summary><strong>Verification</strong></summary>

### Test evidence

| Claim | Evidence |
| --- | --- |
| CLI, parser, SQL, premium PDF, missingness chart, and report-generator tests pass | `python -m pytest tests/test_cli_repl.py tests/test_sql_tools.py tests/test_analyze_args.py tests/backend/test_premium_pdf.py tests/backend/test_missingness_chart.py tests/backend/test_report_generator.py -q` → `53 passed, 1 warning in 6.21s` |
| Exact OWID analysis completed without fake-file warnings or shell errors | `python C:\Users\TONY\AppData\Local\Temp\opencode\run_owid_pipeline.py` → `CLI RETURN CODE: 0`; output included `Datasets ready for analysis: 1 file(s) resolved.` and `Enterprise Report Saved To: C:\Users\TONY\DataMate\reports\owid_energy_9agent_swarm_report_1797177313.pdf` |
| Generated PDF opens and has a cover, content, and visual appendix | PyMuPDF inspection of `owid_energy_9agent_swarm_report_1797177313.pdf` → `PAGES: 3`; metadata included `title: Executive Analytics Report — owid_energy` and `author: DataMate` |
| Fresh-install quick start | **Unverified** in a clean virtual environment during this session; install commands are retained from the previous README. |

</details>
