<div align="center">
  <img src="docs/assets/datamate-report-cover.png" alt="DataMate executive report cover" width="720" />

  # DataMate

  **Your CSV has a story. Ask for it.**

  Turn a spreadsheet and a plain-English question into a polished analysis report.

  [Start in 60 seconds](#start-in-60-seconds) · [See the output](#see-what-you-get) · [Report an issue](https://github.com/dhanvinmakwana18/DataMate/issues)

  [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
  ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
  [![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/dhanvinmakwana18/DataMate/pulls)
  [![GitHub stars](https://img.shields.io/github/stars/dhanvinmakwana18/DataMate?style=social)](https://github.com/dhanvinmakwana18/DataMate/stargazers)
</div>

---

A CSV lands in your inbox. Someone asks for **“the key trends by 3pm.”**

You could open a notebook, inspect columns, write pandas, tune charts, and format a PDF.

**Or you could just ask DataMate.**

> No notebook setup. No dashboard project. No report-formatting marathon.

## One file. One question. One report.

| Step | You type | You get |
| --- | --- | --- |
| **1. See the shape** | `/schema energy.csv` | Columns, types, nulls, unique counts, and sample values |
| **2. Ask the question** | `/analyze energy.csv How did the energy mix change?` | Analysis with your full goal preserved |
| **3. Share the answer** | `~/DataMate/reports/` | A professional PDF with KPIs, findings, and visuals |

## See what you get

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/datamate-report-cover.png" alt="DataMate executive report cover with KPI band" width="420" /><br />
      <strong>A cover people will actually read</strong><br />
      Dataset, quality score, row count, and task type — immediately visible.
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/datamate-report-visuals.png" alt="DataMate report visual appendix with missing-value chart" width="420" /><br />
      <strong>Evidence, not decoration</strong><br />
      Real charts from the analysis, with “what this shows” and “why it matters.”
    </td>
  </tr>
</table>

## Made for the questions people actually ask

- “What’s in this file?”
- “Which columns have missing values?”
- “What changed over time?”
- “Can I run a quick `SELECT`?”
- “Can you send me a PDF I can forward?”

DataMate is for that moment — when you need a useful answer, not another tool to configure.

## Why it saves time

**Less setup.** Install once, then work from the terminal.

**Less glue work.** Schema previews, analysis, tables, charts, and PDF layout come together in one flow.

**Less rework.** Your goal is passed intact — spaces, backticks, quotes, and `&` are not split into fake files or executed by a shell.

**Less hunting for output.** Reports land in `~/DataMate/reports/` by default.

## Why it costs less

- **Open source** — no DataMate subscription.
- **Local descriptive analysis** — run it on your machine.
- **Your provider, your key** — model-backed features use the provider you configure; there is no separate DataMate AI bill.
- **No unnecessary modeling** — descriptive questions do not force predictive model training.

## Start in 60 seconds

Requires Python 3.9+.

```bash
pip install -r requirements.txt
pip install -e .
datamate
```

Then try a real question:

```text
DataMate ❯ /schema energy.csv
DataMate ❯ /analyze energy.csv What changed over time?
```

Or run read-only SQL:

```text
DataMate ❯ /query --db sqlite:///sales.db "SELECT region, COUNT(*) AS orders FROM your_table GROUP BY region"
```

`SELECT` and `WITH` are allowed. Mutations are refused.

## Small details. Big difference.

| Detail | Why it matters |
| --- | --- |
| `/an` + Enter expands to `/analyze` | Less typing when the prefix is unambiguous |
| `?` opens the command guide | Help is one keystroke away |
| Ctrl+C exits cleanly | No forced `/quit` ritual |
| Read-only SQL | Explore a database without mutation risk |
| Honest reports | The PDF renders analysis outputs; the generator does not add metrics |

## Use it for the right job

Use a notebook when you want to build a custom workflow. Use a BI suite when you need shared dashboards and ongoing reporting.

**Use DataMate when a file arrives and you need a clear answer you can share.**

DataMate is under active development. It is useful today, but it is not a full BI platform.

## Privacy, in plain English

Your data files stay on your machine. When AI features are used, inference goes to your configured provider with your key. Keep secrets in `.env` — never commit them.

## If this is your kind of tool

**Give it a ⭐.** It helps other people find a faster path from spreadsheet to answer.

Issues and focused pull requests are welcome: [open an issue](https://github.com/dhanvinmakwana18/DataMate/issues).

## License

[MIT](LICENSE)

<details>
<summary><strong>Verification, evidence & known limitations</strong></summary>

### Product test evidence

| Claim | Evidence |
| --- | --- |
| CLI, parser, SQL, premium PDF, missingness chart, and report-generator tests pass | `python -m pytest tests/test_cli_repl.py tests/test_sql_tools.py tests/test_analyze_args.py tests/backend/test_premium_pdf.py tests/backend/test_missingness_chart.py tests/backend/test_report_generator.py -q` → `53 passed, 1 warning in 6.21s` |
| Exact OWID analysis completed without fake-file warnings or shell errors | `python C:\Users\TONY\AppData\Local\Temp\opencode\run_owid_pipeline.py` → `CLI RETURN CODE: 0`; output included `Datasets ready for analysis: 1 file(s) resolved.` and `Enterprise Report Saved To: C:\Users\TONY\DataMate\reports\owid_energy_9agent_swarm_report_1797177313.pdf` |
| Generated PDF opens and has a cover, content, and visual appendix | PyMuPDF inspection of `owid_energy_9agent_swarm_report_1797177313.pdf` → `PAGES: 3`; metadata included `title: Executive Analytics Report — owid_energy` and `author: DataMate` |
| Fresh-install quick start | **Unverified** in a clean virtual environment during this session; install commands are retained from the previous README. |

### Spreadsheet-check verification

Documentation: [How it works and its limits](docs/SPREADSHEET_CHECK.md). The [ground-truth report](docs/SPREADSHEET_CHECK_EVALUATION.md) lists every miss and false alarm.

| Check | Evidence (command) | Date | Result |
|---|---|---|---|
| Ground-truth evaluator tests | `python -m pytest tests/backend/test_ground_truth_evaluation.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 2 passed, 0 failed, 0 skipped |
| Eight-file ground-truth comparison | `python scripts/evaluate_ground_truth.py C:\Users\TONY\AppData\Local\Temp\opencode\ground_truth_eval_0un1dcn0 --output docs/SPREADSHEET_CHECK_EVALUATION.md` | 2026-12-15 | 15 problem types; 0 misses and 8 false alarms, all IQR. IQR precision 0.111 and recall 1.000; every other type scored 1.000 for both |
| CLI safety and normal runs | `python -m pytest tests/backend/test_check_command.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 5 passed, 1 skipped (symlink unavailable), 0 failed |
| Docker sandbox runner | `python -m pytest tests/backend/test_sandbox_runner.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 31 passed, 0 failed, 0 skipped in 82.44s with Docker running |

### Known issues

- **IQR needs review:** outliers are statistical flags, not proof of bad data. In the eight-file ground-truth comparison, IQR produced all 8 unplanted flags (precision 0.111); every other detector had no misses or false alarms.
- **Heuristic score:** severity weights are labeled “heuristic, not validated.” The score prioritizes cleaning and is not a probability of data accuracy.
- **Limited automatic fixes:** copy-only fixes currently support CSV. XLSX is supported for checking, not automatic fixing.
- **Dates and IDs:** ambiguous dates are skipped rather than guessed. ID checks compare length only and do not validate government identifiers.
- **Platform-dependent symlink test:** one CLI safety test skipped because the system could not create a symlink.

</details>
