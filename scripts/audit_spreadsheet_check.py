"""Run deterministic spreadsheet-quality detectors on supplied local files.

Example:
    python scripts/audit_spreadsheet_check.py --output audit.json sales=sales.csv

Repeat the same area name for multiple partitions, such as protein train/test.
Source files are opened read-only. The JSON report contains every issue object.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Sequence

from backend.core.spreadsheet_check import load_table, run_all_detectors


def audit_path(area: str, path: Path) -> Dict[str, object]:
    """Audit one source file and return JSON-serializable evidence."""
    table = load_table(path)
    issues = run_all_detectors(table)
    counts = Counter(issue["type"] for issue in issues)
    return {
        "area": area,
        "source_path": str(path),
        "row_count": len(table.rows),
        "column_count": len(table.fieldnames),
        "issue_counts": dict(sorted(counts.items())),
        "issues": issues,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    parser.add_argument(
        "sources",
        nargs="+",
        help="Source in AREA=PATH form; repeat an area for train/test partitions",
    )
    args = parser.parse_args(argv)

    results = []
    for specification in args.sources:
        if "=" not in specification:
            parser.error(f"Expected AREA=PATH, received: {specification}")
        area, raw_path = specification.split("=", 1)
        if not area or not raw_path:
            parser.error(f"Expected non-empty AREA=PATH, received: {specification}")
        result = audit_path(area, Path(raw_path))
        results.append(result)
        counts = ", ".join(
            f"{name}={count}" for name, count in result["issue_counts"].items()
        ) or "none"
        print(
            f"{area} | {Path(raw_path).name} | rows={result['row_count']} "
            f"columns={result['column_count']} | {counts}"
        )

    report = {
        "area_count": len({result["area"] for result in results}),
        "source_count": len(results),
        "row_numbering": (
            "1-based adapter data rows; row 0 denotes a header; "
            "protein comments and <> boundaries excluded"
        ),
        "sources": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Areas: {report['area_count']} | Sources: {report['source_count']}")
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
