"""Compute scoped real-data TP/FP/FN, precision, and recall for spreadsheet checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Dict, Optional, Sequence

from backend.core.spreadsheet_check import load_table, run_all_detectors
from backend.core.spreadsheet_check.evaluation import (
    fact_types,
    objective_ground_truth,
    one_edit_candidates,
    predicted_facts,
    score_facts,
)


def _candidate_digest(candidates) -> str:
    payload = json.dumps(
        sorted(candidates), separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _format_metric(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def evaluate_source(
    area: str,
    path: Path,
    review: Dict[str, object],
    reference_date: Optional[date] = None,
) -> Dict[str, object]:
    table = load_table(path)
    source_name = path.name
    candidates = one_edit_candidates(table)
    candidate_evidence = review["candidate_sets"].get(source_name)
    if candidate_evidence is None:
        raise ValueError(f"No reviewed candidate-set evidence for {source_name}")
    actual_digest = _candidate_digest(candidates)
    if (
        candidate_evidence["count"] != len(candidates)
        or candidate_evidence["sha256"] != actual_digest
    ):
        raise ValueError(
            f"Reviewed candidate set does not match {source_name}; review new/changed data"
        )

    truth = objective_ground_truth(table, reference_date=reference_date)
    predicted = predicted_facts(run_all_detectors(table, reference_date=reference_date))
    ambiguous = {
        item["detector"]: item
        for item in review["ambiguous"]
        if item["source"] == source_name
    }

    metrics: Dict[str, object] = {}
    for detector in fact_types():
        if detector in ambiguous:
            ambiguity = ambiguous[detector]
            metrics[detector] = {
                "status": "excluded_ambiguous",
                "tp": None,
                "fp": None,
                "fn": None,
                "precision": None,
                "recall": None,
                "ambiguous_fact_count": ambiguity["fact_count"],
                "reason": ambiguity["reason"],
            }
        else:
            metrics[detector] = {
                "status": "scored",
                **score_facts(truth[detector], predicted[detector]),
            }

    return {
        "area": area,
        "source_path": str(path),
        "row_count": len(table.rows),
        "reviewed_negative_one_edit_pairs": len(candidates),
        "candidate_set_sha256": actual_digest,
        "metrics": metrics,
    }


def _overall(results) -> Dict[str, object]:
    overall: Dict[str, object] = {}
    for detector in fact_types():
        tp = fp = fn = 0
        for result in results:
            metric = result["metrics"][detector]
            if metric["status"] == "scored":
                tp += metric["tp"]
                fp += metric["fp"]
                fn += metric["fn"]
        precision_denominator = tp + fp
        recall_denominator = tp + fn
        overall[detector] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / precision_denominator if precision_denominator else None,
            "recall": tp / recall_denominator if recall_denominator else None,
        }
    return overall


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference-date",
        type=lambda value: date.fromisoformat(value),
        default=None,
        help="ISO date used for future-date checks (default: today)",
    )
    parser.add_argument(
        "--review-config",
        type=Path,
        default=Path("configs/spreadsheet_check_real_data_review.json"),
    )
    parser.add_argument("sources", nargs="+", help="Sources in AREA=PATH form")
    args = parser.parse_args(argv)
    review = json.loads(args.review_config.read_text(encoding="utf-8"))

    results = []
    for specification in args.sources:
        area, raw_path = specification.split("=", 1)
        result = evaluate_source(
            area, Path(raw_path), review, reference_date=args.reference_date
        )
        results.append(result)
        print(f"SOURCE {area} | {Path(raw_path).name}")
        for detector, metric in result["metrics"].items():
            if metric["status"] == "excluded_ambiguous":
                print(
                    f"  {detector} | EXCLUDED ambiguous={metric['ambiguous_fact_count']}"
                )
            else:
                print(
                    f"  {detector} | TP={metric['tp']} FP={metric['fp']} FN={metric['fn']} "
                    f"P={_format_metric(metric['precision'])} R={_format_metric(metric['recall'])}"
                )
        print(
            f"  reviewed_negative_one_edit_pairs={result['reviewed_negative_one_edit_pairs']}"
        )

    overall = _overall(results)
    print("OVERALL")
    for detector, metric in overall.items():
        print(
            f"  {detector} | TP={metric['tp']} FP={metric['fp']} FN={metric['fn']} "
            f"P={_format_metric(metric['precision'])} R={_format_metric(metric['recall'])}"
        )

    report = {
        "scope": (
            "Exhaustive objective-pattern labels plus reviewed formatting/alias groups and "
            "every one-edit candidate. Broader semantic equivalence is not scored."
        ),
        "reviewer": review["reviewer"],
        "candidate_sets_verified": True,
        "sources": results,
        "overall": overall,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Areas: {len({result['area'] for result in results})} | Sources: {len(results)}")
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
