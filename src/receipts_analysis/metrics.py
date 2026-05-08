from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from receipts_analysis.json_utils import extract_json_object, read_jsonl
from receipts_analysis.schema import validate_receipt
from receipts_analysis.data import normalize_amount, normalize_date


FIELD_NAMES = [
    "merchant_name",
    "merchant_address",
    "transaction_date",
    "total_amount",
    "currency",
]


def normalize_scalar(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, int):
        return f"{float(value):.2f}"
    text = str(value).strip().lower()
    return " ".join(text.split()) or None


def normalize_prediction_object(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    normalized = dict(value)
    normalized["total_amount"] = normalize_amount(normalized.get("total_amount"))
    normalized["transaction_date"] = normalize_date(normalized.get("transaction_date"))
    line_items = []
    for item in normalized.get("line_items") or []:
        if not isinstance(item, dict):
            continue
        line_items.append(
            {
                "description": str(item.get("description") or ""),
                "quantity": normalize_amount(item.get("quantity")),
                "unit_price": normalize_amount(item.get("unit_price")),
                "total_price": normalize_amount(item.get("total_price")),
            }
        )
    normalized["line_items"] = line_items
    return normalized


def field_counts(gold_records: list[dict[str, Any]], pred_records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {field: Counter() for field in FIELD_NAMES}
    pred_by_id = {record["id"]: record for record in pred_records if "id" in record}

    for gold in gold_records:
        if gold["id"] not in pred_by_id:
            continue
        gold_target = gold["target_json"]
        pred_record = pred_by_id.get(gold["id"], {})
        pred = pred_record.get("parsed_json") or {}
        for field in FIELD_NAMES:
            gold_value = normalize_scalar(gold_target.get(field))
            pred_value = normalize_scalar(pred.get(field))
            if pred_value is not None:
                counts[field]["predicted"] += 1
            if gold_value is not None:
                counts[field]["gold"] += 1
            if gold_value is not None and pred_value == gold_value:
                counts[field]["correct"] += 1

    metrics = {}
    for field, counter in counts.items():
        precision = counter["correct"] / counter["predicted"] if counter["predicted"] else 0.0
        recall = counter["correct"] / counter["gold"] if counter["gold"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[field] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "correct": counter["correct"],
            "predicted": counter["predicted"],
            "gold": counter["gold"],
        }
    return metrics


def parse_prediction_records(raw_predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parsed = []
    for record in raw_predictions:
        output = record.get("output_text") or record.get("prediction") or ""
        parsed_json, parse_error = extract_json_object(output)
        normalized_json = normalize_prediction_object(parsed_json)
        schema_errors = validate_receipt(parsed_json) if isinstance(parsed_json, dict) else []
        normalized_schema_errors = (
            validate_receipt(normalized_json) if isinstance(normalized_json, dict) else []
        )
        parsed.append(
            {
                **record,
                "parsed_json": parsed_json,
                "normalized_json": normalized_json,
                "parse_error": parse_error,
                "schema_errors": schema_errors,
                "normalized_schema_errors": normalized_schema_errors,
                "json_valid": parsed_json is not None,
                "schema_valid": parsed_json is not None and not schema_errors,
                "normalized_schema_valid": normalized_json is not None and not normalized_schema_errors,
                "no_extra_text": parsed_json is not None and output.strip().startswith("{") and output.strip().endswith("}"),
            }
        )
    return parsed


def evaluate(gold_records: list[dict[str, Any]], raw_predictions: list[dict[str, Any]]) -> dict[str, Any]:
    predictions = parse_prediction_records(raw_predictions)
    total = len(predictions)
    syntactic = {
        "count": total,
        "json_valid_rate": sum(1 for item in predictions if item["json_valid"]) / total if total else 0.0,
        "schema_valid_rate": sum(1 for item in predictions if item["schema_valid"]) / total if total else 0.0,
        "normalized_schema_valid_rate": sum(1 for item in predictions if item["normalized_schema_valid"]) / total if total else 0.0,
        "no_extra_text_rate": sum(1 for item in predictions if item["no_extra_text"]) / total if total else 0.0,
    }
    return {
        "syntactic": syntactic,
        "fields": field_counts(gold_records, predictions),
        "line_items": {
            "status": "not_measured_for_v1",
            "reason": "V1 uses only labels present in SROIE annotations; line-item metrics require explicit line-item labels.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate receipt extraction predictions.")
    parser.add_argument("--gold", required=True, help="Gold JSONL prepared by prepare_sroie.py.")
    parser.add_argument("--predictions", required=True, help="Prediction JSONL with id and output_text.")
    parser.add_argument("--output", required=True, help="Path for metrics JSON.")
    args = parser.parse_args(argv)

    gold_records = read_jsonl(args.gold)
    raw_predictions = read_jsonl(args.predictions)
    metrics = evaluate(gold_records, raw_predictions)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
