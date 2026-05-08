import json

from receipts_analysis.json_utils import extract_json_object
from receipts_analysis.metrics import evaluate
from receipts_analysis.schema import empty_receipt, is_valid_receipt


def test_empty_receipt_is_schema_valid():
    assert is_valid_receipt(empty_receipt())


def test_extract_json_object_ignores_surrounding_text():
    parsed, error = extract_json_object('```json\n{"merchant_name": "Shop"}\n```')
    assert error is None
    assert parsed == {"merchant_name": "Shop"}


def test_evaluate_counts_valid_json_and_matching_field():
    target = empty_receipt()
    target["merchant_name"] = "ACME"
    gold = [{"id": "1", "target_json": target}]
    pred = [{"id": "1", "output_text": json.dumps(target)}]
    metrics = evaluate(gold, pred)
    assert metrics["syntactic"]["json_valid_rate"] == 1.0
    assert metrics["syntactic"]["schema_valid_rate"] == 1.0
    assert metrics["fields"]["merchant_name"]["f1"] == 1.0

