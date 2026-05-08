from __future__ import annotations

from copy import deepcopy
from typing import Any

from jsonschema import Draft202012Validator


RECEIPT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://example.local/receipt_v1.schema.json",
    "title": "ReceiptExtractionV1",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "merchant_name",
        "merchant_address",
        "transaction_date",
        "total_amount",
        "currency",
        "line_items",
    ],
    "properties": {
        "merchant_name": {"type": ["string", "null"]},
        "merchant_address": {"type": ["string", "null"]},
        "transaction_date": {
            "type": ["string", "null"],
            "pattern": r"^\d{4}-\d{2}-\d{2}$",
        },
        "total_amount": {"type": ["number", "null"]},
        "currency": {"type": ["string", "null"]},
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "quantity", "unit_price", "total_price"],
                "properties": {
                    "description": {"type": "string"},
                    "quantity": {"type": ["number", "null"]},
                    "unit_price": {"type": ["number", "null"]},
                    "total_price": {"type": ["number", "null"]},
                },
            },
        },
    },
}

VALIDATOR = Draft202012Validator(RECEIPT_SCHEMA)


def empty_receipt() -> dict[str, Any]:
    return {
        "merchant_name": None,
        "merchant_address": None,
        "transaction_date": None,
        "total_amount": None,
        "currency": None,
        "line_items": [],
    }


def receipt_schema() -> dict[str, Any]:
    return deepcopy(RECEIPT_SCHEMA)


def validate_receipt(value: dict[str, Any]) -> list[str]:
    return [error.message for error in sorted(VALIDATOR.iter_errors(value), key=str)]


def is_valid_receipt(value: dict[str, Any]) -> bool:
    return not validate_receipt(value)

