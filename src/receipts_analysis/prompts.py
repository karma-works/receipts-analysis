from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = (
    "You extract structured receipt information. Return only JSON that matches "
    "the provided template. Use null for missing scalar values and [] for "
    "missing repeated values."
)


def json_template() -> str:
    return """{
  "merchant_name": null,
  "merchant_address": null,
  "transaction_date": null,
  "total_amount": null,
  "currency": null,
  "line_items": [
    {
      "description": null,
      "quantity": null,
      "unit_price": null,
      "total_price": null
    }
  ]
}"""


def build_instruction(input_text: str) -> str:
    return (
        "Extract receipt information from the OCR text.\n\n"
        "JSON template:\n"
        f"{json_template()}\n\n"
        "OCR text:\n"
        f"{input_text.strip()}\n\n"
        "Return only the completed JSON object."
    )


def build_messages(input_text: str, target: dict[str, Any] | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_instruction(input_text)},
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": json.dumps(target, ensure_ascii=False)})
    return messages
