from __future__ import annotations

from receipts_analysis.prompts import build_messages


def loose_inference_messages(input_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You extract receipt information and return JSON."},
        {
            "role": "user",
            "content": (
                "Extract the merchant, address, date, total, currency, and any available "
                "line items from this receipt OCR text. Return JSON only.\n\n"
                f"{input_text.strip()}"
            ),
        },
    ]


def schema_guided_inference_messages(input_text: str) -> list[dict[str, str]]:
    return build_messages(input_text)[:2]

