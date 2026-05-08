from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from receipts_analysis.prompts import build_instruction, build_messages
from receipts_analysis.schema import empty_receipt, receipt_schema, validate_receipt


SROIE_KEY_MAP = {
    "company": "merchant_name",
    "merchant": "merchant_name",
    "merchant_name": "merchant_name",
    "address": "merchant_address",
    "merchant_address": "merchant_address",
    "date": "transaction_date",
    "transaction_date": "transaction_date",
    "total": "total_amount",
    "total_amount": "total_amount",
    "currency": "currency",
    "line_items": "line_items",
    "items": "line_items",
}


@dataclass(frozen=True)
class PreparedSplit:
    name: str
    records: list[dict[str, Any]]


def normalize_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def normalize_amount(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    return float(match.group(0))


def normalize_date(value: Any) -> str | None:
    text = normalize_text(value)
    if text is None:
        return None
    date_match = re.search(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}", text)
    if date_match:
        text = date_match.group(0)
    else:
        alpha_match = re.search(r"\d{1,2}[\s/-]+[A-Za-z]{3,9}[\s/-]+\d{2,4}", text)
        if alpha_match:
            text = alpha_match.group(0)
        else:
            month_first_match = re.search(r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}", text)
            if month_first_match:
                text = month_first_match.group(0)
            else:
                compact_match = re.search(r"\b\d{8}\b", text)
                if compact_match:
                    text = compact_match.group(0)
    candidates = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%d/%b/%Y",
        "%d/%B/%Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%b %d %Y",
        "%B %d %Y",
        "%d%m%Y",
        "%Y%m%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%y",
        "%d %b %y",
        "%d %B %y",
        "%m/%d/%y",
        "%m-%d-%y",
    ]
    for fmt in candidates:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return text


def normalize_line_items(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    items = []
    for item in value:
        if not isinstance(item, dict):
            continue
        description = normalize_text(item.get("description") or item.get("name") or item.get("item"))
        if description is None:
            continue
        items.append(
            {
                "description": description,
                "quantity": normalize_amount(item.get("quantity") or item.get("qty")),
                "unit_price": normalize_amount(item.get("unit_price") or item.get("price")),
                "total_price": normalize_amount(item.get("total_price") or item.get("amount")),
            }
        )
    return items


def normalize_label_text(parts: list[str]) -> str | None:
    return normalize_text(" ".join(part.strip() for part in parts if part and part.strip()))


def normalize_target(raw: dict[str, Any]) -> dict[str, Any]:
    target = empty_receipt()
    for raw_key, raw_value in raw.items():
        key = SROIE_KEY_MAP.get(raw_key.lower(), raw_key.lower())
        if key == "merchant_name":
            target[key] = normalize_text(raw_value)
        elif key == "merchant_address":
            target[key] = normalize_text(raw_value)
        elif key == "transaction_date":
            target[key] = normalize_date(raw_value)
        elif key == "total_amount":
            target[key] = normalize_amount(raw_value)
        elif key == "currency":
            target[key] = normalize_text(raw_value)
        elif key == "line_items":
            target[key] = normalize_line_items(raw_value)
    return target


def read_ocr_text(path: Path) -> str:
    lines = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split(",", 8)
        if len(parts) == 9:
            lines.append(parts[-1])
        elif line.strip():
            lines.append(line.strip())
    return "\n".join(lines)


def pair_sroie_files(root: Path, split: str) -> Iterable[tuple[str, Path, Path]]:
    split_root = root / split
    entity_dir = split_root / "entities"
    box_dir = split_root / "box"
    if not entity_dir.exists() or not box_dir.exists():
        return []
    pairs = []
    for entity_path in sorted(entity_dir.glob("*.txt")):
        stem = entity_path.stem
        box_path = box_dir / f"{stem}.txt"
        if box_path.exists():
            pairs.append((stem, box_path, entity_path))
    return pairs


def load_sroie_dir(root: Path) -> dict[str, list[dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation", "test"):
        records = []
        for record_id, ocr_path, entity_path in pair_sroie_files(root, split):
            raw_target = json.loads(entity_path.read_text(encoding="utf-8"))
            target = normalize_target(raw_target)
            errors = validate_receipt(target)
            if errors:
                raise ValueError(f"{entity_path} failed schema validation: {errors}")
            input_text = read_ocr_text(ocr_path)
            records.append(make_training_record(record_id, split, input_text, target))
        if records:
            splits[split] = records
    if "train" in splits and "validation" not in splits:
        train_records = splits["train"]
        random.Random(42).shuffle(train_records)
        val_size = max(1, int(len(train_records) * 0.1)) if len(train_records) > 1 else 0
        if val_size:
            splits["validation"] = train_records[:val_size]
            splits["train"] = train_records[val_size:]
    return splits


def make_training_record(
    record_id: str,
    split: str,
    input_text: str,
    target: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": record_id,
        "split": split,
        "schema_version": "receipt_v1",
        "input_text": input_text,
        "target_json": target,
        "instruction": build_instruction(input_text),
        "messages": build_messages(input_text, target),
    }


def make_target_from_ocr_labels(ocr_items: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[str]] = {
        "company": [],
        "address": [],
        "date": [],
        "total": [],
        "currency": [],
    }
    line_items: list[dict[str, Any]] = []
    pending_description: str | None = None
    pending_total: float | None = None

    for item in ocr_items:
        label = str(item.get("label", "other"))
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        if label in grouped:
            grouped[label].append(text)
        elif label == "line_description":
            if pending_description is not None:
                line_items.append(
                    {
                        "description": pending_description,
                        "quantity": None,
                        "unit_price": None,
                        "total_price": pending_total,
                    }
                )
                pending_total = None
            pending_description = text
        elif label == "line_total":
            if pending_description is not None:
                pending_total = normalize_amount(text)

    if pending_description is not None:
        line_items.append(
            {
                "description": pending_description,
                "quantity": None,
                "unit_price": None,
                "total_price": pending_total,
            }
        )

    target = empty_receipt()
    target["merchant_name"] = normalize_label_text(grouped["company"])
    target["merchant_address"] = normalize_label_text(grouped["address"])
    target["transaction_date"] = normalize_date(normalize_label_text(grouped["date"]))
    target["total_amount"] = normalize_amount(normalize_label_text(grouped["total"]))
    target["currency"] = normalize_label_text(grouped["currency"])
    target["line_items"] = line_items
    return target


def load_sroie_hub_dataset(dataset_id: str, split_name: str = "train") -> dict[str, list[dict[str, Any]]]:
    try:
        from datasets import Image, load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the datasets package to prepare from Hugging Face Hub.") from exc

    dataset = load_dataset(dataset_id, split=split_name)
    if "image" in dataset.features:
        dataset = dataset.cast_column("image", Image(decode=False))
    if "ocr" not in dataset.features:
        raise ValueError(f"{dataset_id} does not expose an 'ocr' field.")

    records = []
    for index, row in enumerate(dataset):
        ocr_items = row["ocr"]
        input_text = "\n".join(str(item.get("text", "")).strip() for item in ocr_items if item.get("text"))
        target = make_target_from_ocr_labels(ocr_items)
        errors = validate_receipt(target)
        if errors:
            raise ValueError(f"{dataset_id} row {index} failed schema validation: {errors}")
        records.append(make_training_record(f"sroie-{index:05d}", "unsplit", input_text, target))

    random.Random(42).shuffle(records)
    total = len(records)
    test_size = max(1, int(total * 0.1))
    validation_size = max(1, int(total * 0.1))
    test_records = records[:test_size]
    validation_records = records[test_size : test_size + validation_size]
    train_records = records[test_size + validation_size :]
    splits = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }
    for split, split_records in splits.items():
        for record in split_records:
            record["split"] = split
    return splits


def write_prepared_splits(output_dir: Path, splits: dict[str, list[dict[str, Any]]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    (output_dir / "schema.json").write_text(
        json.dumps(receipt_schema(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "receipt_v1",
        "splits": {split: len(records) for split, records in splits.items()},
        "label_policy": "Only labels present in SROIE annotations are used.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def prepare_from_directory(input_dir: Path | None, output_dir: Path, hub_dataset: str | None = None) -> None:
    if hub_dataset:
        splits = load_sroie_hub_dataset(hub_dataset)
    elif input_dir:
        splits = load_sroie_dir(input_dir)
    else:
        raise ValueError("Provide --input-dir or --hub-dataset.")
    if not splits:
        raise ValueError(
            "No SROIE split files found. Expected train/test directories with "
            "box/*.txt and entities/*.txt files."
        )
    write_prepared_splits(output_dir, splits)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare local SROIE annotations as JSONL.")
    parser.add_argument("--input-dir", help="Local SROIE root directory.")
    parser.add_argument(
        "--hub-dataset",
        help="Hub dataset with OCR labels. Recommended: arvindrajan92/sroie_document_understanding.",
    )
    parser.add_argument("--output-dir", required=True, help="Output directory for JSONL records.")
    args = parser.parse_args(argv)
    prepare_from_directory(Path(args.input_dir) if args.input_dir else None, Path(args.output_dir), args.hub_dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
