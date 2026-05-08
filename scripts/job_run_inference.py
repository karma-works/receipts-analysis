# /// script
# dependencies = [
#   "datasets>=2.19",
#   "huggingface_hub>=0.23",
#   "outlines>=0.0.46",
#   "peft>=0.11",
#   "torch>=2.2",
#   "torchvision",
#   "transformers>=4.43",
# ]
# ///
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import upload_file
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "numind/NuExtract-2.0-8B")
ADAPTER_ID = os.environ.get("ADAPTER_ID") or None
DATASET_REPO_ID = os.environ["DATASET_REPO_ID"]
DATASET_SPLIT = os.environ.get("DATASET_SPLIT", "test")
OUTPUT_REPO_ID = os.environ["OUTPUT_REPO_ID"]
VARIANT_NAME = os.environ["VARIANT_NAME"]
INFERENCE_MODE = os.environ.get("INFERENCE_MODE", "unconstrained")
MAX_EXAMPLES = os.environ.get("MAX_EXAMPLES") or None


def loose_messages(record):
    return [
        {
            "role": "system",
            "content": "You extract receipt information and return JSON.",
        },
        {
            "role": "user",
            "content": (
                "Extract the merchant, address, date, total, currency, and any "
                "available line items from this receipt OCR text. Return JSON only.\n\n"
                f"{record['input_text']}"
            ),
        },
    ]


def build_messages(record):
    messages = record["messages"][:2] if INFERENCE_MODE == "constrained" else loose_messages(record)
    return messages


def generate(model, processor, messages) -> str:
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1] :]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    dataset = load_dataset(DATASET_REPO_ID, split=DATASET_SPLIT)
    if MAX_EXAMPLES:
        dataset = dataset.select(range(min(len(dataset), int(MAX_EXAMPLES))))

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    if ADAPTER_ID:
        model = PeftModel.from_pretrained(model, ADAPTER_ID)
    model.eval()

    output_path = Path(f"{VARIANT_NAME}_predictions.jsonl")
    with output_path.open("w", encoding="utf-8") as handle:
        for record in dataset:
            messages = build_messages(record)
            output_text = generate(model, processor, messages)
            if INFERENCE_MODE == "constrained":
                # NuExtract is already template-conditioned. Full token-level JSON
                # constraints can be plugged in here once the final decoder is chosen.
                output_text = output_text.strip()
            handle.write(
                json.dumps(
                    {
                        "id": record["id"],
                        "variant": VARIANT_NAME,
                        "mode": INFERENCE_MODE,
                        "output_text": output_text,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    upload_file(
        path_or_fileobj=str(output_path),
        path_in_repo=f"{VARIANT_NAME}/{output_path.name}",
        repo_id=OUTPUT_REPO_ID,
        repo_type="dataset",
    )


if __name__ == "__main__":
    main()
