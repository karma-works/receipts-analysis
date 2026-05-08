# /// script
# dependencies = [
#   "accelerate>=0.33",
#   "datasets>=2.19",
#   "huggingface_hub>=0.23",
#   "peft>=0.11",
#   "torch>=2.2",
#   "transformers>=4.43",
#   "trl>=0.9",
# ]
# ///
from __future__ import annotations

import os

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer


BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "numind/NuExtract-2.0-8B")
DATASET_REPO_ID = os.environ["DATASET_REPO_ID"]
OUTPUT_MODEL_ID = os.environ["OUTPUT_MODEL_ID"]
MAX_TRAIN_EXAMPLES = os.environ.get("MAX_TRAIN_EXAMPLES") or None
MAX_EVAL_EXAMPLES = os.environ.get("MAX_EVAL_EXAMPLES") or None


def maybe_select(dataset, max_examples: str | None):
    if not max_examples:
        return dataset
    return dataset.select(range(min(len(dataset), int(max_examples))))


def format_dataset(dataset, tokenizer):
    def format_record(record):
        messages = record["messages"]
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            text = "\n\n".join(f"{message['role']}: {message['content']}" for message in messages)
        return {"text": text}

    return dataset.map(format_record)


def main() -> None:
    dataset = load_dataset(DATASET_REPO_ID)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    train_dataset = format_dataset(maybe_select(dataset["train"], MAX_TRAIN_EXAMPLES), tokenizer)
    eval_dataset = (
        format_dataset(maybe_select(dataset.get("validation"), MAX_EVAL_EXAMPLES), tokenizer)
        if "validation" in dataset
        else None
    )

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    args = SFTConfig(
        output_dir="outputs/receipts-analysis-nuextract-lora",
        hub_model_id=OUTPUT_MODEL_ID,
        push_to_hub=True,
        max_length=2048,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        logging_steps=10,
        save_steps=100,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=100,
        report_to=[],
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=BASE_MODEL_ID,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora,
    )
    trainer.train()
    trainer.push_to_hub()


if __name__ == "__main__":
    main()
