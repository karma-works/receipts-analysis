# Run Log

## 2026-05-08

### Completed

- Verified Hugging Face token for user `karma-works`.
- Created Hugging Face repos:
  - `karma-works/receipts-analysis-sroie-data`
  - `karma-works/receipts-analysis-nuextract-lora`
  - `karma-works/receipts-analysis-eval`
- Prepared SROIE-derived JSONL records from `arvindrajan92/sroie_document_understanding`.
- Uploaded prepared data artifact:
  - https://huggingface.co/datasets/karma-works/receipts-analysis-sroie-data

Prepared splits:

| Split | Records |
| --- | ---: |
| train | 522 |
| validation | 65 |
| test | 65 |

### Blocked

Initial Hugging Face Jobs smoke inference submission failed with `402 Payment Required`.

Hugging Face error:

```text
Pre-paid credit balance is insufficient - add more credits to your account to use Jobs.
```

Next step after adding credits:

```bash
.venv/bin/python scripts/run_inference.py \
  --namespace karma-works \
  --variant-name smoke_baseline_constrained \
  --mode constrained \
  --max-examples 2 \
  --flavor a10g-large \
  --timeout 1h \
  --detach \
  --submit
```

### After Balance Top-Up

Submitted smoke inference jobs:

| Variant | Job ID | Result |
| --- | --- | --- |
| `smoke_baseline_constrained` | `69fd8b40aff1cd33e8f306fc` | Failed: used `AutoModelForCausalLM` with a Qwen2.5-VL config |
| `smoke_baseline_constrained_v2` | `69fd8b98aff1cd33e8f30702` | Failed: Qwen2.5-VL processor required `torchvision` |
| `smoke_baseline_constrained_v3` | `69fd8bdf317220dbbd1a659d` | Completed |
| `smoke_baseline_constrained_v4` | `69fd8cf8aff1cd33e8f30716` | Completed |

Fixes applied:

- Switched inference from `AutoModelForCausalLM` to `Qwen2_5_VLForConditionalGeneration`.
- Switched inference from tokenizer-only loading to `AutoProcessor`.
- Added `torchvision` to the inference job dependencies.
- Tightened the JSON template to show the expected line-item object shape.

Smoke v3 artifacts:

- Predictions: https://huggingface.co/datasets/karma-works/receipts-analysis-eval/tree/main/smoke_baseline_constrained_v3
- Metrics: https://huggingface.co/datasets/karma-works/receipts-analysis-eval/blob/main/smoke_baseline_constrained_v3/smoke_metrics.json

Smoke v3 metrics:

| Metric | Value |
| --- | ---: |
| JSON valid rate | 1.0 |
| Schema valid rate | 0.0 |
| No extra text rate | 1.0 |
| Merchant name F1 | 0.5 |
| Merchant address F1 | 1.0 |
| Transaction date F1 | 0.5 |
| Total amount F1 | 1.0 |

The schema-valid rate was 0 because the base model produced valid JSON but used alternate field shapes for line items and string/extended date values. Smoke v4 was submitted after tightening the prompt template.

Smoke v4 artifacts:

- Predictions: https://huggingface.co/datasets/karma-works/receipts-analysis-eval/tree/main/smoke_baseline_constrained_v4
- Metrics: https://huggingface.co/datasets/karma-works/receipts-analysis-eval/blob/main/smoke_baseline_constrained_v4/smoke_metrics.json

Smoke v4 metrics:

| Metric | Value |
| --- | ---: |
| JSON valid rate | 1.0 |
| Raw schema valid rate | 0.0 |
| Normalized schema valid rate | 1.0 |
| No extra text rate | 1.0 |
| Merchant name F1 | 0.5 |
| Merchant address F1 | 1.0 |
| Transaction date F1 | 0.5 |
| Total amount F1 | 1.0 |

The stricter prompt fixed the line-item key names. Raw schema validity remains 0 on the smoke subset because the base model emits some numeric values as strings and one timestamp includes a time component. The normalized schema-valid rate is 1.0 after evaluator-side scalar/date normalization.
