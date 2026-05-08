# Implementation Plan: Receipt Extraction Fine-Tuning Experiment

## Purpose

This project is a learning artifact for understanding the supervised fine-tuning feedback loop for structured extraction. The goal is not to build a production receipt parser. The goal is to run a documented experiment that starts with a small open model, fine-tunes it with LoRA on SROIE-style receipt extraction, evaluates the model, and explains what improved, what failed, and why.

The core learning question is:

> Can lightweight LoRA fine-tuning plus constrained JSON inference make a small open model reliably extract receipt fields into a strict schema?

## Scope

### In Scope

- Use the SROIE receipts dataset.
- Convert OCR/text plus annotations into instruction-style training examples.
- Fine-tune a small open model using LoRA on Hugging Face infrastructure.
- Run the model through Hugging Face Jobs rather than local training or local inference.
- Evaluate both syntactic and semantic quality:
  - JSON parse validity.
  - JSON schema validity.
  - Field-level precision, recall, and F1.
  - Line-item extraction quality where labels make it possible.
- Compare unconstrained generation against constrained JSON/schema-guided inference.
- Produce a documented notebook/script run with commands, config, metrics, and observations.

### Out of Scope

- Production deployment.
- User-facing application UI.
- Real-time receipt ingestion.
- Medical log extraction.
- Financial log extraction beyond receipts.
- Human-in-the-loop annotation tooling.
- Exhaustive model leaderboard benchmarking.

## Target Output Schema

The project should use one canonical JSON schema for training, inference, and evaluation. The first version should target:

```json
{
  "merchant_name": "string | null",
  "merchant_address": "string | null",
  "transaction_date": "YYYY-MM-DD | null",
  "total_amount": "number | null",
  "currency": "string | null",
  "line_items": [
    {
      "description": "string",
      "quantity": "number | null",
      "unit_price": "number | null",
      "total_price": "number | null"
    }
  ]
}
```

Notes:

- `line_items` is intentionally included because it makes the extraction task more realistic and harder than key-field extraction alone.
- Only labels present in SROIE annotations should be used for v1. The project should not create manual line-item labels or derive line-item labels with OCR heuristics in the first implementation.
- If SROIE labels do not contain complete line-item ground truth, the implementation should document the limitation and report line-item extraction as unsupported or qualitative only for v1.
- Date and amount normalization should happen before metric calculation so superficial formatting differences do not dominate the results.

## Architecture

The project should be organized around reproducible scripts and one narrative notebook.

Recommended structure:

```text
.
├── docs/
│   ├── vision.md
│   ├── implementation-plan.md
│   └── adr/
├── notebooks/
│   └── receipt_extraction_experiment.ipynb
├── scripts/
│   ├── prepare_sroie.py
│   ├── train_lora.py
│   ├── run_inference.py
│   └── evaluate.py
├── src/
│   └── receipts_analysis/
│       ├── schema.py
│       ├── data.py
│       ├── prompts.py
│       ├── inference.py
│       └── metrics.py
└── configs/
    ├── train.yaml
    └── eval.yaml
```

The notebook should call or mirror the scripts, but the scripts are the source of reproducibility. The notebook is the readable experiment narrative.

## Data Flow

1. Download or load SROIE.
2. Parse receipt OCR text and ground-truth annotations.
3. Normalize the annotations into the canonical schema.
4. Split data into train, validation, and test sets.
5. Create instruction-tuning records:
   - user/input: receipt OCR text plus extraction instruction.
   - assistant/output: canonical JSON.
6. Upload prepared data or make it available to Hugging Face Jobs.
7. Launch LoRA fine-tuning job.
8. Save adapter artifacts and training metadata.
9. Publish experiment artifacts to Hugging Face repos.
10. Run inference on the held-out test set in two modes:
   - unconstrained generation.
   - constrained JSON/schema-guided generation.
11. Evaluate outputs.
12. Write a short experiment report with tables and qualitative examples.

## Model Strategy

The model should run on Hugging Face infrastructure, not locally. The selected model for the main experiment is `numind/NuExtract-2.0-8B`.

Optional fallback candidates for smoke tests or lower-cost runs:

- `numind/NuExtract-2.0-2B`
- `numind/NuExtract-1.5-smol`
- another compatible small extraction model if Jobs cost or availability blocks the 8B run

Selection criteria:

- Runs comfortably in a Hugging Face Job with LoRA.
- Supports standard Transformers/TRL training flows.
- Has a license compatible with publishing a learning artifact.
- Is small enough that iteration cost stays low.
- Is capable enough to follow JSON-format instructions before fine-tuning.

## Training Approach

Use supervised fine-tuning with LoRA.

Recommended training stack:

- Hugging Face Jobs for execution.
- Transformers for model/tokenizer loading.
- TRL `SFTTrainer` or equivalent supervised fine-tuning flow.
- PEFT for LoRA adapters.
- Datasets for loading prepared examples.
- Hugging Face Hub for publishing datasets, adapters, inference outputs, and evaluation reports.

Training should start with a deliberately small run:

- small sample subset,
- one short training job,
- validation after training,
- sanity-check inference examples.

After the pipeline is proven, run the full experiment.

## Inference Modes

The experiment should compare at least two inference modes.

### Mode A: Unconstrained Generation

Prompt the model to return only JSON and decode normally. This tests what the fine-tuned model learned by itself.

Metrics to watch:

- valid JSON rate,
- schema-valid JSON rate,
- field F1,
- chatter or markdown contamination rate.

### Mode B: Constrained JSON/Schema-Guided Inference

Use schema/template-guided prompting first, and keep token-level constrained decoding as a decoder plug-in point. The initial implementation measures whether template guidance is enough to improve JSON and schema validity.

This is important because fine-tuning and constrained decoding solve different problems:

- Fine-tuning teaches the model what to extract.
- Constrained decoding controls the shape of the output.

The project should not treat constrained decoding as cheating. It should treat it as part of the system design and measure what it contributes.

Expected comparison:

| Variant | Question Answered |
| --- | --- |
| Base model, unconstrained | How good is the starting model? |
| Base model, constrained | How much does formatting control help without training? |
| Fine-tuned model, unconstrained | Did LoRA teach extraction and format discipline? |
| Fine-tuned model, constrained | Best system result for the documented experiment |

## Evaluation

Evaluation should produce machine-readable metrics and a human-readable summary.

### Syntactic Metrics

- `json_valid_rate`: percentage of outputs accepted by `json.loads`.
- `schema_valid_rate`: percentage of parsed outputs accepted by the canonical JSON schema.
- `no_extra_text_rate`: percentage of outputs with no markdown fences, explanations, or trailing prose.

### Field Metrics

Compute exact or normalized matches for:

- merchant name,
- merchant address,
- transaction date,
- total amount,
- currency.

Report:

- precision,
- recall,
- F1,
- exact match rate where useful.

### Line-Item Metrics

Line items should be evaluated separately because they are more ambiguous.

Possible metrics:

- item-count accuracy,
- description token F1,
- amount/price exact or tolerance match,
- best-match aggregate F1 between predicted and expected items.

If SROIE does not provide enough line-item labels, the report should state that clearly and omit line-item metrics or treat line-item output as qualitative only.

### Qualitative Review

Include 5-10 examples:

- clean success,
- invalid JSON failure,
- correct JSON but wrong field,
- total/date normalization issue,
- line-item miss,
- hallucinated field or item.

## Deliverables

The project is done when it has:

1. A documented notebook/script run.
2. A prepared dataset artifact or documented preparation command.
3. A Hugging Face Job training command/config.
4. A saved LoRA adapter or documented model artifact location.
5. An inference script that can run both unconstrained and constrained modes.
6. An evaluation script that outputs metrics.
7. A short report section in the notebook explaining results and lessons learned.
8. Published Hugging Face repos for the relevant artifacts.

## Implementation Phases

### Phase 1: Project Skeleton

- Create package structure under `src/receipts_analysis`.
- Add config files for train/eval.
- Add dependency metadata.
- Add the canonical JSON schema.
- Add prompt templates.

Exit criteria:

- Tests or simple checks can import the package.
- Schema validation works on a sample object.

### Phase 2: Dataset Preparation

- Load SROIE.
- Convert each example into canonical JSON.
- Normalize dates, amounts, and currency.
- Create train/validation/test splits.
- Write prepared records to JSONL.

Exit criteria:

- Prepared dataset has deterministic splits.
- A small sample can be inspected manually.
- Schema validation passes on labels.

### Phase 3: Baseline Inference

- Run base model inference through Hugging Face infrastructure.
- Evaluate unconstrained output.
- Evaluate constrained output.

Exit criteria:

- Baseline metrics are captured before training.
- Failure examples are saved.

### Phase 4: LoRA Fine-Tuning

- Configure LoRA parameters.
- Run a smoke-test job on a subset.
- Run the full training job.
- Save adapter and training metadata.
- Publish the LoRA adapter and model card to a Hugging Face model repo.

Exit criteria:

- Training job completes.
- Adapter can be loaded for inference.
- Validation examples show plausible structured extraction.
- Adapter artifact is available in the Hugging Face repo.

### Phase 5: Final Evaluation

- Run fine-tuned model inference in both modes.
- Compute metrics.
- Compare all four variants.
- Add qualitative examples to the notebook.
- Publish inference outputs, metrics, and evaluation report artifacts to Hugging Face.

Exit criteria:

- Metrics table is complete.
- The notebook explains what fine-tuning improved and what constrained decoding improved.
- Published artifacts are linked from the notebook and docs.

### Phase 6: Documentation Polish

- Update the notebook with final commands, configs, metrics, and observations.
- Update docs if implementation decisions changed.
- Record any new ADRs for decisions made during implementation.

Exit criteria:

- Another reader can understand and reproduce the experiment from the docs.

## Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| SROIE labels do not support full line-item evaluation | Keep v1 evaluation limited to labels present in SROIE and document line items as unsupported or qualitative only |
| Hugging Face Job setup slows iteration | Start with smoke-test jobs and tiny subsets |
| Model produces valid JSON but wrong values | Keep field-level F1 separate from JSON validity |
| Constrained decoding hides formatting failures | Report unconstrained and constrained results side by side |
| Dataset preparation bugs pollute training | Validate labels against schema before training |
| Costs exceed the learning value | Prefer 1.5B-3B models and short runs before scaling |
| Published artifacts accidentally include sensitive or non-redistributable data | Use SROIE license-compatible artifacts only and review generated files before upload |

## Open Questions

- Which token-level constrained decoding library or API should be used after the first schema-guided run?
- Which Hugging Face namespace should own the published repos?
