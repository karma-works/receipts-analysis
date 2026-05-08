# Receipts Analysis

Learning artifact for fine-tuning and evaluating an open structured-extraction model on receipt data.

The experiment uses SROIE receipts, runs model work on Hugging Face Jobs, fine-tunes `numind/NuExtract-2.0-8B` with LoRA, and evaluates whether the model can extract receipt fields as strict JSON.

## Goal

Reproduce a documented feedback loop:

1. Prepare SROIE receipt annotations as JSON extraction examples.
2. Run baseline extraction.
3. Fine-tune with LoRA on Hugging Face Jobs.
4. Run inference in unconstrained and constrained JSON modes.
5. Evaluate JSON validity, schema validity, and field-level F1.
6. Publish artifacts to Hugging Face Hub.

## Manual Setup

### 1. Create Accounts and Tokens

Create or verify access to:

- a Hugging Face account,
- Hugging Face Jobs,
- a Hugging Face access token with permission to read models and write repos.

Set the token locally:

```bash
export HF_TOKEN=hf_...
```

Log in with the Hugging Face CLI:

```bash
huggingface-cli login
```

### 2. Decide Hugging Face Repo Names

Create or reserve repos for the experiment artifacts.

Recommended layout:

```text
<hf-namespace>/receipts-analysis-sroie-data
<hf-namespace>/receipts-analysis-nuextract-lora
<hf-namespace>/receipts-analysis-eval
```

Use a dataset repo for prepared SROIE-derived records if redistribution is license-compatible. Use a model repo for the LoRA adapter. Use a dataset repo or regular repo for inference outputs, metrics, and reports.

Record the chosen names in the training/evaluation configs once those files exist.

### 3. Review Dataset License

Before publishing any prepared SROIE-derived artifact, verify that the dataset license allows redistribution of the transformed records.

If redistribution is not allowed, publish:

- preparation scripts,
- configs,
- checksums,
- metric outputs,
- model adapter,
- report,

but keep raw/prepared dataset records private or require users to download SROIE themselves.

### 4. Install Local Tooling

Use Python 3.10 or newer.

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the project dependencies once dependency metadata is added. Until then, the expected dependency families are:

```bash
python -m pip install \
  datasets \
  evaluate \
  huggingface_hub \
  jsonschema \
  numpy \
  pandas \
  peft \
  pydantic \
  pyyaml \
  scikit-learn \
  torch \
  transformers \
  trl
```

Jobs may need additional packages depending on the constrained decoding implementation selected later.

### 5. Confirm Base Model Access

The planned model is:

```text
numind/NuExtract-2.0-8B
```

Confirm that the model can be accessed from the Hugging Face account that will launch Jobs.

Also use a smaller smoke-test model or small dataset subset before launching a full 8B run if cost or queue time is a concern.

### 6. Prepare SROIE Data

Once implementation scripts exist, prepare the dataset with:

```bash
python scripts/prepare_sroie.py \
  --output-dir data/processed/sroie \
  --schema receipt_v1
```

Expected outputs:

```text
data/processed/sroie/train.jsonl
data/processed/sroie/validation.jsonl
data/processed/sroie/test.jsonl
data/processed/sroie/schema.json
data/processed/sroie/manifest.json
```

The v1 dataset should use only labels present in SROIE annotations. Do not create manual line-item labels or OCR-derived heuristic labels for v1.

### 7. Publish Prepared Dataset Artifact

If license-compatible, upload prepared records:

```bash
huggingface-cli upload \
  <hf-namespace>/receipts-analysis-sroie-data \
  data/processed/sroie \
  --repo-type dataset
```

If not license-compatible, publish only the preparation scripts and metadata needed to reproduce the records locally.

### 8. Run Baseline Inference

Run baseline inference before training so there is a comparison point.

Expected command shape:

```bash
python scripts/run_inference.py \
  --model-id numind/NuExtract-2.0-8B \
  --dataset data/processed/sroie/test.jsonl \
  --mode unconstrained \
  --output runs/baseline/unconstrained_predictions.jsonl
```

Then run constrained/schema-guided inference:

```bash
python scripts/run_inference.py \
  --model-id numind/NuExtract-2.0-8B \
  --dataset data/processed/sroie/test.jsonl \
  --mode constrained \
  --output runs/baseline/constrained_predictions.jsonl
```

Model execution should happen on Hugging Face infrastructure, not local GPU. The local script may submit a Hugging Face Job and collect outputs.

### 9. Launch LoRA Fine-Tuning on Hugging Face Jobs

Start with a smoke test:

```bash
hf jobs run <job-image-or-command> \
  --secrets HF_TOKEN \
  --env TRAIN_CONFIG=configs/train.yaml \
  --env MAX_TRAIN_EXAMPLES=25
```

Then run the full training job:

```bash
hf jobs run <job-image-or-command> \
  --secrets HF_TOKEN \
  --env TRAIN_CONFIG=configs/train.yaml
```

The training job should:

- load `numind/NuExtract-2.0-8B`,
- load prepared SROIE records,
- train LoRA adapters,
- save training logs and config,
- publish the adapter to `<hf-namespace>/receipts-analysis-nuextract-lora`.

Exact `hf jobs` syntax and image selection should be finalized during implementation based on the selected Jobs runtime.

### 10. Run Fine-Tuned Inference

After the adapter is published, run both inference modes:

```bash
python scripts/run_inference.py \
  --model-id numind/NuExtract-2.0-8B \
  --adapter-id <hf-namespace>/receipts-analysis-nuextract-lora \
  --dataset data/processed/sroie/test.jsonl \
  --mode unconstrained \
  --output runs/finetuned/unconstrained_predictions.jsonl
```

```bash
python scripts/run_inference.py \
  --model-id numind/NuExtract-2.0-8B \
  --adapter-id <hf-namespace>/receipts-analysis-nuextract-lora \
  --dataset data/processed/sroie/test.jsonl \
  --mode constrained \
  --output runs/finetuned/constrained_predictions.jsonl
```

### 11. Evaluate Outputs

Run evaluation for all variants:

```bash
python scripts/evaluate.py \
  --gold data/processed/sroie/test.jsonl \
  --predictions runs/baseline/unconstrained_predictions.jsonl \
  --output runs/baseline/unconstrained_metrics.json
```

Repeat for:

- baseline constrained,
- fine-tuned unconstrained,
- fine-tuned constrained.

Metrics should include:

- JSON parse validity,
- JSON schema validity,
- no-extra-text rate,
- normalized field precision/recall/F1,
- line-item metrics only if SROIE annotations provide line-item labels.

### 12. Publish Evaluation Artifacts

Publish:

```text
runs/*/*_predictions.jsonl
runs/*/*_metrics.json
notebooks/receipt_extraction_experiment.ipynb
docs/
```

Example:

```bash
huggingface-cli upload \
  <hf-namespace>/receipts-analysis-eval \
  runs \
  --repo-type dataset
```

Also link the dataset, adapter, and evaluation repos from the notebook/report.

## Expected Final Artifacts

At the end of a successful run, the project should have:

- prepared SROIE records or reproducible preparation scripts,
- a Hugging Face Job config/command,
- a published LoRA adapter,
- baseline and fine-tuned predictions,
- constrained and unconstrained inference results,
- metrics JSON files,
- a narrative notebook,
- ADRs explaining the major decisions.

## Current Design Decisions

See:

- [Implementation plan](docs/implementation-plan.md)
- [Architecture decision records](docs/adr/)

Key decisions:

- This is a learning artifact, not a production parser.
- Model execution runs on Hugging Face Jobs.
- The selected model is `numind/NuExtract-2.0-8B`.
- The dataset is SROIE receipts.
- V1 uses only labels present in SROIE annotations.
- Artifacts are published to Hugging Face repos.
- Evaluation compares constrained and unconstrained inference.
