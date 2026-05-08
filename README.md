<p align="center">
  <img src="docs/assets/logo.svg" alt="Receipts Analysis" width="720">
</p>

# Receipts Analysis

Learning artifact for fine-tuning and evaluating an open structured-extraction model on receipt data.

The experiment uses SROIE receipts, runs model work on Hugging Face Jobs, fine-tunes `numind/NuExtract-2.0-8B` with LoRA, and evaluates whether the model can extract receipt fields as strict JSON.

Released under the [MIT License](LICENSE).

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
hf auth login
```

If the `hf` command is missing, install the Hugging Face CLI first:

```bash
curl -LsSf https://hf.co/cli/install.sh | bash -s
```

Required token permissions:

- read access to `numind/NuExtract-2.0-8B`,
- write access to create and update dataset/model repos,
- permission to launch Hugging Face Jobs,
- access to any private repos used for prepared data, adapters, or eval artifacts.

### 2. Decide Hugging Face Repo Names

Create or reserve repos for the experiment artifacts.

Recommended layout:

```text
<hf-namespace>/receipts-analysis-sroie-data
<hf-namespace>/receipts-analysis-nuextract-lora
<hf-namespace>/receipts-analysis-eval
```

Create them with:

```bash
export HF_NAMESPACE=<hf-namespace>
python3 scripts/create_hf_repos.py --submit
```

Use a dataset repo for prepared SROIE-derived records if redistribution is license-compatible. Use a model repo for the LoRA adapter. Use a dataset repo or regular repo for inference outputs, metrics, and reports.

The default configs and scripts use those repo names. Set `HF_NAMESPACE` or pass `--namespace` to target your account or organization.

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
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

Install the project dependencies:

```bash
python3 -m pip install -e ".[dev,notebook]"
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
python3 scripts/prepare_sroie.py \
  --hub-dataset arvindrajan92/sroie_document_understanding \
  --output-dir data/processed/sroie
```

For a manually downloaded SROIE directory, use `--input-dir data/raw/sroie` instead. The expected local layout is `train/box`, `train/entities`, and equivalent split folders when available.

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
python3 scripts/publish_artifacts.py \
  --kind data \
  --path data/processed/sroie \
  --submit
```

If not license-compatible, publish only the preparation scripts and metadata needed to reproduce the records locally.

### 8. Run Baseline Inference

Run baseline inference before training so there is a comparison point.

Expected command shape:

```bash
python3 scripts/run_inference.py \
  --namespace <hf-namespace> \
  --model-id numind/NuExtract-2.0-8B \
  --variant-name baseline_unconstrained \
  --mode unconstrained \
  --detach \
  --submit
```

Then run constrained/schema-guided inference:

```bash
python3 scripts/run_inference.py \
  --namespace <hf-namespace> \
  --model-id numind/NuExtract-2.0-8B \
  --variant-name baseline_constrained \
  --mode constrained \
  --detach \
  --submit
```

Model execution should happen on Hugging Face infrastructure, not local GPU. The local script may submit a Hugging Face Job and collect outputs.

In this implementation, `--mode constrained` means schema/template-guided prompting with the canonical JSON template. Token-level JSON grammar decoding is left as a future decoder plug-in; evaluation still measures whether outputs are actually parseable and schema-valid.

### 9. Launch LoRA Fine-Tuning on Hugging Face Jobs

Start with a smoke test:

```bash
python3 scripts/train_lora.py \
  --namespace <hf-namespace> \
  --max-train-examples 25 \
  --max-eval-examples 10 \
  --detach \
  --submit
```

Then run the full training job:

```bash
python3 scripts/train_lora.py \
  --namespace <hf-namespace> \
  --detach \
  --submit
```

The training job should:

- load `numind/NuExtract-2.0-8B`,
- load prepared SROIE records,
- train LoRA adapters,
- save training logs and config,
- publish the adapter to `<hf-namespace>/receipts-analysis-nuextract-lora`.

Omit `--submit` to print the underlying `hf jobs uv run ...` command without launching it.

### 10. Run Fine-Tuned Inference

After the adapter is published, run both inference modes:

```bash
python3 scripts/run_inference.py \
  --namespace <hf-namespace> \
  --model-id numind/NuExtract-2.0-8B \
  --adapter-id <hf-namespace>/receipts-analysis-nuextract-lora \
  --variant-name finetuned_unconstrained \
  --mode unconstrained \
  --detach \
  --submit
```

```bash
python3 scripts/run_inference.py \
  --namespace <hf-namespace> \
  --model-id numind/NuExtract-2.0-8B \
  --adapter-id <hf-namespace>/receipts-analysis-nuextract-lora \
  --variant-name finetuned_constrained \
  --mode constrained \
  --detach \
  --submit
```

### 11. Evaluate Outputs

Run evaluation for all variants:

If predictions were produced by Hugging Face Jobs, download or sync them from the eval repo first:

```bash
hf download \
  <hf-namespace>/receipts-analysis-eval \
  --type dataset \
  --local-dir runs
```

```bash
python3 scripts/evaluate.py \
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
python3 scripts/publish_artifacts.py \
  --kind eval \
  --path runs \
  --submit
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
- [Run log](docs/run-log.md)
- [Architecture decision records](docs/adr/)

Key decisions:

- This is a learning artifact, not a production parser.
- Model execution runs on Hugging Face Jobs.
- The selected model is `numind/NuExtract-2.0-8B`.
- The dataset is SROIE receipts.
- V1 uses only labels present in SROIE annotations.
- Artifacts are published to Hugging Face repos.
- Evaluation compares constrained and unconstrained inference.

## Current Hugging Face Artifacts

Using namespace `karma-works`:

- Data: https://huggingface.co/datasets/karma-works/receipts-analysis-sroie-data
- LoRA adapter target: https://huggingface.co/karma-works/receipts-analysis-nuextract-lora
- Eval artifacts target: https://huggingface.co/datasets/karma-works/receipts-analysis-eval

Hugging Face Jobs currently require prepaid credits on the account before inference or training jobs can run.
