# ADR 0007: Publish Experiment Artifacts to Hugging Face

## Status

Accepted

## Context

The project is a learning artifact that should be reproducible and inspectable by others. Hugging Face Jobs will run the model work, so Hugging Face Hub is the natural place to publish related artifacts.

## Decision

The project will publish relevant artifacts to Hugging Face repos.

Expected artifacts include:

- prepared SROIE-derived dataset records, if license-compatible,
- LoRA adapter weights,
- training configuration,
- model card,
- inference outputs,
- evaluation metrics,
- experiment report or links to the notebook.

## Consequences

- The implementation needs explicit upload/publish steps.
- Repo names, visibility, and namespace must be decided before publishing.
- The notebook and docs should link to the published Hugging Face artifacts.
- Generated artifacts must be reviewed before upload to avoid publishing sensitive, accidental, or non-redistributable data.
