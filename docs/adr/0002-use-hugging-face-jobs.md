# ADR 0002: Run Training and Model Execution on Hugging Face Jobs

## Status

Accepted

## Context

The project should avoid local model execution. The user wants model work to run on Hugging Face infrastructure, specifically Hugging Face Jobs.

## Decision

Training and model inference for the experiment will run on Hugging Face Jobs. Local code may prepare data, define configs, launch jobs, and evaluate downloaded or generated outputs, but the model itself should not be trained or served locally.

## Consequences

- Scripts should be designed so they can run inside a Hugging Face Job container.
- The project should keep job commands, hardware assumptions, package versions, and artifact locations documented.
- Small smoke-test jobs are important before full runs.
- The implementation should avoid assumptions that require local GPU availability.
- Reproducibility depends on explicit configs and saved artifacts rather than local machine state.
