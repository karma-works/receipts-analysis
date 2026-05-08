# ADR 0001: Treat the Project as a Learning Artifact

## Status

Accepted

## Context

The project vision is to understand the feedback loop for fine-tuning a small open model on structured extraction. The intended value is educational: learn how dataset preparation, LoRA fine-tuning, constrained inference, and evaluation interact.

## Decision

This project will optimize for a documented, reproducible experiment rather than a production receipt extraction system.

The main deliverable will be a documented notebook/script run that shows:

- how SROIE examples were prepared,
- how the model was fine-tuned,
- how inference was run,
- how JSON validity and extraction quality were evaluated,
- what conclusions were learned from the results.

## Consequences

- The implementation can stay small and script-oriented.
- The project does not need a web app, API server, deployment pipeline, or production monitoring.
- Documentation quality matters as much as model quality.
- Tradeoffs should favor clarity and reproducibility over maximum benchmark performance.
