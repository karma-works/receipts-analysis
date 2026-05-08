# ADR 0006: Use Only SROIE Annotations for V1 Labels

## Status

Accepted

## Context

The project includes line items in the target schema, but line-item ground truth may not be complete in SROIE. Possible alternatives included deriving labels with OCR heuristics or creating a small manual line-item subset.

## Decision

For v1, the project will use only labels that are present in SROIE annotations. It will not create manual labels and will not derive line-item labels with OCR heuristics.

## Consequences

- Dataset preparation stays simple and reproducible.
- Evaluation remains honest because all measured fields come from source annotations.
- If SROIE does not provide line-item labels, line-item metrics will be omitted for v1 or treated as qualitative only.
- A future ADR can add manual line-item labeling or heuristic weak supervision if line-item extraction becomes a primary learning goal.
