# ADR 0004: Include Line Items in the Target Schema

## Status

Accepted

## Context

Extracting only top-level receipt fields such as merchant, date, and total is useful but limited. Line items make the task more realistic because they require extracting repeated nested structures from noisy OCR text.

## Decision

The v1 schema will include line items in addition to top-level receipt fields.

The schema will support:

- merchant name,
- merchant address,
- transaction date,
- total amount,
- currency,
- repeated line items with description, quantity, unit price, and total price.

## Consequences

- Training examples become more complex.
- Evaluation must separate top-level field quality from line-item quality.
- If SROIE labels are incomplete for line items, the project should either create a small curated line-item subset or report line-item results qualitatively.
- The experiment will better expose the limits of LoRA fine-tuning on small models.
