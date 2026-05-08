# ADR 0003: Use SROIE Receipts as the Dataset

## Status

Accepted

## Context

The project needs an unstructured-to-structured extraction dataset with receipt text and labeled fields. The vision document already suggests SROIE.

## Decision

The first experiment will use SROIE receipts. Dataset preparation will normalize SROIE examples into the project canonical receipt schema.

## Consequences

- The project can stay focused on one dataset instead of building a generic extraction benchmark.
- The schema and metrics should reflect receipt extraction first.
- Any future medical or financial-log extraction should be treated as a later extension.
- If SROIE does not contain complete line-item labels, line-item evaluation must be documented separately from the key-field evaluation.
