# ADR 0005: Compare Constrained and Unconstrained Inference

## Status

Accepted

## Context

The project vision calls for strict JSON output. Fine-tuning can teach a model to prefer JSON, but it does not guarantee syntactically valid JSON or schema-valid output. Constrained decoding or response-format enforcement can improve output structure, but it may obscure whether fine-tuning itself improved format discipline.

## Decision

The experiment will compare unconstrained generation against constrained JSON/schema-guided inference.

The evaluation matrix should include:

| Model | Inference Mode |
| --- | --- |
| Base model | Unconstrained |
| Base model | Constrained |
| Fine-tuned model | Unconstrained |
| Fine-tuned model | Constrained |

This makes constrained decoding part of the measured system design rather than an implicit post-processing trick.

## Consequences

- The project can distinguish extraction learning from formatting control.
- JSON validity and field F1 must be reported separately.
- A constrained output can still be semantically wrong, so schema validity is not enough.
- The final recommendation should likely use constrained inference, but the learning artifact should preserve the unconstrained comparison.
