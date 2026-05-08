# ADR 0008: Use NuExtract 2.0 8B as the Main Model

## Status

Accepted

## Context

The project needs an open structured-extraction model that fits receipt OCR/text-to-JSON extraction and can run on Hugging Face infrastructure. Research identified NuExtract 2.0 as a strong fit because it is specialized for structured information extraction and accepts a JSON template.

## Decision

The main experiment will use `numind/NuExtract-2.0-8B`.

Smaller NuExtract variants may be used for smoke tests or lower-cost exploratory runs, but the documented main run should target the 8B model.

## Consequences

- The project aligns with a model family built specifically for extraction rather than general chat.
- Prompts and schemas should use NuExtract-style JSON templates where appropriate.
- Hugging Face Jobs configuration must support the memory and runtime needs of an 8B model plus LoRA training.
- If cost or availability blocks the 8B run, the fallback should be documented explicitly in the experiment report.
