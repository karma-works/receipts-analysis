Goal: A fine-tuning experiment on a small open model (LoRA via HuggingFace) with a documented eval -- understand the feedback loop even if not at frontier scale 

__Structured Data Extraction (JSON/Schema Enforcement)__

Objective: Take a model that typically hallucinates or adds "chatter" and force it to output strictly valid JSON for unstructured medical or financial logs.

    Dataset: Use a dataset like SROIE (receipts) . The input is raw text; the output is a specific JSON schema.

    Evaluation (The Feedback Loop):

        Validation Rate: What percentage of outputs are valid json.loads()?

        F1-Score: Compare extracted fields (Name, Date, Amount) against ground truth.

    Documentation Focus: Highlight how you used Response Formatting or Constrained Sampling during inference to supplement the fine-tuning.
