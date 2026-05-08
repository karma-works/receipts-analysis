#!/usr/bin/env python
from __future__ import annotations

import argparse

from receipts_analysis.jobs import inference_command, print_or_submit


def main() -> int:
    parser = argparse.ArgumentParser(description="Print or submit a Hugging Face inference Job.")
    parser.add_argument("--namespace", help="Hugging Face namespace. Defaults to HF_NAMESPACE.")
    parser.add_argument("--model-id", default="numind/NuExtract-2.0-8B")
    parser.add_argument("--adapter-id", help="Optional LoRA adapter repo.")
    parser.add_argument("--dataset-repo-id", help="Prepared dataset repo. Defaults to recommended repo.")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--output-repo-id", help="Evaluation artifact repo. Defaults to recommended repo.")
    parser.add_argument("--variant-name", required=True)
    parser.add_argument("--mode", choices=["unconstrained", "constrained"], required=True)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--flavor", default="a10g-large")
    parser.add_argument("--timeout", default="3h")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--submit", action="store_true", help="Run the hf jobs command instead of printing it.")
    args = parser.parse_args()
    return print_or_submit(inference_command(args), args.submit)


if __name__ == "__main__":
    raise SystemExit(main())

