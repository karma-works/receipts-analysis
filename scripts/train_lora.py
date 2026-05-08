#!/usr/bin/env python
from __future__ import annotations

import argparse

from receipts_analysis.jobs import print_or_submit, train_command


def main() -> int:
    parser = argparse.ArgumentParser(description="Print or submit the Hugging Face LoRA training Job.")
    parser.add_argument("--namespace", help="Hugging Face namespace. Defaults to HF_NAMESPACE.")
    parser.add_argument("--base-model-id", default="numind/NuExtract-2.0-8B")
    parser.add_argument("--dataset-repo-id", help="Prepared dataset repo. Defaults to recommended repo.")
    parser.add_argument("--output-model-id", help="LoRA adapter repo. Defaults to recommended repo.")
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-eval-examples", type=int)
    parser.add_argument("--flavor", default="a10g-large")
    parser.add_argument("--timeout", default="6h")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--submit", action="store_true", help="Run the hf jobs command instead of printing it.")
    args = parser.parse_args()
    return print_or_submit(train_command(args), args.submit)


if __name__ == "__main__":
    raise SystemExit(main())

