#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess

from receipts_analysis.hub import recommended_repos


def main() -> int:
    parser = argparse.ArgumentParser(description="Print or create recommended Hugging Face repos.")
    parser.add_argument("--namespace", help="Hugging Face namespace. Defaults to HF_NAMESPACE.")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    repos = recommended_repos(args.namespace)
    commands = [
        ["hf", "repos", "create", repos.data, "--type", "dataset", "--exist-ok"],
        ["hf", "repos", "create", repos.model, "--type", "model", "--exist-ok"],
        ["hf", "repos", "create", repos.eval, "--type", "dataset", "--exist-ok"],
    ]
    if args.private:
        for command in commands:
            command.append("--private")
    else:
        for command in commands:
            command.append("--public")
    if not args.submit:
        for command in commands:
            print(" ".join(command))
        return 0
    status = 0
    for command in commands:
        status = subprocess.call(command) or status
    return status


if __name__ == "__main__":
    raise SystemExit(main())

