#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess

from receipts_analysis.hub import recommended_repos


def upload(repo_id: str, path: str, repo_type: str, submit: bool) -> int:
    command = ["hf", "upload", repo_id, path, "--type", repo_type]
    if not submit:
        print(" ".join(command))
        return 0
    return subprocess.call(command)


def main() -> int:
    parser = argparse.ArgumentParser(description="Print or run recommended Hugging Face artifact uploads.")
    parser.add_argument("--namespace", help="Hugging Face namespace. Defaults to HF_NAMESPACE.")
    parser.add_argument("--kind", choices=["data", "eval"], required=True)
    parser.add_argument("--path", required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    repos = recommended_repos(args.namespace)
    if args.kind == "data":
        return upload(repos.data, args.path, "dataset", args.submit)
    return upload(repos.eval, args.path, "dataset", args.submit)


if __name__ == "__main__":
    raise SystemExit(main())

