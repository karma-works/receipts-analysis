from __future__ import annotations

import argparse
import shlex
import sys
import subprocess
from pathlib import Path

from receipts_analysis.hub import recommended_repos


def hf_job_command(
    script_path: str,
    *,
    namespace: str,
    flavor: str,
    timeout: str,
    env: dict[str, str],
    detach: bool,
) -> list[str]:
    hf_executable = Path(sys.executable).with_name("hf")
    hf_command = str(hf_executable) if hf_executable.exists() else "hf"
    command = [
        hf_command,
        "jobs",
        "uv",
        "run",
        script_path,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--secrets",
        "HF_TOKEN",
        "--namespace",
        namespace,
    ]
    for key, value in env.items():
        command.extend(["--env", f"{key}={value}"])
    if detach:
        command.append("--detach")
    return command


def print_or_submit(command: list[str], submit: bool) -> int:
    if not submit:
        print(" ".join(shlex.quote(part) for part in command))
        return 0
    return subprocess.call(command)


def train_command(args: argparse.Namespace) -> list[str]:
    repos = recommended_repos(args.namespace)
    env = {
        "BASE_MODEL_ID": args.base_model_id,
        "DATASET_REPO_ID": args.dataset_repo_id or repos.data,
        "OUTPUT_MODEL_ID": args.output_model_id or repos.model,
        "MAX_TRAIN_EXAMPLES": str(args.max_train_examples or ""),
        "MAX_EVAL_EXAMPLES": str(args.max_eval_examples or ""),
    }
    return hf_job_command(
        str(Path("scripts") / "job_train_lora.py"),
        namespace=repos.namespace,
        flavor=args.flavor,
        timeout=args.timeout,
        env=env,
        detach=args.detach,
    )


def inference_command(args: argparse.Namespace) -> list[str]:
    repos = recommended_repos(args.namespace)
    env = {
        "BASE_MODEL_ID": args.model_id,
        "ADAPTER_ID": args.adapter_id or "",
        "DATASET_REPO_ID": args.dataset_repo_id or repos.data,
        "DATASET_SPLIT": args.dataset_split,
        "OUTPUT_REPO_ID": args.output_repo_id or repos.eval,
        "VARIANT_NAME": args.variant_name,
        "INFERENCE_MODE": args.mode,
        "MAX_EXAMPLES": str(args.max_examples or ""),
    }
    return hf_job_command(
        str(Path("scripts") / "job_run_inference.py"),
        namespace=repos.namespace,
        flavor=args.flavor,
        timeout=args.timeout,
        env=env,
        detach=args.detach,
    )
