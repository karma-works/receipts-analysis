from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class HubRepos:
    namespace: str
    data: str
    model: str
    eval: str


def resolve_namespace(namespace: str | None = None) -> str:
    value = namespace or os.environ.get("HF_NAMESPACE")
    if not value:
        raise ValueError("Set --namespace or HF_NAMESPACE.")
    return value


def recommended_repos(namespace: str | None = None) -> HubRepos:
    ns = resolve_namespace(namespace)
    return HubRepos(
        namespace=ns,
        data=f"{ns}/receipts-analysis-sroie-data",
        model=f"{ns}/receipts-analysis-nuextract-lora",
        eval=f"{ns}/receipts-analysis-eval",
    )

