"""Adapters for the upstream LongBench and RULER benchmark projects.

This module deliberately delegates scoring to the benchmark repositories.  It
only turns their published datasets and prompt configuration into records that
the vLLM workload runner can replay.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

LONGBENCH_TASKS = (
    "narrativeqa",
    "qasper",
    "hotpotqa",
    "gov_report",
    "qmsum",
    "multi_news",
    "repobench-p",
    "passage_retrieval_en",
)
LONGBENCH_ALL_TASKS = LONGBENCH_TASKS + (
    "multifieldqa_en",
    "multifieldqa_zh",
    "2wikimqa",
    "musique",
    "dureader",
    "vcsum",
    "trec",
    "triviaqa",
    "samsum",
    "lsht",
    "passage_count",
    "passage_retrieval_zh",
    "lcc",
)
LONGBENCH_E_TASKS = (
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "gov_report",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
)


def download_longbench_data(destination: Path, *, revision: str = "main") -> Path:
    """Download and unpack the official LongBench v1 ``data.zip`` archive."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("install huggingface_hub to prepare LongBench") from exc
    archive = hf_hub_download(
        "THUDM/LongBench", "data.zip", revision=revision, repo_type="dataset"
    )
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(destination)
    metadata = {
        "repository": "THUDM/LongBench",
        "requested_revision": revision,
        "resolved_revision": Path(archive).parent.name,
        "archive_sha256": hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
    }
    (destination / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return destination


def _longbench_config(repo: Path | None = None) -> Path:
    root = repo or Path(os.environ.get("LONGBENCH_REPO", "LongBench"))
    config = root / "config" / "dataset2prompt.json"
    if not config.is_file():
        config = root / "LongBench" / "config" / "dataset2prompt.json"
    if not config.is_file():
        raise FileNotFoundError(
            "LongBench config/dataset2prompt.json not found; run prepare_datasets.sh"
        )
    return config


def task_config(
    task: str, *, repo: Path | None = None, extended: bool = False
) -> dict[str, Any]:
    """Return the upstream prompt and generation limit for ``task``."""
    if task not in LONGBENCH_ALL_TASKS:
        raise ValueError(f"unknown LongBench task: {task}")
    root = _longbench_config(repo).parent
    prompts = json.loads((_longbench_config(repo)).read_text(encoding="utf-8"))
    maxlens = json.loads((root / "dataset2maxlen.json").read_text(encoding="utf-8"))
    if task not in prompts or task not in maxlens:
        raise ValueError(f"task {task!r} is absent from the installed LongBench config")
    return {
        "task": task,
        "dataset": f"{task}_e" if extended else task,
        "prompt": prompts[task],
        "max_gen": maxlens[task],
        "extended": extended,
    }


def load_longbench(
    task: str,
    *,
    extended: bool = False,
    split: str = "test",
    revision: str | None = None,
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load JSONL records from the official LongBench ``data.zip`` layout.

    ``data_dir`` should be the directory produced by :func:`download_longbench_data`.
    No Hugging Face dataset-loading scripts are required.
    """
    if data_dir is not None:
        if task not in LONGBENCH_ALL_TASKS:
            raise ValueError(f"unknown LongBench task: {task}")
        stem = f"{task}_e" if extended else task
        candidates = [
            data_dir / f"{stem}.jsonl",
            data_dir / "data" / f"{stem}.jsonl",
            data_dir / f"{stem}.json",
            data_dir / "data" / f"{stem}.json",
        ]
        path = next((item for item in candidates if item.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"prepared LongBench file not found for {stem}")
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, list) else list(payload.values())
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
    raise ValueError("data_dir is required; run prepare_datasets.sh first")


def render_prompt(
    task: str, row: dict[str, Any], *, repo: Path | None = None, extended: bool = False
) -> str:
    """Apply the upstream ``dataset2prompt.json`` format to one example."""
    template = task_config(task, repo=repo, extended=extended)["prompt"]
    values = {key: str(value) for key, value in row.items()}
    try:
        return template.format(**values)
    except (KeyError, IndexError) as exc:
        raise ValueError(
            f"row does not contain fields required by {task}: {exc}"
        ) from exc


def official_score(
    task: str,
    predictions: Iterable[str],
    answers: Iterable[list[str]],
    all_classes: list[str] | None = None,
    *,
    lengths: Iterable[int] | None = None,
    repo: Path | None = None,
    extended: bool = False,
) -> Any:
    """Score with upstream ``eval.py`` functions (no local metric copy)."""
    root = repo or Path(os.environ.get("LONGBENCH_REPO", "LongBench"))
    package = root / "LongBench" if (root / "LongBench").is_dir() else root
    sys.path.insert(0, str(package))
    try:
        from eval import scorer, scorer_e  # type: ignore

        if extended:
            if lengths is None:
                raise ValueError("LongBench-E scoring requires sample lengths")
            return scorer_e(
                task, list(predictions), list(answers), list(lengths), all_classes
            )
        return scorer(task, list(predictions), list(answers), all_classes)
    finally:
        sys.path.remove(str(package))
