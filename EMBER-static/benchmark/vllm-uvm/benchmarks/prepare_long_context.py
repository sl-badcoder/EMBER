# SPDX-License-Identifier: Apache-2.0
"""Fetch pinned official benchmark sources and prepare portable datasets."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from long_context_sources import download_longbench_data

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "LongBench": ("THUDM/LongBench", "2e00731f8d0bff23dc4325161044d0ed8af94c1e"),
    "RULER": ("NVIDIA/RULER", "db43f92ff634bbce1c33d1fb15858aec4bba509a"),
    "needle-in-a-haystack": (
        "gkamradt/needle-in-a-haystack",
        "021385d68d3202e37893e9d3cd29011c569abe30",
    ),
}


def fetch_sources(destination):
    for name, (repository, revision) in SOURCES.items():
        path = destination / name
        if not path.exists():
            path.mkdir(parents=True)
            subprocess.run(["git", "init", str(path)], check=True, capture_output=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(path),
                    "remote",
                    "add",
                    "origin",
                    f"https://github.com/{repository}.git",
                ],
                check=True,
            )
        if (
            subprocess.run(
                ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
                capture_output=True,
            ).returncode
            != 0
        ):
            subprocess.run(
                ["git", "-C", str(path), "fetch", "--depth", "1", "origin", revision],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD"],
                check=True,
            )
        actual = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
        if dirty:
            raise ValueError(
                f"tracked source modifications in {path}; refusing unpinned code"
            )
        if actual != revision:
            raise ValueError(
                f"{path} is at {actual}, expected {revision}; "
                "refusing to change existing checkout"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vendor", type=Path, default=ROOT / "benchmarks/vendor")
    p.add_argument("--data-dir", type=Path, default=ROOT / "benchmarks/data/longbench")
    p.add_argument("--sources-only", action="store_true")
    p.add_argument("--ruler", action="store_true")
    p.add_argument(
        "--ruler-essays",
        type=Path,
        help=("optional RULER PaulGrahamEssays.json; default uses pinned NIAH essays"),
    )
    p.add_argument(
        "--model", default=os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")
    )
    p.add_argument("--model-revision", default=os.environ.get("MODEL_REVISION", "main"))
    p.add_argument(
        "--context-lengths",
        default=os.environ.get("CONTEXT_LENGTHS", "4096,8192,16384,32768"),
    )
    p.add_argument(
        "--num-prompts", type=int, default=int(os.environ.get("NUM_PROMPTS", "32"))
    )
    p.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "42")))
    p.add_argument("--ruler-output", type=Path, default=ROOT / "benchmarks/data/ruler")
    p.add_argument(
        "--ruler-tasks",
        default="niah_single_1,niah_multikey_1,niah_multivalue,niah_multiquery",
    )
    a = p.parse_args()
    for key in ("vendor", "data_dir", "ruler_output"):
        setattr(a, key, getattr(a, key).resolve())
    fetch_sources(a.vendor)
    if not a.sources_only:
        download_longbench_data(a.data_dir)
    if a.ruler:
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(a.model, revision=a.model_revision)
        resolved_revision = getattr(config, "_commit_hash", None) or a.model_revision
        tokenizer_path = (
            str(Path(a.model).resolve())
            if Path(a.model).is_dir()
            else snapshot_download(
                a.model,
                revision=resolved_revision,
                allow_patterns=[
                    "config.json",
                    "tokenizer*",
                    "vocab.*",
                    "merges.txt",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    "*.model",
                    "chat_template*",
                ],
            )
        )
        if a.ruler_essays:
            essay_data = json.loads(a.ruler_essays.read_text())
            if not essay_data.get("text"):
                raise ValueError("RULER essay JSON must contain nonempty text")
        else:
            corpus = a.vendor / "needle-in-a-haystack/needlehaystack/PaulGrahamEssays"
            essay_data = {
                "text": "".join(p.read_text() for p in sorted(corpus.glob("*.txt")))
            }
        essay_bytes = json.dumps(essay_data).encode()
        essay_hash = hashlib.sha256(essay_bytes).hexdigest()
        essay_path = (
            a.vendor / "RULER/scripts/data/synthetic/json/PaulGrahamEssays.json"
        )
        essay_path.write_bytes(essay_bytes)
        import nltk

        nltk_dir = Path(os.environ.get("NLTK_DATA", ROOT / "benchmarks/data/nltk"))
        nltk_dir.mkdir(parents=True, exist_ok=True)
        nltk.data.path.insert(0, str(nltk_dir))
        for resource in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{resource}")
            except LookupError:
                if not nltk.download(resource, download_dir=str(nltk_dir), quiet=True):
                    raise RuntimeError(f"could not download NLTK {resource}") from None
        os.environ["NLTK_DATA"] = str(nltk_dir)
        env = {
            **os.environ,
            "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
        }
        for context in map(int, a.context_lengths.split(",")):
            for task in a.ruler_tasks.split(","):
                command = [
                    sys.executable,
                    str(a.vendor / "RULER/scripts/data/prepare.py"),
                    "--save_dir",
                    str(a.ruler_output / str(context)),
                    "--benchmark",
                    "synthetic",
                    "--task",
                    task,
                    "--tokenizer_path",
                    tokenizer_path,
                    "--tokenizer_type",
                    "hf",
                    "--max_seq_length",
                    str(context),
                    "--num_samples",
                    str(a.num_prompts),
                    "--random_seed",
                    str(a.seed),
                    "--model_template_type",
                    "base",
                ]
                output = a.ruler_output / str(context) / task / "validation.jsonl"
                sidecar = output.with_suffix(".config.json")
                settings = {
                    "model": a.model,
                    "model_revision": resolved_revision,
                    "seed": a.seed,
                    "context": context,
                    "task": task,
                    "num_prompts": a.num_prompts,
                    "source_commit": SOURCES["RULER"][1],
                    "essay_sha256": essay_hash,
                }
                if output.exists() and (
                    not sidecar.exists() or json.loads(sidecar.read_text()) != settings
                ):
                    raise ValueError(
                        f"existing RULER data settings differ: {output}; "
                        "use a new output directory"
                    )
                subprocess.run(command, check=True, env=env, cwd=a.vendor / "RULER")
                if (
                    not output.exists()
                    or len(output.read_text().splitlines()) != a.num_prompts
                ):
                    raise RuntimeError(
                        f"RULER generator did not produce {a.num_prompts} rows: "
                        f"{output}"
                    )
                sidecar.write_text(json.dumps(settings, indent=2))
        (a.ruler_output / "preparation.json").write_text(
            json.dumps(vars(a), default=str, indent=2)
        )
    print(
        json.dumps(
            {
                "sources": SOURCES,
                "longbench": str(a.data_dir),
                "ruler": str(a.ruler_output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
