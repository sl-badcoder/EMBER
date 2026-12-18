#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
[[ -x .venv/bin/python ]] || uv venv --python 3.12
uv pip install --python .venv/bin/python -r benchmarks/requirements-long-context.txt
# vLLM/CUDA is installed separately following the repository development guide.
