#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-$root/.venv/bin/python}" "$root/benchmarks/plot_long_context.py" \
  --input "${OUTPUT_DIR:-$root/results}" --output "${PLOT_DIR:-${OUTPUT_DIR:-$root/results}/plots}" "$@"
